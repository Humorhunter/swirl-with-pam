"""Fixed greedy two-frame evaluation with local LPIPS and collapse screening."""
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from transformers import LogitsProcessorList, set_seed

from domino.compat import load_vae
from domino.evaluate import ImageOnly
from domino_action_free.data import motion_mask
from domino_action_free.evaluate import image_metrics, load_local_lpips
from future_frame.train import write
from .model import condition_embeddings


def prediction(model, method, sample):
    if method is None:return None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        history=method.features(model.get_input_embeddings(),sample['history_codes'][None].cuda())
        return method(history,sample['times'][None].cuda())


def edge_strength(image):
    a=np.asarray(image,np.float32)[112:400].mean(-1)/255
    return float((np.abs(np.diff(a,axis=0)).mean()+np.abs(np.diff(a,axis=1)).mean())/2)


@torch.inference_mode()
def evaluate(model,method,ds,cfg,out,limit=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model.eval();model.gradient_checkpointing_disable()
    if method is not None:method.eval()
    vae=load_vae(cfg['vae'],'cpu');lpips=load_local_lpips()
    mask_cfg=json.loads((ds.root/'motion_mask_v1.json').read_text())
    metric_cfg={'blank_std_threshold':.005,'copy_mae_threshold':.01}
    boi=ds.tokenizer.encode('<boi>',add_special_tokens=False)[0]
    eoi=ds.tokenizer.encode('<eoi>',add_special_tokens=False)[0]
    records=[]
    for index in range(len(ds) if limit is None else min(limit,len(ds))):
        sample=ds.inputs(index);row=ds.rows[index]
        set_seed(cfg['seed'])
        planned=prediction(model,method,sample)
        embeddings=model.get_input_embeddings()(sample['input_ids'][None].cuda())
        if planned is not None:embeddings=condition_embeddings(embeddings,planned,[-1],[0])
        directory=out/sample['sample_id'];directory.mkdir()
        source=Image.open(ds.root/row['history_rgb'][-1]).convert('RGB')
        for horizon in range(2):
            start=time.monotonic()
            tokens=model.generate(inputs_embeds=embeddings,
                attention_mask=torch.ones(embeddings.shape[:2],dtype=torch.long,device='cuda'),
                min_new_tokens=1024,max_new_tokens=1024,do_sample=False,use_cache=True,
                pad_token_id=ds.tokenizer.pad_token_id,eos_token_id=None,
                logits_processor=LogitsProcessorList([ImageOnly(256000,264192)]))[:,-1024:]
            elapsed=time.monotonic()-start
            if tokens.shape!=(1,1024) or tokens.min()<256000 or tokens.max()>=264192:raise ValueError('Invalid generation')
            codes=tokens.cpu()-256000
            generated=vae.decode(codes)[0]
            torch.save(codes,directory/f'future_{horizon+1}.pt')
            generated.save(directory/f'future_{horizon+1}.png')
            target=Image.open(ds.root/row['target_rgb'][horizon]).convert('RGB')
            mask,_=motion_mask(source,target,mask_cfg)
            values=image_metrics(source,target,generated,mask,metric_cfg,lpips)
            copied=image_metrics(source,target,source,mask,metric_cfg,lpips)
            ratio=edge_strength(generated)/max(min(edge_strength(source),edge_strength(target)),1e-6)
            values.update(scene_id=row['scene_id'],sample_id=row['sample_id'],horizon=horizon+1,
                split=row['split'],native_split=row['original_split'],generation_seconds=elapsed,
                tokens_per_second=1024/elapsed,prediction_path=str(directory/f'future_{horizon+1}.png'),
                target_path=str(ds.root/row['target_rgb'][horizon]),source_path=str(ds.root/row['history_rgb'][-1]),
                edge_ratio_to_reference=ratio,collapse_screen_failed=bool(ratio<.15 or values['blank_corrupt_rate']),
                source_copy_metrics=copied)
            records.append(values)
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(values)+'\n')
            print(json.dumps(dict(event='evaluation_frame',sample_id=row['sample_id'],horizon=horizon+1,
                motion_lpips=values['motion_lpips'],collapse=values['collapse_screen_failed'],seconds=elapsed)),flush=True)
            if horizon==0:
                tail=torch.cat((tokens,torch.tensor([[eoi,boi]],device='cuda')),1)
                extra=model.get_input_embeddings()(tail)
                if planned is not None:extra=condition_embeddings(extra,planned,[-1],[1])
                embeddings=torch.cat((embeddings,extra),1)
    failures=sum(r['collapse_screen_failed'] for r in records)
    write(out/'summary.json',dict(samples=len(records)//2,frames=len(records),collapse_screen_failures=failures,
        collapse_screen_passed=failures==0,object_presence_measured=False,physics_consistency_verified=False,
        limits='Edge-retention is a collapse screen, not an object detector. No raw 3D labels used.',
        generation=dict(greedy=True,history=3,horizon=2,tokens_per_frame=1024,use_cache=True,teacher_forcing=False),
        completed=True))
    return failures==0
