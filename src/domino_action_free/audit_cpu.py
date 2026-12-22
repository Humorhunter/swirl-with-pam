"""CPU inspection of frozen manifests, real token masks, and train-only examples."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from transformers import AutoTokenizer
from domino.data import read_jsonl,write_json,sha256
from .data import ActionFreeDataset,collate


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--data-root',required=True);p.add_argument('--model',required=True);a=p.parse_args()
    out=Path(a.output);root=Path(a.data_root);data=out/'data';tok=AutoTokenizer.from_pretrained(a.model)
    ds=ActionFreeDataset(root,data/'smoke8.jsonl',tok);records=[ds[i] for i in range(8)];batch=collate(records,tok.pad_token_id)
    for row in records:
        active=[v for v in row['labels'] if v!=-100]
        assert len(active)==1024 and all(ds.offset<=v<ds.end for v in active)
        assert all(v==-100 for v in row['labels'][:row['prompt_length']])
        assert sum(row['motion_mask'][:row['prompt_length']])==0
    sets={name:{r['run_id'] for r in read_jsonl(data/f'{name}.jsonl')} for name in ('train_pilot','val_fixed','dev_eval')}
    assert not sets['train_pilot'] & sets['val_fixed'] and not sets['train_pilot'] & sets['dev_eval'] and not sets['val_fixed'] & sets['dev_eval']
    rows=read_jsonl(data/'overfit64.jsonl');ranked=sorted(rows,key=lambda r:r['motion']['density'])
    selected=[ranked[i] for i in np.linspace(0,len(ranked)-1,8,dtype=int)]
    parts=['<!doctype html><meta charset="utf-8"><title>Train-only mask audit</title><h1>Train-only RGB motion mask audit</h1><p>Raw RGB difference includes reflection/shadow/antialiasing changes. Threshold frozen from train only; no physics arrays or semantic phase labels used. Rows span mask density quantiles. Source / target / pixel mask / token mask.</p>']
    for row in selected:
        parts.append(f'<h2>{row["transition_id"]}: density {row["motion"]["density"]:.6f}, domino count {row["domino_count"]}</h2>')
        with Image.open(root/row['image_from']) as im:source=im.convert('RGB')
        with Image.open(root/row['image_to']) as im:target=im.convert('RGB')
        with Image.open(data/row['motion_pixel_mask']) as im:pixel=im.convert('RGB')
        token=Image.fromarray((np.load(data/row['motion_token_mask']).reshape(32,32)*255).astype(np.uint8)).resize((512,512),Image.Resampling.NEAREST).convert('RGB')
        for image in (source,target,pixel,token):
            image.thumbnail((256,256));buf=io.BytesIO();image.save(buf,format='PNG')
            parts.append('<img src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">')
    (out/'train_mask_audit.html').write_text('\n'.join(parts))
    write_json(out/'cpu_data_smoke.json',{'samples':8,'real_vq_tokens':True,'target_tokens_each':1024,'special_and_padding_masks_passed':True,
        'motion_weights_prompt_zero':True,'batch_shape':list(batch['input_ids'].shape),'distinct_train_val_dev_runs':True,
        'physics_arrays_used':False,'train_overfit_density_quantiles':np.quantile([r['motion']['density'] for r in rows],[0,.25,.5,.75,1]).tolist(),
        'forward_backward_performed':False,'gpu_smoke_pending':True})
    paths=list(Path('src/domino_action_free').glob('*.py'))+list(Path('configs/domino_action_free').glob('*'))
    write_json(out/'implementation_manifest.json',{str(p):sha256(p) for p in paths if p.is_file()})
    print('CPU real-data masks, target alignment, paired manifest splits verified; GPU smoke remains pending.',flush=True)


if __name__=='__main__':main()
