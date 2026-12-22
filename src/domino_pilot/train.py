import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file

from domino.data import sha256
from domino_action_free.train import limit_gpu_memory,tensor_hash
from future_frame.model import chunked_ce
from future_frame.train import write,now
from .data import DominoSequence
from .model import GatedDynamics,condition_embeddings,consistency_loss
from .evaluate import evaluate,prediction
from .preflight import verify_vq


def forward(model,method,sample,aux_weight):
    ids=sample['input_ids'][None].cuda();labels=sample['labels'][None].cuda()
    emb=model.get_input_embeddings()(ids)
    aux=feature=temporal=emb.new_zeros((),dtype=torch.float32)
    if method is not None:
        history=method.features(model.get_input_embeddings(),sample['history_codes'][None].cuda())
        plan=method(history,sample['times'][None].cuda())
        emb=condition_embeddings(emb,plan,sample['boi_positions'])
        target=method.features(model.get_input_embeddings(),sample['target_codes'][None].cuda())
        aux,feature,temporal=consistency_loss(plan,history,target)
    hidden=model.get_base_model().model(inputs_embeds=emb,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
    ce=chunked_ce(hidden,labels,model.get_output_embeddings())
    return ce+aux_weight*aux,dict(global_ce=ce,latent_loss=feature,temporal_loss=temporal,auxiliary_loss=aux)


@torch.no_grad()
def validation(model,method,ds,weight):
    model.eval()
    if method is not None:method.eval()
    values=[]
    for i in range(len(ds)):
        with torch.autocast('cuda',dtype=torch.bfloat16):_,metrics=forward(model,method,ds[i],weight)
        values.append({k:float(v) for k,v in metrics.items()})
    return {k:float(np.mean([r[k] for r in values])) for k in values[0]}


def save(model,method,optimizer,out,step,cfg):
    dest=out/f'checkpoint-{step}';dest.mkdir(exist_ok=False)
    model.save_pretrained(dest,safe_serialization=True)
    if method is not None:torch.save(method.state_dict(),dest/'dynamics.pt')
    torch.save(dict(optimizer=optimizer.state_dict(),step=step,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),config=cfg),dest/'training_state.pt')
    return dest


def run(cfg,out):
    if torch.cuda.device_count()!=1:raise ValueError('One GPU per worker required')
    cap=limit_gpu_memory();set_seed(cfg['seed'])
    tok=AutoTokenizer.from_pretrained(cfg['base'])
    train,val,dev=[DominoSequence(cfg['data'],s,tok) for s in ('train','val','dev')]
    audit=json.loads((Path(cfg['data'])/'data_audit.json').read_text())
    if sha256(Path(cfg['data'])/'manifest.jsonl')!=cfg['manifest_sha256']:raise ValueError('Data manifest changed')
    if sha256(Path(cfg['b1'])/'adapter_model.safetensors')!=cfg['b1_sha256']:raise ValueError('B1 adapter changed')
    write(out/'input_hashes.json',dict(manifest=cfg['manifest_sha256'],b1=cfg['b1_sha256'],file_hashes=audit['files_sha256']))
    write(out/'vq_check.json',dict(passed=True,samples=verify_vq(train,cfg['vae'],count=1)))
    model=AutoModelForCausalLM.from_pretrained(cfg['base'],torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',low_cpu_mem_usage=True,use_cache=False)
    model=PeftModel.from_pretrained(model,cfg['b1'],is_trainable=True).cuda()
    model.enable_input_require_grads()
    set_seed(cfg['seed'])
    method=GatedDynamics(model.config.hidden_size).cuda() if cfg['group']!='B-SEQ' else None
    initial=dict(adapter_tensor_sha256=tensor_hash(get_peft_model_state_dict(model)),
        method_tensor_sha256=tensor_hash(method.state_dict()) if method is not None else None,
        memory_policy=cap,optimizer_reset=True)
    write(out/'initialization.json',initial)
    # Real-model zero-gate check before any update, with dropout disabled.
    model.eval()
    if method is not None:method.eval()
    sample=train[0]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        reference=float(forward(model,None,sample,0)[1]['global_ce'])
        candidate=float(forward(model,method,sample,0)[1]['global_ce'])
        emb=model.get_input_embeddings()(sample['input_ids'][None].cuda())
        plan=prediction(model,method,sample)
        equal=True if method is None else torch.equal(emb,condition_embeddings(emb,plan,sample['boi_positions']))
    if reference!=candidate or not equal:raise ValueError('Initial gated model is not baseline-equivalent')
    write(out/'noop_check.json',dict(passed=True,embeddings_bitwise_equal=equal,baseline_ce=reference,method_ce=candidate,
        no_added_tokens=True,no_position_shift=True))
    initial_val=validation(model,method,val,cfg['aux_weight']);write(out/'initial_validation.json',initial_val)
    # A fixed B1 multi-frame zero-shot anchor precedes continuation, in B-SEQ only.
    if cfg['group']=='B-SEQ':evaluate(model,None,val,cfg,out/'B1_initial_val',limit=2)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected trainable base parameter')
    lora=[p for p in model.parameters() if p.requires_grad]
    groups=[dict(params=lora,lr=cfg['learning_rate'])]
    params=list(lora)
    if method is not None:
        regular=[p for n,p in method.named_parameters() if n!='gate']
        groups.extend([dict(params=regular,lr=cfg['module_learning_rate']),dict(params=[method.gate],lr=cfg['gate_learning_rate'])])
        params+=list(method.parameters())
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    rng=np.random.default_rng(cfg['seed']);order=rng.permutation(len(train));cursor=0
    set_seed(cfg['seed']);start=time.monotonic();best=float('inf');selected=None
    for step in range(1,cfg['steps']+1):
        model.train()
        if method is not None:method.train()
        optimizer.zero_grad(set_to_none=True);values=[]
        for _ in range(cfg['gradient_accumulation']):
            if cursor==len(order):order=rng.permutation(len(train));cursor=0
            sample=train[int(order[cursor])];cursor+=1
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,metrics=forward(model,method,sample,cfg['aux_weight'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            (loss/cfg['gradient_accumulation']).backward()
            values.append({k:float(v.detach()) for k,v in metrics.items()})
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid gradient')
        if method is not None and step==1:
            if method.gate.grad is None or not torch.isfinite(method.gate.grad) or method.gate.grad.abs()==0:raise ValueError('No gate gradient')
            write(out/'gate_gradient_check.json',dict(passed=True,gradient=float(method.gate.grad),
                note='Zero gate initially blocks CE gradients to dynamics; auxiliary gradients still train G-DYN. Gate opens on first update.'))
        optimizer.step()
        event=dict(group=cfg['group'],step=step,at=now(),**{k:float(np.mean([r[k] for r in values])) for k in values[0]},
            grad_norm=float(norm),gate=float(.1*torch.tanh(method.gate)) if method is not None else 0.,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,elapsed_seconds=time.monotonic()-start,
            target_tokens=step*cfg['gradient_accumulation']*2048,learning_rate=cfg['learning_rate'])
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True);write(out/'STATUS.json',dict(status='training',pid=os.getpid(),latest=event))
        if step%cfg['checkpoint_every']==0 or step==cfg['steps']:
            ckpt=save(model,method,optimizer,out,step,cfg)
            v=validation(model,method,val,cfg['aux_weight']);write(ckpt/'validation.json',v)
            if v['global_ce']<best:
                best=v['global_ce'];selected=ckpt
                write(out/'selected_checkpoint.json',dict(path=str(ckpt),step=step,criterion='minimum val global CE',value=best))
    set_peft_model_state_dict(model,load_file(str(selected/'adapter_model.safetensors')))
    if method is not None:method.load_state_dict(torch.load(selected/'dynamics.pt',weights_only=True,map_location='cpu'))
    actual=validation(model,method,val,cfg['aux_weight'])
    if abs(actual['global_ce']-best)>1e-5:raise ValueError('Selected checkpoint reload mismatch')
    write(out/'reload_check.json',dict(passed=True,saved_ce=best,reloaded_ce=actual['global_ce']))
    write(out/'STATUS.json',dict(status='val_generation',pid=os.getpid(),checkpoint=str(selected)))
    passed=evaluate(model,method,val,cfg,out/'val',limit=4)
    if not passed:
        write(out/'STATUS.json',dict(status='generation_gate_failed',pid=os.getpid(),checkpoint=str(selected),
            val_collapse_screen_passed=False,dev_started=False,finished=now()))
        return
    write(out/'STATUS.json',dict(status='dev_generation',pid=os.getpid(),checkpoint=str(selected)))
    dev_passed=evaluate(model,method,dev,cfg,out/'dev')
    write(out/'STATUS.json',dict(status='completed',pid=os.getpid(),checkpoint=str(selected),
        val_collapse_screen_passed=True,dev_collapse_screen_passed=dev_passed,physics_verified=False,finished=now()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists():raise ValueError('Refusing to overwrite existing worker; no implicit restart')
    write(out/'config.json',cfg)
    try:run(cfg,out)
    except BaseException as e:
        write(out/'STATUS.json',dict(status='failed',error=repr(e),pid=os.getpid(),at=now()));raise


if __name__=='__main__':main()
