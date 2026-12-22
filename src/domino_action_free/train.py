"""Single-device paired smoke -> B0 -> 64-run overfit. Pilot requires new review."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
import numpy as np
import torch
import yaml
from transformers import AutoTokenizer,set_seed
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
from domino.data import write_json,sha256
from domino.train import load_base,attach_adapter
from .data import ActionFreeDataset,collate,losses


def move(batch):return {k:v.to('cuda') for k,v in batch.items()}


def limit_gpu_memory():
    """Bound our allocator on a user-authorized shared GPU, before loading the VAE/base."""
    limit=os.getenv('DOMINO_GPU_MEMORY_LIMIT_MIB')
    if limit is None:return None
    mib=int(limit)
    total=torch.cuda.get_device_properties(0).total_memory
    if mib<=0 or mib*1024**2>total:raise ValueError('Invalid per-process GPU memory limit')
    fraction=mib*1024**2/total
    torch.cuda.set_per_process_memory_fraction(fraction,device=0)
    return {'pytorch_allocator_limit_mib':mib,'device_total_bytes':total,'fraction':fraction,
            'note':'Allocator cap for this job; CUDA context/workspaces are covered by the separate launch reserve.'}


def forward(model,batch,weight):
    logits=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False).logits
    return losses(logits,batch['labels'],batch['motion_mask'],weight)


def model_args(cfg,path):
    return SimpleNamespace(model_path=path,revision=cfg['revision'],trust_remote_code=False,
          full_finetune=False,adapter_path=None,lora_rank=cfg['lora_rank'],lora_alpha=cfg['lora_alpha'])


def tensor_hash(state):
    h=hashlib.sha256()
    # Flatten before reinterpreting bytes: scalar gates cannot change element size
    # with view(dtype) directly. Existing non-scalar hashes remain byte-identical.
    for name,tensor in sorted(state.items()):h.update(name.encode());h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(model,optimizer,path,step,rng_state):
    path.mkdir(parents=True,exist_ok=False);model.save_pretrained(path,safe_serialization=True)
    torch.save({'optimizer':optimizer.state_dict(),'step':step,'torch_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate(),
                'sampler_state':rng_state},path/'training_state.pt')


@torch.no_grad()
def evaluate_nll(model,ds,pad):
    model.eval();values=[]
    for index in range(len(ds)):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            _,glob,motion=forward(model,move(collate([ds[index]],pad)),0)
        values.append([float(glob),float(motion)])
    model.train();return {'global_nll':float(np.mean([v[0] for v in values])),
                          'motion_nll':float(np.mean([v[1] for v in values])),'samples':len(values)}


def train_phase(model,ds,val,tok,cfg,out,steps,phase,ready_fd=None,resume=None):
    out.mkdir(parents=True,exist_ok=True)
    params=[p for p in model.parameters() if p.requires_grad]
    if any('lora_' not in name for name,p in model.named_parameters() if p.requires_grad):raise ValueError('Non-LoRA parameters trainable')
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train()
    rng=np.random.default_rng(cfg['seed']);order=rng.permutation(len(ds)).tolist();cursor=0;start_step=0
    if resume:
        checkpoint=Path(resume)
        set_peft_model_state_dict(model,load_file(str(checkpoint/'adapter_model.safetensors')))
        state=torch.load(checkpoint/'training_state.pt',map_location='cpu',weights_only=False)
        optimizer.load_state_dict(state['optimizer']);start_step=state['step'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        saved=state['sampler_state'];rng.bit_generator.state=saved['rng'];order=saved['order'];cursor=saved['cursor']
    elif any(out.glob('checkpoint-*')):raise ValueError('Existing checkpoints require explicit resume')
    start=time.monotonic();best=float('inf');initial_adapter=tensor_hash(get_peft_model_state_dict(model))
    write_json(out/(f'resume_initialization_{start_step}.json' if resume else 'initialization.json'),{'adapter_sha256':initial_adapter,'seed':cfg['seed'],'old_adapter_used':False,'resume':str(resume) if resume else None})
    for step in range(start_step+1,steps+1):
        optimizer.zero_grad(set_to_none=True);values=[]
        for _ in range(cfg['gradient_accumulation']):
            if cursor==len(order):order=rng.permutation(len(ds)).tolist();cursor=0
            sample=ds[order[cursor]];cursor+=1;batch=move(collate([sample],tok.pad_token_id))
            with torch.autocast('cuda',dtype=torch.bfloat16):total,glob,motion=forward(model,batch,cfg['lambda_motion'])
            if not torch.isfinite(total):raise ValueError('Nonfinite training loss')
            (total/cfg['gradient_accumulation']).backward();values.append([total.item(),glob.item(),motion.item()])
        grad=torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'])
        if not torch.isfinite(grad) or grad<=0:raise ValueError('Invalid or zero gradient')
        optimizer.step();elapsed=time.monotonic()-start
        event={'experiment':cfg['experiment'],'phase':phase,'step':step,'loss':float(np.mean([x[0] for x in values])),
               'global_loss':float(np.mean([x[1] for x in values])),'motion_loss':float(np.mean([x[2] for x in values])),
               'lambda_motion':cfg['lambda_motion'],'grad_norm':float(grad),'elapsed_seconds':elapsed,
               'effective_target_tokens':step*cfg['gradient_accumulation']*1024}
        with open(out/'metrics.jsonl','a') as f:f.write(json.dumps(event)+'\n');f.flush()
        print(json.dumps(event),flush=True)
        if ready_fd is not None:
            try:os.write(ready_fd,(json.dumps({'pid':os.getpid(),'first_step':event})+'\n').encode())
            except BrokenPipeError:pass  # one-shot launcher may already have ended its check
            os.close(ready_fd);ready_fd=None
        if step%cfg['checkpoint_every']==0 or step==steps:
            checkpoint=out/f'checkpoint-{step}';save_checkpoint(model,optimizer,checkpoint,step,{'rng':rng.bit_generator.state,'order':order,'cursor':cursor})
            validation=evaluate_nll(model,val,tok.pad_token_id)
            write_json(checkpoint/'validation.json',validation)
            if validation['global_nll']<best:
                best=validation['global_nll'];write_json(out/'best_checkpoint.json',{'path':str(checkpoint),'selection_split':'val','global_nll':best})
    report={'steps':steps,'effective_target_tokens':steps*cfg['gradient_accumulation']*1024,'elapsed_seconds':time.monotonic()-start,
            'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,'gpu_hours':(time.monotonic()-start)/3600,
            'samples_per_second':(steps-start_step)*cfg['gradient_accumulation']/max(time.monotonic()-start,1e-9)}
    report['tokens_per_second']=report['samples_per_second']*1024
    write_json(out/'runtime_and_memory.json',report)
    return out/f'checkpoint-{steps}'


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output-root',required=True)
    p.add_argument('--eval-root',required=True);p.add_argument('--ready-fifo');p.add_argument('--resume');a=p.parse_args()
    if torch.cuda.device_count()!=1 or int(os.getenv('WORLD_SIZE','1'))!=1:raise ValueError('Exactly one visible GPU; no distributed training')
    memory_policy=limit_gpu_memory()
    cfg=yaml.safe_load(Path(a.config).read_text());data=Path(a.data_dir);out=Path(a.output_root);out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists() and not a.resume:raise ValueError('Refusing to overwrite existing job')
    if memory_policy and not a.resume:write_json(out/'memory_budget.json',memory_policy)
    if a.resume and json.loads((out/'config.json').read_text())!=cfg:raise ValueError('Resume config mismatch')
    if not json.loads((data.parent/'vq_mapping_v1/mapping_validation.json').read_text())['passed']:raise ValueError('VQ mapping gate failed')
    source=json.loads((data/'model_hashes.json').read_text());model_path=os.environ['FDM_MODEL_PATH']
    for name,expected in source['files'].items():
        if sha256(Path(model_path)/name)!=expected:raise ValueError('Initialization hash changed')
    inputs={'model':source,'train_sha256':sha256(data/'overfit64.jsonl'),'val_sha256':sha256(data/'val_fixed.jsonl')}
    if a.resume:
        if json.loads((out/'input_hashes.json').read_text())!=inputs:raise ValueError('Resume inputs changed')
    else:
        write_json(out/'config.json',cfg);write_json(out/'input_hashes.json',inputs)
    tok=AutoTokenizer.from_pretrained(model_path);args=model_args(cfg,model_path)
    make_ds=lambda name:ActionFreeDataset(os.environ['DATA_ROOT'],data/f'{name}.jsonl',tok,cfg['max_length'])
    if not a.resume:
        from .vq_audit import audit
        audit(os.environ['VAE_PATH'],os.environ['DATA_ROOT'],data,out/'vq_cuda_gate',device='cuda')
        gc.collect();torch.cuda.empty_cache()
    ready_fd=None
    if a.ready_fifo:
        try:ready_fd=os.open(a.ready_fifo,os.O_WRONLY|os.O_NONBLOCK)
        except OSError:pass  # queued jobs must not depend on the launcher's lifetime
    if a.resume:
        if json.loads((out/'config.json').read_text())!=cfg:raise ValueError('Resume config mismatch')
        if Path(a.resume).resolve().parent!=(out/'overfit64').resolve():raise ValueError('Resume checkpoint belongs to another experiment/phase')
        if not json.loads((out/'smoke/gate.json').read_text())['passed']:raise ValueError('Smoke gate missing')
        set_seed(cfg['seed']);model=load_base(args).to('cuda');model,_=attach_adapter(model,args)
        train_phase(model,make_ds('overfit64'),make_ds('val_fixed'),tok,cfg,out/'overfit64',cfg['overfit_steps'],'overfit64',ready_fd,resume=a.resume)
        return
    set_seed(cfg['seed']);model=load_base(args).to('cuda');model,_=attach_adapter(model,args)
    smoke=make_ds('smoke8');val=make_ds('val_fixed')
    saved=train_phase(model,smoke,smoke,tok,cfg,out/'smoke',cfg['smoke_steps'],'smoke',ready_fd)
    model.eval();batch=move(collate([smoke[0]],tok.pad_token_id))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):expected=float(forward(model,batch,cfg['lambda_motion'])[0])
    # Only one full model: erase LoRA weights, reload the saved adapter into the same frozen base.
    for name,parameter in model.named_parameters():
        if 'lora_' in name:parameter.data.zero_()
    set_peft_model_state_dict(model,load_file(str(saved/'adapter_model.safetensors')))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actual=float(forward(model,batch,cfg['lambda_motion'])[0])
    if abs(actual-expected)>1e-5:raise ValueError('Saved adapter reload mismatch')
    write_json(out/'smoke/gate.json',{'passed':True,'samples':8,'saved_loss':expected,'reloaded_loss':actual,'full_models_simultaneously_loaded':1})
    del model,batch;gc.collect();torch.cuda.empty_cache()
    # Discard smoke updates. B0 and overfit start from the common public base, never from smoke/B1.
    set_seed(cfg['seed']);model=load_base(args).to('cuda')
    from .evaluate import generate_evaluate
    generate_evaluate(model,tok,val,cfg,Path(a.eval_root)/'B0',os.environ['VAE_PATH'],limit=cfg['evaluation']['overfit_decode_samples'])
    set_seed(cfg['seed']);model,_=attach_adapter(model,args)
    train=make_ds('overfit64');saved=train_phase(model,train,val,tok,cfg,out/'overfit64',cfg['overfit_steps'],'overfit64')
    best=json.loads((out/'overfit64/best_checkpoint.json').read_text())['path']
    set_peft_model_state_dict(model,load_file(str(Path(best)/'adapter_model.safetensors')))
    generate_evaluate(model,tok,train,cfg,Path(a.eval_root)/'overfit64',os.environ['VAE_PATH'],limit=cfg['evaluation']['overfit_decode_samples'])
    generate_evaluate(model,tok,val,cfg,Path(a.eval_root)/'val_fixed',os.environ['VAE_PATH'],limit=cfg['evaluation']['overfit_decode_samples'])
    write_json(out/'gate.json',{'smoke_passed':True,'overfit_training_completed':True,'decoded_review_passed':False,
        'pilot_started':False,'status':'AWAIT_PAIRED_DECODED_REVIEW','final_started':False,'selected_checkpoint':best})
    print('Completed bounded overfit; pilot remains gated pending paired generation review.',flush=True)


if __name__=='__main__':main()
