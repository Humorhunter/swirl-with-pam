"""Bounded standalone IDM SFT/ranking pilot. Never launches or resumes GRPO."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from transformers import AutoTokenizer,LogitsProcessor,LogitsProcessorList
from safetensors.torch import load_file
from peft import set_peft_model_state_dict
from domino.data import sha256
from domino_pilot.diagnose import load_model,read,write
from domino_pilot.train import forward
from domino_pilot.swirl_pam import select_gpu,train_mode
from domino_pilot.launch import snapshot
from future_frame.train import now
from .data import TransitionDataset,sequence
from .contract import completion,history_view
from .evaluate import compare

STOP=False


def request_stop(*_):
    global STOP
    STOP=True


class PlainText(LogitsProcessor):
    def __init__(self,tok):self.bad=[i for i in tok.all_special_ids if i!=tok.eos_token_id]
    def __call__(self,ids,scores):
        scores[:,256000:]=-float('inf');scores[:,self.bad]=-float('inf');return scores


def event(out,stage,**fields):
    v=dict(status='running',stage=stage,pid=os.getpid(),session=os.getsid(0),at=now(),grpo_started=False)|fields
    write(out/'RUN_STATUS.json',v);print(json.dumps(v),flush=True)


def ce(model,s):
    with torch.autocast('cuda',dtype=torch.bfloat16):return forward(model,None,s,0.)[0]


def target_sample(ds,i,target):
    e=ds.rows[i];r=e['source']
    return sequence(ds.tok,ds.codes(r['history_vq']),history_view(e['record']),
        ds.codes(r['target_vq']) if ds.role=='posterior' else None,target)


@torch.no_grad()
def evaluate(model,ds,out,label,generate=False):
    model.eval();model.gradient_checkpointing_disable();rows=[]
    for i,e in enumerate(ds.rows):
        if STOP or (out/'PAUSE_REQUESTED').exists():raise InterruptedError('Pause requested during validation')
        sample=ds[i];positive=float(ce(model,sample));negative=[]
        for n in e['negatives']:
            negative.append({'kind':n['kind'],'ce':float(ce(model,target_sample(ds,i,n['completion'])))})
        record={'sample_id':e['source']['sample_id'],'positive_ce':positive,'counter_descriptions':negative,
            'strict_rank_wins':sum(positive<n['ce'] for n in negative),'rank_pairs':len(negative)}
        if generate:
            prompt=sample['input_ids'][:sample['prompt_length']][None].cuda()
            z=model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),do_sample=False,
                max_new_tokens=512,use_cache=True,pad_token_id=ds.tok.pad_token_id,eos_token_id=ds.tok.eos_token_id,
                logits_processor=LogitsProcessorList([PlainText(ds.tok)]))[0,prompt.shape[1]:]
            text=ds.tok.decode(z,skip_special_tokens=True);record['generated_text']=text
            try:record['field_metrics']=compare(e['record'],json.loads(text))
            except (ValueError,TypeError,KeyError):record['field_metrics']={'valid':False,'displacement_mae':None,'supported_pairs':0}
        rows.append(record)
        with (out/(label+'.jsonl')).open('a') as f:f.write(json.dumps(record)+'\n')
        event(out,label,done=i+1,total=len(ds))
    denom=sum(r['rank_pairs'] for r in rows)
    return {'mean_ce':float(np.mean([r['positive_ce'] for r in rows])),
        'weak_reference_ranking_accuracy':sum(r['strict_rank_wins'] for r in rows)/denom if denom else None,
        'ranking_pairs':denom,'generated_format_rate':sum(r['field_metrics']['valid'] for r in rows)/len(rows) if generate else None,
        'independent_physical_accuracy':None,'rows':len(rows)}


def save(model,optimizer,out,step):
    d=out/f'checkpoint-{step}';d.mkdir(exist_ok=False);model.save_pretrained(d,safe_serialization=True)
    torch.save({'step':step,'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},d/'training_state.pt')
    return d


def run(out):
    cfg=read(out/'config.json');tok=AutoTokenizer.from_pretrained(cfg['base']);torch.set_num_threads(4)
    for path,h in cfg['input_hashes'].items():
        if sha256(Path(path))!=h:raise ValueError('Input changed: '+path)
    signal.signal(signal.SIGUSR1,request_stop);signal.signal(signal.SIGTERM,request_stop)
    event(out,'loading',gpu=cfg['gpu'])
    model=load_model(cfg,cfg['initial_checkpoint'],trainable=True)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected base training')
    sets={(split,role):TransitionDataset(cfg['manifest'],cfg['source'],tok,split,role,allow_weak=True)
          for split in ('train','val') for role in ('posterior','causal')}
    initial={role:evaluate(model,sets['val',role],out,'initial_'+role) for role in ('posterior','causal')}
    write(out/'initial_metrics.json',initial)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=.01)
    start=time.monotonic();last=None
    for step in range(cfg['steps']):
        role=('posterior','causal')[(step//32)%2];ds=sets['train',role];i=step%len(ds)
        train_mode(model);optimizer.zero_grad(set_to_none=True);positive=ce(model,ds[i]);loss=positive
        # Same observed transition vs a changed direction/identity/time target.
        # Ranking labels are weak extractor evidence, never independent physics GT.
        ns=ds.rows[i]['negatives'];ranking=None
        if ns:
            neg=ce(model,target_sample(ds,i,ns[(step//len(ds))%len(ns)]['completion']))
            ranking=torch.nn.functional.softplus(cfg['ranking_margin']+positive-neg)
            loss=loss+cfg['ranking_weight']*ranking
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid gradient')
        optimizer.step()
        metric={'step':step+1,'role':role,'positive_ce':float(positive.detach()),'ranking_loss':float(ranking.detach()) if ranking is not None else None,
            'grad_norm':float(norm),'elapsed_seconds':time.monotonic()-start,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3}
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(metric)+'\n')
        event(out,'training',total=cfg['steps'],**metric)
        pause=STOP or (out/'PAUSE_REQUESTED').exists()
        if pause or (step+1)%64==0 or step+1==cfg['steps']:last=save(model,optimizer,out,step+1)
        if pause:
            event(out,'paused',status='paused_checkpoint_saved',checkpoint=str(last),step=step+1);return
    model.eval();model.gradient_checkpointing_disable()
    with torch.no_grad():before=float(ce(model,sets['val','posterior'][0]))
    set_peft_model_state_dict(model,load_file(str(last/'adapter_model.safetensors')))
    with torch.no_grad():after=float(ce(model,sets['val','posterior'][0]))
    if abs(before-after)>1e-4:raise ValueError('Checkpoint reload mismatch')
    final={role:evaluate(model,sets['val',role],out,'final_'+role,generate=True) for role in ('posterior','causal')}
    result={'completed':True,'initial':initial,'final':final,'checkpoint':str(last),'reload_error':abs(before-after),
        'weak_supervision':True,'physics_verified':False,'grpo_allowed':False,'automatic_grpo_resume':False}
    write(out/'RESULTS.json',result)
    (out/'REPORT.md').write_text('# 独立 IDM 弱监督试验\n\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n\n自动轨迹参考下的排序/位移结果不是独立物理准确率。下一步审查 final_posterior.jsonl 和 final_causal.jsonl 的实际输出及图像对应；GRPO 不自动恢复。\n')
    event(out,'finished',status='completed',checkpoint=str(last))


def launch(data,out):
    data,out=Path(data).resolve(),Path(out).resolve();audit=read(data/'RESULTS.json')
    if not audit['completed'] or not audit['history_only_anchor_check_passed']:raise ValueError('Dataset checks failed')
    gpu=select_gpu(snapshot())
    if gpu is None:raise RuntimeError('No GPU with required free memory; no training launched')
    idx,resource=gpu;out.mkdir(parents=True,exist_ok=False)
    cfg={'base':'/villa/wanghao26/models/domino_swirl_fdm','initial_checkpoint':str(Path('outputs/domino_temporal_v3/20260920T145152Z/DENSE/checkpoint-1024').resolve()),
        'seed':42,'manifest':str(data/'transitions.jsonl'),'source':audit['source_root'],'steps':128,'learning_rate':1e-5,
        'ranking_weight':.1,'ranking_margin':.05,'gpu':idx,'resource':resource,'weak_supervision_explicit':True,'grpo_allowed':False}
    cfg['input_hashes']={str(p):sha256(p) for p in (data/'transitions.jsonl',Path(cfg['initial_checkpoint'])/'adapter_model.safetensors')}
    write(out/'config.json',cfg);(out/'code').mkdir()
    for package in ('transition_idm','domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(Path('src')/package,out/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile('src/image_tokenizer.py',out/'code/image_tokenizer.py')
    write(out/'code_hashes.json',{str(p.relative_to(out/'code')):sha256(p) for p in (out/'code').rglob('*.py')})
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=resource['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000',OMP_NUM_THREADS='4',
        PYTHONPATH=str(out/'code')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',PYTHONUNBUFFERED='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false')
    with (out/'run.log').open('ab',buffering=0) as log:
        p=subprocess.Popen([sys.executable,'-m','transition_idm.train','--out',str(out),'--worker'],env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(out/'LAUNCH.json',{'pid':p.pid,'session':p.pid,'gpu':idx,'started':now(),'output':str(out),'log':str(out/'run.log')})
    print(json.dumps(read(out/'LAUNCH.json')),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--data');p.add_argument('--worker',action='store_true');a=p.parse_args();out=Path(a.out).resolve()
    if not a.worker:launch(a.data,out);return
    try:run(out)
    except InterruptedError as e:event(out,'paused',status='paused',error=str(e))
    except BaseException as e:event(out,'failed',status='failed',error=repr(e));traceback.print_exc();raise


if __name__=='__main__':main()
