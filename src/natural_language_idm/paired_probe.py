"""Bounded native IDM verification, FWM reward audit, then gated alternating GRPO.

This is a first-horizon, posterior-conditioned mechanism pilot, not causal dev evaluation.
No PAM or legacy process is resumed. Both models keep their own pretrained base.
"""
import argparse
import ctypes
import errno
import gc
import json
import os
from pathlib import Path
import re
import select
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, set_seed
from peft import PeftModel, LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

from .protocol import posterior_sequence, PlainTextOnly, OFFSET, END
from .audit import write, now, digest
from domino_pilot.swirl_pam import fwm_sequence, text_sequence, advantages, grpo_loss, train_mode


def event(out, **fields):
    p=out/'RUN_STATUS.json'; value=json.loads(p.read_text()) if p.exists() else {}
    if fields.get('status')=='running':value.pop('error',None)
    value.update(updated_at=now(), pid=os.getpid(), session=os.getsid(0), **fields)
    write(p,value); print(json.dumps(fields,ensure_ascii=False),flush=True)


def frame_sequence(tok, history, times, z, target=None):
    # Preserve DENSE's 3->2 time prompt; only the first requested target is scored/generated.
    sample=fwm_sequence(tok,history,times,z)
    if target is not None:
        y=torch.as_tensor(target).flatten().long()
        if len(y)!=1024 or y.min()<OFFSET or y.max()>=END:raise ValueError('Bad target image')
        sample['input_ids']=torch.cat((sample['input_ids'],y))
        sample['labels']=torch.cat((sample['labels'],y))
    return sample


def text_ok(tok,tokens):
    text=tok.decode(tokens,skip_special_tokens=True).strip()
    return (bool(tokens) and tokens[-1]==tok.eos_token_id and len(text.split())>=3
        and not any(i in set(tok.all_special_ids)-{tok.eos_token_id} or i>=OFFSET for i in tokens)
        and not re.search(r'[{}]|"(?:dir|n_moved|max_disp)"|\d+\.\d+\s*(?:m|m/s)',text)
        and not any(w in text.lower() for w in ('outpaint','sepia','comic book','style transfer')))


def restricted_logits(logits, mode, blocked, temperature):
    if mode=='image':return logits[...,OFFSET:END].float()/temperature,OFFSET
    if mode=='text':
        logits=logits[...,:OFFSET].float()/temperature
        logits[...,blocked]=-float('inf');return logits,0
    if mode!='full':raise ValueError(mode)
    return logits.float(),0


def logps(model,sample,tok,mode='full',temperature=1.):
    ids=sample['input_ids'][None].cuda(); labels=sample['labels'][1:]
    valid=labels!=-100; targets=labels[valid].cuda()
    if not len(targets):raise ValueError('No supervised tokens')
    blocked=[i for i in tok.all_special_ids if i!=tok.eos_token_id]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model.get_base_model().model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
        h=hidden[0,:-1][valid.to(hidden.device)]; head=model.get_output_embeddings()
        def chunk(states,y):
            # Slice the head for the rollout policy; full-vocabulary rewards match SWIRL CE.
            if mode=='image': logits=F.linear(states,head.weight[OFFSET:END]).float()/temperature; offset=OFFSET
            elif mode=='text':
                logits=F.linear(states,head.weight[:OFFSET]).float()/temperature
                logits[:,blocked]=-float('inf');offset=0
            else: logits=head(states).float();offset=0
            return -F.cross_entropy(logits,y-offset,reduction='none')
        values=[checkpoint(chunk,h[i:i+32],targets[i:i+32],use_reentrant=False) if torch.is_grad_enabled()
                else chunk(h[i:i+32],targets[i:i+32]) for i in range(0,len(h),32)]
    return torch.cat(values)


class ImagesOnly(LogitsProcessor):
    def __call__(self,ids,scores):
        scores[:,:OFFSET]=-float('inf');scores[:,END:]=-float('inf');return scores


@torch.no_grad()
def sample(model,tok,prompt,seed,image=False,greedy=False):
    set_seed(seed);model.eval();model.gradient_checkpointing_disable()
    x=prompt[None].cuda()
    kwargs={} if greedy else dict(temperature=.8,top_p=1.,top_k=0)
    y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=not greedy,
        max_new_tokens=1024 if image else 128,min_new_tokens=1024 if image else 0,
        eos_token_id=None if image else tok.eos_token_id,pad_token_id=tok.pad_token_id,
        use_cache=True,logits_to_keep=1,
        logits_processor=LogitsProcessorList([ImagesOnly() if image else PlainTextOnly(tok)]),**kwargs)
    return y[0,len(prompt):].cpu().tolist()


def state(model):return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}


def activate(models,role):
    for name,m in models.items():
        if name!=role:m.cpu()
    gc.collect();torch.cuda.empty_cache()
    model=models[role].cuda().eval();model.gradient_checkpointing_disable();return model


def inputs(cfg,row):
    root=Path(cfg['data'])
    read=lambda path:torch.load(root/path,weights_only=True,map_location='cpu').flatten().long()
    return torch.stack([read(p) for p in row['history_vq']]),read(row['target_vq'][0])


def load_fwm(cfg):
    base=AutoModelForCausalLM.from_pretrained(cfg['fwm_base'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    model=PeftModel.from_pretrained(base,cfg['fwm_adapter'],is_trainable=True)
    model.enable_input_require_grads();return model


def load_idm(cfg):
    base=AutoModelForCausalLM.from_pretrained(cfg['idm_base'],local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','up_proj','down_proj','gate_proj']))
    model.enable_input_require_grads();return model


def process_fd(pid):
    """Conda Python may omit pidfd_open although the Linux kernel supports it."""
    if hasattr(os,'pidfd_open'):return os.pidfd_open(pid)
    if os.uname().machine not in ('x86_64','aarch64'):raise RuntimeError('Unsupported pidfd syscall architecture')
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.syscall(434,int(pid),0)  # Linux pidfd_open on supported architectures
    if fd<0:
        error=ctypes.get_errno()
        if error==errno.ESRCH:raise ProcessLookupError(pid)
        raise OSError(error,os.strerror(error))
    return fd


def wait_for_download(cfg,out):
    provenance=Path(cfg['idm_base'])/'source_provenance.json'
    if not provenance.exists():
        event(out,stage='waiting_for_pinned_idm_download',gpu_allocated=False)
        try:fd=process_fd(cfg['fetch_pid'])
        except ProcessLookupError:fd=None
        if fd is not None:
            try:select.select([fd],[],[])  # process-exit event, no polling or sleeping
            finally:os.close(fd)
    if not provenance.exists():raise RuntimeError('IDM download exited without verified provenance; inspect fetch_retry.log')
    info=json.loads(provenance.read_text())
    if info['repository']!=cfg['idm_repository'] or info['revision']!=cfg['idm_revision']:
        raise ValueError('IDM provenance mismatch')
    # Fetcher has checked all upstream weight hashes. Small protocol artifacts are rechecked here.
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        if digest(Path(cfg['idm_base'])/name)!=info['verified_sha256'][name]:raise ValueError('IDM metadata changed')
    write(out/'IDM_PROVENANCE.json',info)


def diagnostics(cfg,out,tok,models):
    cached=out/'FWM_CONTROL_REWARDS.json'
    control=json.loads(cached.read_text()) if cached.exists() else []
    if control and [r['sample_id'] for r in control]!=[r['sample_id'] for r in cfg['rows']]:
        raise ValueError('Incomplete or mismatched cached controls; manual review required')
    if not control:
      models['fwm']=load_fwm(cfg);fwm=activate(models,'fwm')
      with torch.inference_mode():
        for row in cfg['rows']:
            h,y=inputs(cfg,row); scores={}
            for key in ('positive','paraphrase','negative','negative_paraphrase'):
                z=tok.encode(row['control'][key],add_special_tokens=False)
                scores[key]=float(logps(fwm,frame_sequence(tok,h,row['timestamps'],z,y),tok).mean())
            z=tok.encode(row['control']['positive'],add_special_tokens=False)
            repeat=float(logps(fwm,frame_sequence(tok,h,row['timestamps'],z,y),tok).mean())
            margin=min(scores['positive'],scores['paraphrase'])-max(scores['negative'],scores['negative_paraphrase'])
            record=dict(sample_id=row['sample_id'],split=row['split'],scores=scores,margin=margin,
                        repeat_error=abs(repeat-scores['positive']),positive_wins=margin>cfg['reward_margin'])
            control.append(record);write(out/'FWM_CONTROL_REWARDS.json',control)
            event(out,stage='fwm_control_rewards',completed=len(control),total=len(cfg['rows']),last_margin=margin)
      fwm.cpu();gc.collect();torch.cuda.empty_cache()
    else:event(out,stage='reusing_completed_control_scores',control_sha256=digest(cached))
    wait_for_download(cfg,out)
    # Resource allocation can change while downloading; fail safely instead of occupying others' memory.
    free,_=torch.cuda.mem_get_info()
    if free<34096*1024**2:raise RuntimeError('GPU free memory fell below launch reserve after download')
    idm_tok=AutoTokenizer.from_pretrained(cfg['idm_base'],local_files_only=True)
    if tok.get_vocab()!=idm_tok.get_vocab() or tok.all_special_ids!=idm_tok.all_special_ids:
        raise ValueError('IDM/FWM tokenizers incompatible')
    models['idm']=load_idm(cfg);idm=activate(models,'idm');candidates=[]
    for i,row in enumerate(cfg['rows']):
        h,y=inputs(cfg,row);p=posterior_sequence(tok,h[-1],y)['input_ids']
        zs=[sample(idm,tok,p,42+i*100+g) for g in range(4)]
        item=dict(sample_id=row['sample_id'],split=row['split'],tokens=zs,
            texts=[tok.decode(z,skip_special_tokens=True) for z in zs],valid=[bool(text_ok(tok,z)) for z in zs])
        candidates.append(item);write(out/'IDM_CANDIDATES.json',candidates)
        event(out,stage='native_idm_candidates',completed=i+1,total=len(cfg['rows']),texts=item['texts'])
    copy=[]
    for i,row in enumerate(cfg['rows'][:2]):
        h,y=inputs(cfg,row);z=sample(idm,tok,posterior_sequence(tok,h[-1],h[-1])['input_ids'],1000+i,greedy=True)
        copy.append(dict(sample_id=row['sample_id'],text=tok.decode(z,skip_special_tokens=True),tokens=z,valid=bool(text_ok(tok,z))))
    write(out/'IDM_COPY_CONTROLS.json',copy)
    if 'fwm' not in models:models['fwm']=load_fwm(cfg)
    fwm=activate(models,'fwm')
    with torch.inference_mode():
        for row,item in zip(cfg['rows'],candidates):
            h,y=inputs(cfg,row)
            # Invalid text is recorded, but never injected as a model condition or GRPO target.
            item['rewards']=[float(logps(fwm,frame_sequence(tok,h,row['timestamps'],z,y),tok).mean()) if valid else None
                             for z,valid in zip(item['tokens'],item['valid'])]
            valid_rewards=[r for r in item['rewards'] if r is not None]
            item['reward_std']=float(np.std(valid_rewards)) if len(valid_rewards)>1 else 0.
            item['unique_valid']=len({t for t,v in zip(item['texts'],item['valid']) if v})
            write(out/'IDM_CANDIDATES.json',candidates)
            event(out,stage='candidate_reward_scores',sample_id=row['sample_id'],reward_std=item['reward_std'])
    valid_rate=sum(sum(r['valid']) for r in candidates)/(4*len(candidates))
    train_wins=sum(r['positive_wins'] for r in control if r['split']=='train')
    val_wins=sum(r['positive_wins'] for r in control if r['split']=='val')
    informative=sum(r['unique_valid']>=2 and r['reward_std']>=cfg['reward_margin'] for r in candidates if r['split']=='train')
    checks=dict(plain_text_rate=valid_rate,train_control_wins=train_wins,val_control_wins=val_wins,
        informative_train_groups=informative,max_repeat_error=max(r['repeat_error'] for r in control))
    passed=valid_rate>=.75 and train_wins>=3 and val_wins>=1 and informative>=3 and checks['max_repeat_error']<1e-5
    result=dict(passed=bool(passed),checks=checks,thresholds=cfg['gates'],physics_verified=False,
        note='Engineering gate only; assistant-authored controls are not independent physical ground truth.')
    write(out/'GATE.json',result);return result


def align_policy(model,tok,sample_value,mode):
    """Check update normalization against one-token generate-time logits before any update."""
    at=int(torch.where(sample_value['labels']!=-100)[0][0]);target=int(sample_value['labels'][at])
    x=sample_value['input_ids'][:at][None].cuda()
    with torch.no_grad():
        actual=logps(model,sample_value,tok,mode,.8)[0]
        scores=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1]
        masked,offset=restricted_logits(scores,mode,[i for i in tok.all_special_ids if i!=tok.eos_token_id],.8)
        expected=F.log_softmax(masked,-1)[target-offset]
    error=abs(float(actual)-float(expected))
    if error>.08:raise ValueError('Policy probability mismatch: '+str(error))
    return error


def train(cfg,out,tok,models):
    refs={role:state(model) for role,model in models.items()}; records=[]
    for role in ('fwm','idm'):
        model=models[role]; optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-7)
        for step,row in enumerate([r for r in cfg['rows'] if r['split']=='train']):
            if (out/'PAUSE_REQUESTED').exists():
                activate(models,role).save_pretrained(out/f'paused-{role}-{step}')
                torch.save({'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()},out/f'paused-{role}-{step}'/'training_state.pt')
                event(out,status='paused',stage='checkpoint_saved',training_started=True);return
            h,y=inputs(cfg,row);p=posterior_sequence(tok,h[-1],y)['input_ids'];seed=42000+step*100+(0 if role=='fwm' else 10000)
            idm=activate(models,'idm')
            zs=[sample(idm,tok,p,seed+g) for g in range(1 if role=='fwm' else 2)]
            if not all(text_ok(tok,z) for z in zs):raise ValueError('Training rollout produced invalid natural text; no retry/resampling')
            if role=='fwm':
                fwm=activate(models,'fwm');prompt=frame_sequence(tok,h,row['timestamps'],zs[0])['input_ids']
                ys=[sample(fwm,tok,prompt,seed+10+g,image=True) for g in range(2)]
                samples=[frame_sequence(tok,h,row['timestamps'],zs[0],yp) for yp in ys]
                idm=activate(models,'idm')
                with torch.no_grad():rewards=[float(logps(idm,text_sequence(posterior_sequence(tok,h[-1],yp)['input_ids'],zs[0]),tok).mean()) for yp in ys]
            else:
                samples=[text_sequence(p,z) for z in zs];fwm=activate(models,'fwm')
                with torch.no_grad():rewards=[float(logps(fwm,frame_sequence(tok,h,row['timestamps'],z,y),tok).mean()) for z in zs]
            model=activate(models,role);current_state=state(model);mode='image' if role=='fwm' else 'text'
            alignment=align_policy(model,tok,samples[0],mode)
            with torch.no_grad():old=[logps(model,s,tok,mode,.8).cpu() for s in samples]
            set_peft_model_state_dict(model,refs[role])
            with torch.no_grad():reference=[logps(model,s,tok,mode,.8).cpu() for s in samples]
            set_peft_model_state_dict(model,current_state)
            train_mode(model);optimizer.zero_grad(set_to_none=True);adv=advantages(rewards).cuda();total=0.
            informative=float(np.std(rewards))>=cfg['reward_margin']
            if informative:
                for j,s in enumerate(samples):
                    lp=logps(model,s,tok,mode,.8)
                    loss,_=grpo_loss(lp,old[j].cuda(),reference[j].cuda(),adv[j],beta=.04)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite GRPO loss')
                    (loss/2).backward();total+=float(loss.detach())/2
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid GRPO gradient')
                optimizer.step()
            else:norm=torch.tensor(0.)
            record=dict(role=role,step=step+1,sample_id=row['sample_id'],rewards=rewards,loss=total,
                reward_std=float(np.std(rewards)),optimizer_updated=informative,grad_norm=float(norm),
                alignment_error=alignment,peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
            records.append(record)
            with (out/'training_metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            torch.save({'samples':samples,'descriptions':zs,'rewards':rewards},out/f'rollout-{role}-{step+1}.pt')
            event(out,status='running',stage='alternating_grpo',training_started=True,**record)
        model.save_pretrained(out/f'final-{role}')
        torch.save({'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
                    'phase':role,'groups':4},out/f'final-{role}'/'training_state.pt')
        del optimizer;gc.collect()
    write(out/'TRAIN_RESULT.json',dict(completed=True,scheduled_groups=8,
        optimizer_updates={role:sum(r['optimizer_updated'] for r in records if r['role']==role) for role in models},
        physics_verified=False,causal_prediction_evaluated=False))
    # Fixed validation captions and teacher-forced scores are mechanism checks, not prediction accuracy.
    result=[]
    for row in [r for r in cfg['rows'] if r['split']=='val']:
        h,y=inputs(cfg,row);idm=activate(models,'idm');p=posterior_sequence(tok,h[-1],y)['input_ids']
        z=sample(idm,tok,p,42,greedy=True);fwm=activate(models,'fwm')
        with torch.no_grad():score=float(logps(fwm,frame_sequence(tok,h,row['timestamps'],z,y),tok).mean()) if text_ok(tok,z) else None
        result.append(dict(sample_id=row['sample_id'],text=tok.decode(z,skip_special_tokens=True),valid=bool(text_ok(tok,z)),reward=score))
    write(out/'POST_TRAIN_VALIDATION.json',result)
    event(out,status='completed',stage='pilot_finished',training_started=True,physics_verified=False,
        next_step='Review pre/post candidates and rollouts; extend to matched baseline/PAM and history-only inference only after review.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    cfg=json.loads((out/'config.json').read_text());models={}
    try:
        event(out,status='running',stage='input_checks',training_started=False,gpu=cfg['gpu'],log=str(out/'run.log'))
        for path,expected in cfg['input_hashes'].items():
            if digest(Path(path))!=expected:raise ValueError('Input changed: '+path)
        torch.set_num_threads(4);set_seed(42)
        if torch.cuda.device_count()!=1:raise ValueError('One GPU required')
        free,total=torch.cuda.mem_get_info()
        if free<34096*1024**2:raise RuntimeError('Insufficient launch free memory')
        torch.cuda.set_per_process_memory_fraction(30000*1024**2/total)
        tok=AutoTokenizer.from_pretrained(cfg['fwm_base'],local_files_only=True)
        gate=diagnostics(cfg,out,tok,models)
        if not gate['passed']:
            event(out,status='blocked_by_diagnostic',stage='gate_failed',training_started=False,gate=gate,
                next_step='Inspect FWM_CONTROL_REWARDS and IDM_CANDIDATES; no alternating training or legacy GRPO resume.');return
        event(out,stage='gate_passed',gate=gate)
        train(cfg,out,tok,models)
    except BaseException as exc:
        event(out,status='failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':main()
