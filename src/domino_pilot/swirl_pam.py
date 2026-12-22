"""Bounded action-free SWIRL adaptation and PAM reward ablation.

All roles share frozen base weights but keep independent CPU LoRA states.
PAM is a learned history-only transition prior, not a verified physics oracle.
"""
import argparse
import base64
import copy
import fcntl
import gc
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LogitsProcessor, LogitsProcessorList, AutoTokenizer, set_seed
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from domino.data import sha256
from future_frame.data import make_sequence, OFFSET, END
from future_frame.train import now
from .data import DominoSequence
from .diagnose import read, write, records, event, load_model, token_audit
from .train import forward
from .evaluate import evaluate
from .collect import aggregate, paired, KEYS
from .launch import snapshot

ARMS = ('SWIRL', 'SWIRL_PAM')
BAD_GPU = 'GPU-aa132e2c-447d-956e-bb3e-9264bccbbdc1'
DESCRIPTIONS = ('The objects remain nearly stationary.',
                'The objects undergo a small visible change.',
                'The objects undergo a large visible change.')
TEXT_CHOICES = None


def allowed_next(prefix, choices):
    allowed=sorted({seq[len(prefix)] for seq in choices if len(seq)>len(prefix) and list(seq[:len(prefix)])==list(prefix)})
    if not allowed:raise ValueError('Text outside the registered transition vocabulary')
    return allowed


class TransitionGrammar(LogitsProcessor):
    def __init__(self,start,choices):self.start,self.choices=start,choices
    def __call__(self,ids,scores):
        masked=torch.full_like(scores,-float('inf'))
        for i in range(len(ids)):
            allowed=allowed_next(ids[i,self.start:].tolist(),self.choices)
            masked[i,allowed]=scores[i,allowed]
        return masked


def grammar_logps(hidden,targets,head,temperature,choices):
    output=targets.tolist();values=[]
    for j,target in enumerate(output):
        allowed=allowed_next(output[:j],choices)
        if target not in allowed:raise ValueError('Illegal text policy target')
        logits=F.linear(hidden[j:j+1],head.weight[allowed],None if head.bias is None else head.bias[allowed]).float()/temperature
        values.append(F.log_softmax(logits,-1)[0,allowed.index(target)])
    return torch.stack(values)


def configure_language(tok,cfg):
    global TEXT_CHOICES
    TEXT_CHOICES=([tok.encode(s,add_special_tokens=False)+[tok.eos_token_id] for s in DESCRIPTIONS]
                  if cfg.get('revision')=='grounded_v2' else None)
    if TEXT_CHOICES:
        forbidden=set(tok.all_special_ids)-{tok.eos_token_id}
        if any(forbidden.intersection(z) for z in TEXT_CHOICES):raise ValueError('Special token in transition dictionary')


def activity_class(row,threshold):
    d=row['future_motion_density']
    return 0 if d==0 else (1 if d<=threshold else 2)


def select_grounded_rows(rows):
    train=[r for r in rows if r['split']=='train']
    threshold=float(np.median([r['future_motion_density'] for r in train if r['future_motion_density']>0]))
    chosen=[];seen=set()
    for c,count in ((0,2),(1,3),(2,3)):
        candidates=sorted((r for r in train if activity_class(r,threshold)==c),
            key=lambda r:hashlib.sha256(('42:grounded:'+r['sample_id']).encode()).hexdigest())
        added=0
        for row in candidates:
            if row['scene_id'] in seen:continue
            chosen.append(row);seen.add(row['scene_id']);added+=1
            if added==count:break
        if added!=count:raise ValueError('Insufficient distinct training scenes for transition classes')
    return chosen,threshold


def select_gpu(resources, excluded=()):
    choices = [(i, v) for i, v in resources.items()
               if v['uuid'] != BAD_GPU and v['uuid'] not in excluded and v['free_mib'] >= 34096]
    return min(choices, key=lambda x: (x[1]['utilization'], -x[1]['free_mib'])) if choices else None


def advantages(rewards):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim != 1 or len(r) < 2 or not torch.isfinite(r).all():
        raise ValueError('Need a finite within-prompt reward group')
    return (r-r.mean())/(r.std()+1e-4)


def grpo_loss(current, old, reference, advantage, beta=.04):
    ratio = (current-old).exp()
    policy = torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
    delta = reference-current
    kl = delta.exp()-delta-1
    return (-policy+beta*kl).mean(), kl.mean()


class Vocabulary(LogitsProcessor):
    def __init__(self, visual): self.visual = visual
    def __call__(self, ids, scores):
        if self.visual: scores[:, :OFFSET] = -float('inf')
        else: scores[:, OFFSET:] = -float('inf')
        return scores


def image_blocks(tok, frames):
    boi, eoi = (tok.encode(t, add_special_tokens=False)[0] for t in ('<boi>', '<eoi>'))
    ids = [tok.bos_token_id]
    for frame in frames:
        frame = torch.as_tensor(frame).flatten().tolist()
        if len(frame) != 1024 or min(frame) < OFFSET or max(frame) >= END:
            raise ValueError('Bad visual frame')
        ids += [boi]+frame+[eoi]
    return ids


def latent_prompt(tok, history, times, future=None):
    """Only the posterior may receive future; causal prior has no target argument at call sites."""
    frames = list(history) + ([] if future is None else list(future))
    ids = image_blocks(tok, frames)
    rel = np.asarray(times)-times[2]
    timing = ' Historical times: '+','.join(f'{v:.6f}' for v in rel[:3])+'. Future times: '+','.join(f'{v:.6f}' for v in rel[3:])+'.'
    instruction = ('\nDescribe the observed physical scene transition from the three historical images to the two future images.'
                   if future is not None else
                   '\nPredict the natural evolution of the scene at the next two requested times from these three historical images only.')
    instruction += timing+' Briefly describe object motion and interactions in English, without inventing external control actions. Description:'
    if TEXT_CHOICES:
        instruction += ' Choose exactly one observed-change category: '+' | '.join(DESCRIPTIONS)+' Answer:'
    return torch.tensor(ids+tok.encode(instruction, add_special_tokens=False), dtype=torch.long)


def fwm_sequence(tok, history, times, latent_ids, future=None):
    s = make_sequence(tok, torch.as_tensor(history).tolist(), [] if future is None else torch.as_tensor(future).tolist(), times)
    at = s['prompt_length']-1
    forbidden=set(getattr(tok,'all_special_ids',[]))-{getattr(tok,'eos_token_id',None)}
    if forbidden.intersection(latent_ids):raise ValueError('Special boundary token in FWM text condition')
    latent_ids=[v for v in latent_ids if v!=getattr(tok,'eos_token_id',None)]
    context = tok.encode('\nPredicted transition: ', add_special_tokens=False)+list(latent_ids)+tok.encode('\n', add_special_tokens=False)
    s['input_ids'] = torch.cat((s['input_ids'][:at], torch.tensor(context), s['input_ids'][at:]))
    s['labels'] = torch.cat((s['labels'][:at], torch.full((len(context),), -100), s['labels'][at:]))
    s['prompt_length'] += len(context)
    if len(s['input_ids']) > 6144: raise ValueError('No truncation allowed')
    return s


def text_sequence(prompt, output):
    return dict(input_ids=torch.cat((prompt, torch.tensor(output, dtype=torch.long))),
                labels=torch.cat((torch.full_like(prompt, -100), torch.tensor(output, dtype=torch.long))))


def state(model):
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def set_state(model, weights):
    set_peft_model_state_dict(model, weights)


def train_mode(model):
    model.train()
    # The behavior and update policy must agree: no stochastic dropout in GRPO.
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout): layer.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})


def selected_logps(model, sample, visual, temperature=1., policy=False):
    ids = sample['input_ids'][None].cuda(); labels = sample['labels'][None].cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        hidden = model.get_base_model().model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        valid = labels[:, 1:] != -100
        h, targets = hidden[:, :-1][valid], labels[:, 1:][valid]
        lo, hi = (OFFSET, END) if visual else (0, OFFSET)
        if not len(targets) or (targets < lo).any() or (targets >= hi).any(): raise ValueError('Invalid policy targets')
        head = model.get_output_embeddings()
        if not visual and policy and TEXT_CHOICES:
            # Exact normalization of the same prefix grammar used by sampling.
            return grammar_logps(h,targets,head,temperature,TEXT_CHOICES)
        def piece(states, labels):
            logits = F.linear(states, head.weight[lo:hi], None if head.bias is None else head.bias[lo:hi]).float()/temperature
            return -F.cross_entropy(logits, labels-lo, reduction='none')
        size = 128 if visual else 16
        values = [checkpoint(piece, h[i:i+size], targets[i:i+size], use_reentrant=False)
                  if torch.is_grad_enabled() else piece(h[i:i+size], targets[i:i+size]) for i in range(0, len(h), size)]
    return torch.cat(values)


@torch.no_grad()
def sample_text(model, tok, prompt, cfg, seed, greedy=False):
    set_seed(seed); model.eval(); model.gradient_checkpointing_disable()
    kw = {} if greedy else dict(temperature=cfg['temperature'], top_p=1., top_k=0)
    ids = prompt[None].cuda()
    processors=[TransitionGrammar(len(prompt),TEXT_CHOICES)] if TEXT_CHOICES else [Vocabulary(False)]
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
        max_new_tokens=cfg['latent_max_tokens'], do_sample=not greedy, use_cache=True,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        logits_processor=LogitsProcessorList(processors), **kw)[0, len(prompt):].cpu().tolist()
    if tok.eos_token_id in out: out = out[:out.index(tok.eos_token_id)+1]
    return out


@torch.no_grad()
def sample_future(model, tok, history, times, latent, cfg, seed):
    set_seed(seed); model.eval(); model.gradient_checkpointing_disable()
    ids = fwm_sequence(tok, history, times, latent)['input_ids'][None].cuda()
    boi, eoi = (tok.encode(t, add_special_tokens=False)[0] for t in ('<boi>', '<eoi>'))
    frames = []
    for h in range(2):
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
            temperature=cfg['temperature'], top_p=1., top_k=0, use_cache=True,
            min_new_tokens=1024, max_new_tokens=1024, eos_token_id=None, pad_token_id=tok.pad_token_id,
            logits_processor=LogitsProcessorList([Vocabulary(True)]))[:, -1024:]
        frames.append(out[0].cpu())
        ids = torch.cat((ids, out, torch.tensor([[eoi, boi]], device='cuda')), 1)
    return torch.stack(frames)


def ds_rows(cfg, rows, tok):
    ds = DominoSequence(cfg['data'], rows[0]['split'], tok)
    ds.rows = copy.deepcopy(rows)
    return ds


def select_rows(rows):
    # Training-only selection; no dev score/window selection.
    candidates = sorted((r for r in rows if r['split']=='train' and r.get('motion_bin',0)>0),
                        key=lambda r: hashlib.sha256(('42:'+r['sample_id']).encode()).hexdigest())
    selected=[]; scenes=set()
    for row in candidates:
        if row['scene_id'] not in scenes:
            scenes.add(row['scene_id']);selected.append(row)
        if len(selected)==8:break
    if len(selected)!=8: raise ValueError('Need eight distinct training trajectories')
    val=sorted((r for r in rows if r['split']=='val'),key=lambda r:hashlib.sha256(('42:'+r['sample_id']).encode()).hexdigest())[:4]
    if {r['scene_id'] for r in selected}&{r['scene_id'] for r in val}:raise ValueError('Split overlap')
    return selected,val


def valid_latent(tok, tokens):
    text=tok.decode(tokens, skip_special_tokens=True).strip()
    if TEXT_CHOICES:return list(tokens) in TEXT_CHOICES,text
    forbidden=set(getattr(tok,'all_special_ids',[]))-{getattr(tok,'eos_token_id',None)}
    bad=any(s in text.lower() for s in ('outpaint','style transfer','sepia','comic book','snowy winter'))
    return not forbidden.intersection(tokens) and not bad and len(text.split())>=3 and sum(c.isalpha() for c in text)>=8, text


def prepare(cfg, out):
    """Verify visual/text interfaces before spending the paired RL budget."""
    tok=AutoTokenizer.from_pretrained(cfg['base']);ds=ds_rows(cfg,cfg['train_rows'],tok)
    model=load_model(cfg,cfg['initial_checkpoint'],trainable=True)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):
        raise ValueError('Unexpected trainable base parameter')
    initial=state(model);examples=[]
    for i,row in enumerate(ds.rows):
        x=ds.inputs(i); y=ds.tokens(row['target_vq'])
        prompt=latent_prompt(tok,x['history_codes'],row['timestamps'],y)
        tokens=(TEXT_CHOICES[activity_class(row,cfg['activity_threshold'])] if TEXT_CHOICES
                else sample_text(model,tok,prompt,cfg,42+i))
        ok,text=valid_latent(tok,tokens)
        examples.append(dict(sample_id=row['sample_id'],tokens=tokens,text=text,valid=ok,
            supervision='train RGB-change density weak label' if TEXT_CHOICES else 'unvalidated model pseudo-description'))
        write(out/'latent_examples.json',examples)
        event(out,'posterior_bootstrap',completed=i+1,total=len(ds),latent=text,valid=ok)
        if not ok:raise ValueError('Initial IDM interface produced invalid text; paired RL not launched')
    if len({r['text'] for r in examples})<2:raise ValueError('Collapsed initial transition descriptions')
    # All three interfaces receive the same training-only pseudo-labels.
    # Each role starts from identical initial adapter; no role overwrites another.
    for role in ('fwm','idm','pam'):
        set_state(model,initial);optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['warmup_lr'],weight_decay=.01)
        for step in range(cfg['warmup_steps']):
            i=step%len(ds);row=ds.rows[i];x=ds.inputs(i);z=examples[i]['tokens'];y=ds.tokens(row['target_vq'])
            if role=='fwm': s=fwm_sequence(tok,x['history_codes'],row['timestamps'],z,y)
            else:
                # IDM learns both the posterior and a causal prediction interface.
                posterior=role=='idm' and (step//len(ds))%2==0
                s=text_sequence(latent_prompt(tok,x['history_codes'],row['timestamps'],y if posterior else None),z)
            train_mode(model);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=forward(model,None,s,0.)
            if not torch.isfinite(loss):raise ValueError('Nonfinite warmup loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid warmup gradient')
            optimizer.step();event(out,'interface_warmup',role=role,step=step+1,total=cfg['warmup_steps'],ce=float(loss),grad_norm=float(norm))
        dest=out/role;model.save_pretrained(dest,safe_serialization=True)
        del optimizer;gc.collect();torch.cuda.empty_cache()
    # Test that appending z and the selected-vocabulary scorer match actual model logits.
    set_state(model,load_file(str(out/'fwm/adapter_model.safetensors')));model.eval();model.gradient_checkpointing_disable()
    x=ds.inputs(0);row=ds.rows[0];s=fwm_sequence(tok,x['history_codes'],row['timestamps'],examples[0]['tokens'],ds.tokens(row['target_vq']))
    with torch.no_grad():
        lp=selected_logps(model,s,True,cfg['temperature'])
        prefix=s['input_ids'][:s['prompt_length']][None].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(input_ids=prefix,use_cache=False,logits_to_keep=1).logits[0,-1,OFFSET:END].float()/cfg['temperature']
        expected=F.log_softmax(logits,-1)[s['labels'][s['prompt_length']]-OFFSET]
    discrepancy=abs(float(lp[0])-float(expected))
    if discrepancy>.08:raise ValueError('Policy likelihood alignment failed: '+str(discrepancy))
    # A matched causal warm-start reference separates interface warmup from RL.
    weights={role:load_file(str(out/role/'adapter_model.safetensors')) for role in ('fwm','idm','pam')}
    if TEXT_CHOICES:weights['proposal']=weights['idm']
    # Audit whether the learned posterior notices changes to future images.
    # This is a training-only sensitivity check, not a physical correctness test.
    set_state(model,weights['idm']);sensitivity=[]
    for i in range(3):
        x=ds.inputs(i);row=ds.rows[i];z=examples[i]['tokens']
        variants={'observed':ds.tokens(row['target_vq']),
                  'copy_last':x['history_codes'][-1:].expand(2,-1),
                  'other_scene':ds.tokens(ds.rows[(i+1)%len(ds)]['target_vq'])}
        scores={}
        with torch.no_grad():
            for name,y in variants.items():
                scores[name]=float(selected_logps(model,text_sequence(latent_prompt(tok,x['history_codes'],row['timestamps'],y),z),False).mean())
        sensitivity.append(dict(sample_id=row['sample_id'],scores=scores))
    write(out/'posterior_sensitivity.json',sensitivity)
    if max(max(r['scores'].values())-min(r['scores'].values()) for r in sensitivity)<1e-5:
        raise ValueError('Posterior insensitive to future images; paired RL not launched')
    text_error=None
    if TEXT_CHOICES:
        x=ds.inputs(0);row=ds.rows[0];z=examples[0]['tokens']
        prompt=latent_prompt(tok,x['history_codes'],row['timestamps'],ds.tokens(row['target_vq']))
        branch=next(j for j in range(len(z)) if len(allowed_next(z[:j],TEXT_CHOICES))>1)
        with torch.no_grad():
            actual=selected_logps(model,text_sequence(prompt,z),False,cfg['temperature'],policy=True)[branch]
            prefix=torch.cat((prompt,torch.tensor(z[:branch],dtype=torch.long)))[None].cuda()
            allowed=allowed_next(z[:branch],TEXT_CHOICES)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(input_ids=prefix,use_cache=False,logits_to_keep=1).logits[0,-1,allowed].float()/cfg['temperature']
            expected=F.log_softmax(logits,-1)[allowed.index(z[branch])]
        text_error=abs(float(actual)-float(expected))
        if text_error>.08:raise ValueError('Constrained text policy likelihood alignment failed')
    write(out/'likelihood_checks.json',dict(visual_error=discrepancy,text_error=text_error,passed=True))
    event(out,'common_warm_start_dev')
    common_ok=evaluate_arm(cfg,out,model,tok,weights)
    if not common_ok:raise ValueError('Common causal warm-start failed collapse screen')
    write(out/'RESULT.json',dict(completed=True,policy_likelihood_first_token_error=discrepancy,
        pseudo_labels=len(examples),warmup_steps_per_role=cfg['warmup_steps'],physics_verified=False))


class PlannedDataset(DominoSequence):
    def __init__(self,cfg,tok,plans):
        super().__init__(cfg['data'],'dev',tok);self.plans=plans
    def inputs(self,index):
        sample=super().inputs(index);row=self.rows[index]
        z=self.plans[row['sample_id']]
        sample.update(fwm_sequence(self.tokenizer,sample['history_codes'],row['timestamps'],z))
        sample['boi_positions']=[sample['prompt_length']-1]
        return sample


def evaluate_arm(cfg,out,model,tok,weights):
    ds=DominoSequence(cfg['data'],'dev',tok);plans={}
    # V2: a frozen causal IDM proposal is common; PAM is reward-only.
    set_state(model,weights['proposal'] if cfg.get('revision')=='grounded_v2' else weights['pam'])
    for i,row in enumerate(ds.rows):
        x=ds.inputs(i)
        z=sample_text(model,tok,latent_prompt(tok,x['history_codes'],row['timestamps']),cfg,42,greedy=True)
        ok,text=valid_latent(tok,z)
        if not ok:raise ValueError('Invalid causal inference plan')
        plans[row['sample_id']]=z
    write(out/'inference_plans.json',plans)
    set_state(model,weights['fwm']);ds=PlannedDataset(cfg,tok,plans)
    ok=evaluate(model,None,ds,cfg,out/'dev');token_audit(ds,out/'dev')
    return ok


def train_arm(cfg,out,arm):
    tok=AutoTokenizer.from_pretrained(cfg['base']);train=ds_rows(cfg,cfg['train_rows'],tok)
    prepared=Path(cfg['run'])/'prepare'
    weights={role:load_file(str(prepared/role/'adapter_model.safetensors')) for role in ('fwm','idm','pam')}
    if TEXT_CHOICES:weights['proposal']=copy.deepcopy(weights['idm'])
    references=copy.deepcopy(weights)
    model=load_model(cfg,str(prepared/'fwm'),trainable=True)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):
        raise ValueError('Unexpected trainable base parameter')
    write(out/'initialization.json',{role:sha256(prepared/('idm' if role=='proposal' else role)/'adapter_model.safetensors') for role in weights})
    lamb=cfg['pam_weight'] if arm=='SWIRL_PAM' else 0.
    metrics=[];start=time.monotonic()
    for cycle in range(cfg['cycles']):
        for role in ('fwm','idm'):
            set_state(model,weights[role])
            optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=.01)
            for step in range(cfg['steps_per_phase']):
                i=step%len(train);row=train.rows[i];x=train.inputs(i);history=x['history_codes'];times=row['timestamps'];target=train.tokens(row['target_vq'])
                seed=cfg['seed']+cycle*10000+(0 if role=='fwm' else 5000)+step*100
                event(out,'rollout',arm=arm,cycle=cycle+1,role=role,step=step+1,total=cfg['steps_per_phase'])
                candidates=[];reward_base=[];reward_pam=[]
                if role=='fwm':
                    set_state(model,weights['idm']);z=sample_text(model,tok,latent_prompt(tok,history,times,target),cfg,seed)
                    if not valid_latent(tok,z)[0]:raise ValueError('Invalid posterior action')
                    set_state(model,weights['fwm'])
                    for g in range(cfg['group_size']):
                        y=sample_future(model,tok,history,times,z,cfg,seed+g+1)
                        candidates.append((fwm_sequence(tok,history,times,z,y),y))
                    set_state(model,weights['idm']);model.eval()
                    inferred=[]
                    for g,(s,y) in enumerate(candidates):
                        prompt=latent_prompt(tok,history,times,y)
                        with torch.no_grad():reward_base.append(float(selected_logps(model,text_sequence(prompt,z),False).mean()))
                        # Candidate-dependent prior score; a constant p(z|history) would cancel!
                        inferred.append(sample_text(model,tok,prompt,cfg,seed+g+50,greedy=True))
                    set_state(model,weights['pam']);model.eval()
                    for zh in inferred:
                        with torch.no_grad():reward_pam.append(float(selected_logps(model,text_sequence(latent_prompt(tok,history,times),zh),False).mean()))
                else:
                    prompt=latent_prompt(tok,history,times,target);set_state(model,weights['idm'])
                    zs=[sample_text(model,tok,prompt,cfg,seed+g+1) for g in range(cfg['group_size'])]
                    candidates=[(text_sequence(prompt,z),z) for z in zs]
                    set_state(model,weights['fwm']);model.eval()
                    for z in zs:
                        with torch.no_grad():reward_base.append(float(selected_logps(model,fwm_sequence(tok,history,times,z,target),True).mean()))
                    set_state(model,weights['pam']);model.eval()
                    for z in zs:
                        with torch.no_grad():reward_pam.append(float(selected_logps(model,text_sequence(latent_prompt(tok,history,times),z),False).mean()))
                rewards=np.asarray(reward_base)+lamb*np.asarray(reward_pam)
                adv=advantages(rewards).cuda()
                pam_advantage_delta=float((advantages(np.asarray(reward_base)+cfg['pam_weight']*np.asarray(reward_pam))-advantages(reward_base)).square().mean().sqrt())
                # Score old/reference under the same temperature and vocabulary as sampling.
                set_state(model,references[role]);model.eval()
                with torch.no_grad():ref=[selected_logps(model,s,role=='fwm',cfg['temperature'],policy=True).cpu() for s,_ in candidates]
                set_state(model,weights[role]);model.eval()
                with torch.no_grad():old=[selected_logps(model,s,role=='fwm',cfg['temperature'],policy=True).cpu() for s,_ in candidates]
                train_mode(model);optimizer.zero_grad(set_to_none=True);loss_total=0.;kl_total=0.
                for g,(s,_) in enumerate(candidates):
                    lp=selected_logps(model,s,role=='fwm',cfg['temperature'],policy=True)
                    loss,kl=grpo_loss(lp,old[g].cuda(),ref[g].cuda(),adv[g],cfg['beta'])
                    if not torch.isfinite(loss):raise ValueError('Nonfinite GRPO loss')
                    (loss/cfg['group_size']).backward();loss_total+=float(loss.detach())/cfg['group_size'];kl_total+=float(kl.detach())/cfg['group_size']
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):raise ValueError('Invalid gradient')
                informative=bool(np.std(rewards)>=1e-6)
                if informative and norm<=0:raise ValueError('No GRPO gradient')
                # Identical sampled descriptions yield no group-relative signal.
                # Count the scheduled group, but do not invent an update or retry.
                if informative:optimizer.step()
                weights[role]=state(model)
                record=dict(arm=arm,cycle=cycle+1,role=role,step=step+1,sample_id=row['sample_id'],
                    base_rewards=reward_base,pam_rewards=reward_pam,pam_weight=lamb,rewards=rewards.tolist(),
                    pam_advantage_delta_rms=pam_advantage_delta,
                    optimizer_updated=informative,reward_std=float(np.std(rewards)),loss=loss_total,kl=kl_total,grad_norm=float(norm),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,elapsed_seconds=time.monotonic()-start)
                metrics.append(record)
                with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
                event(out,'training',**record)
                audit=out/'rollouts'/f'cycle{cycle+1}_{role}_step{step+1}';audit.mkdir(parents=True)
                for g,(s,completion) in enumerate(candidates):torch.save(dict(input_ids=s['input_ids'],labels=s['labels'],completion=completion),audit/f'{g}.pt')
            set_state(model,weights[role]);model.save_pretrained(out/f'cycle-{cycle+1}-{role}',safe_serialization=True)
            del optimizer;gc.collect();torch.cuda.empty_cache()
    for role in ('fwm','idm'):
        set_state(model,weights[role]);model.save_pretrained(out/f'final-{role}',safe_serialization=True)
    pam_effect=max(r['pam_advantage_delta_rms'] for r in metrics)>=1e-4
    event(out,'dev_generation',arm=arm)
    ok=evaluate_arm(cfg,out,model,tok,weights)
    write(out/'RESULT.json',dict(completed=True,collapse_screen_passed=ok,physics_verified=False,
        fwm_checkpoint=str(out/'final-fwm'),idm_checkpoint=str(out/'final-idm'),steps=len(metrics),
        optimizer_updates=sum(r['optimizer_updated'] for r in metrics),pam_relative_advantage_effect=bool(pam_effect)))


def collect(root):
    cfg=read(root/'config.json');available={}
    for arm in ARMS:
        if (root/arm/'RESULT.json').exists() and read(root/arm/'RESULT.json').get('completed'):
            rr=records(root/arm/'dev/metrics.jsonl')
            if len(rr)!=32 or len({(r['scene_id'],r['horizon']) for r in rr})!=32:raise ValueError('Incomplete dev pairs')
            available[arm]=rr
    result=dict(complete=len(available)==2,physics_verified=False,scope=cfg['baseline_scope']+' '+cfg['pam_scope']+' One seed; 16 reused dev scenes; final test untouched.')
    lines=['# SWIRL / SWIRL + PAM 小规模配对','',result['scope'],'']
    if available:
        rr=records(Path(cfg['prior'])/'DENSE/dev/metrics.jsonl');available['SFT']=rr
        available['CAUSAL_WARM_START']=records(root/'prepare/dev/metrics.jsonl')
        scenes={a:aggregate(r) for a,r in available.items()}
        scenes['RAW_COPY']=aggregate(rr,copy=True)
        codec=records(Path(cfg['prior']).parent.parent/'domino_data_rebuild/20260920T083605Z/codec/metrics.jsonl')
        scenes['VQ_COPY']=aggregate([r['vq_copy']|dict(scene_id=r['scene_id'],native_split='val') for r in codec])
        result['means']={a:{k:float(np.mean([r[k] for r in ss.values() if r.get(k) is not None])) if any(r.get(k) is not None for r in ss.values()) else None for k in KEYS} for a,ss in scenes.items()}
        lines+=['| 模型 | Global LPIPS ↓ | Motion LPIPS ↓ | Motion SSIM ↑ | Background LPIPS ↓ |','|---|---:|---:|---:|---:|']
        for a,m in result['means'].items():lines.append('| '+a+' | '+' | '.join(f'{m[k]:.5f}' for k in ('global_lpips','motion_lpips','motion_ssim','background_lpips'))+' |')
        if result['complete']:
            if read(root/ARMS[0]/'initialization.json')!=read(root/ARMS[1]/'initialization.json'):raise ValueError('Initialization mismatch')
            if read(root/ARMS[0]/'inference_plans.json')!=read(root/ARMS[1]/'inference_plans.json'):raise ValueError('Unequal history-only evaluation plans')
            result['paired']={a:{k:paired(scenes[a],scenes['SWIRL_PAM'],k) for k in KEYS} for a in ('SWIRL','SFT','CAUSAL_WARM_START','VQ_COPY')}
            for pp in result['paired'].values():
                for v in pp.values():v['unit']='scene; horizons averaged; 2000 paired bootstrap; reused native-val dev'
            result['token_audits']={a:read(root/a/'dev/token_audit.json') for a in ARMS}
            ci=result['paired']['SWIRL']['motion_lpips']['ci95']
            result['decision']='MOTION_GAIN_REQUIRES_REVIEW' if ci and ci[1]<0 else 'NO_CLEAR_MOTION_GAIN'
            result['training_checks']={a:read(root/a/'RESULT.json') for a in ARMS}
            if not result['training_checks']['SWIRL_PAM'].get('pam_relative_advantage_effect',False):
                result['decision']='PAM_RELATIVE_ADVANTAGE_GATE_FAILED'
            lines+=['','PAM − SWIRL motion LPIPS: '+str(result['paired']['SWIRL']['motion_lpips']), '',result['decision']]
            ordered=sorted(scenes['SWIRL'],key=lambda sid:(scenes['SWIRL_PAM'][sid]['motion_lpips'] or 0)-(scenes['SWIRL'][sid]['motion_lpips'] or 0))
            page=['<!doctype html><meta charset="utf-8"><style>img{width:230px}body{font-family:sans-serif}</style><h1>SWIRL / PAM pilot</h1>']
            for sid in dict.fromkeys(ordered[:3]+ordered[-3:]):
                page.append('<h2>'+html.escape(sid)+'</h2><table><tr><th>Last input</th><th>GT</th><th>SFT</th><th>SWIRL</th><th>SWIRL+PAM</th></tr>')
                for h in (1,2):
                    sel={a:next(r for r in available[a] if r['scene_id']==sid and r['horizon']==h) for a in ('SFT',)+ARMS}
                    paths=[sel['SFT']['source_path'],sel['SFT']['target_path']]+[sel[a]['prediction_path'] for a in ('SFT',)+ARMS]
                    page.append('<tr>'+''.join('<td><img src="data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()+'"></td>' for p in paths)+'</tr>')
                page.append('</table>')
            (root/'comparison.html').write_text(''.join(page))
    write(root/'RESULTS.json',result);(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (root/'NEXT_STEPS.md').write_text('# 完成后检查\n\n先看 REPORT.md、RESULTS.json 与 comparison.html。比较 SWIRL_PAM-SWIRL 的 motion LPIPS/SSIM 与背景、有效性、VQ 复制；再比较共同接口预热参考，避免把预热收益归因于 GRPO。核查 PAM 组内优势实际变化、KL、潜文本多样性。\n\n如失败，仅检查相应 STATUS.json 与日志最后 40 行，保留全部 checkpoint，不自动扩大训练或改奖励。方法改善也仅支持此先验约束的开发集结果，不直接证明物理规律；最终测试仍保留。\n')
    return result


def worker(root,stage):
    cfg=read(root/'config.json');out=root/stage;torch.set_num_threads(4)
    try:
        configure_language(AutoTokenizer.from_pretrained(cfg['base']),cfg)
        for name,h in read(root/'code_hashes.json').items():
            if sha256(root/'code'/name)!=h:raise ValueError('Frozen code changed: '+name)
        for path,h in cfg['input_hashes'].items():
            if sha256(Path(path))!=h:raise ValueError('Input changed: '+path)
        event(out,'starting',stage_name=stage,status='running')
        if stage=='prepare':prepare(cfg,out)
        else:train_arm(cfg,out,stage)
        event(out,'finished',status='completed')
    except BaseException as e:
        event(out,'failed',status='failed',error=repr(e));traceback.print_exc();raise


def controller(root):
    lock=(root/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=read(root/'RUN_STATUS.json');status.update(status='running',controller_pid=os.getpid(),controller_session=os.getsid(0));write(root/'RUN_STATUS.json',status)
    children={}
    def start(stage,excluded=()):
        choice=select_gpu(snapshot(),excluded)
        if choice is None:return False
        gpu,resource=choice;dest=root/stage;dest.mkdir(exist_ok=False)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=resource['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000')
        with (dest/'run.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-m','domino_pilot.swirl_pam','--root',str(root),'--worker',stage],env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children[stage]=child;status['jobs'][stage]=dict(status='running',pid=child.pid,session=child.pid,gpu=gpu,resource=resource,
            started=now(),log=str(dest/'run.log'),output=str(dest),config=str(root/'config.json'))
        if stage in ARMS:status['grpo_started']=True
        write(root/'RUN_STATUS.json',status);return True
    def finish(stage):
        code=children[stage].wait();p=root/stage/'RESULT.json';ok=code==0 and p.exists() and read(p)['completed']
        status['jobs'][stage].update(status='completed' if ok else 'failed',exit_code=code,finished=now());write(root/'RUN_STATUS.json',status);return ok
    try:
        if not start('prepare'):status.update(status='resource_unavailable',blocked_stage='prepare');return
        if not finish('prepare'):status.update(status='failed',blocked_stage='prepare');return
        first=start(ARMS[0]);excluded=() if not first else (status['jobs'][ARMS[0]]['resource']['uuid'],)
        second=start(ARMS[1],excluded)
        if first:finish(ARMS[0])
        if not second:second=start(ARMS[1])
        if second:finish(ARMS[1])
        result=collect(root)
        status.update(status='completed' if result['complete'] else 'incomplete',finished=now())
    except BaseException as e:
        status.update(status='controller_failed',error=repr(e));traceback.print_exc()
    finally:
        if status.get('blocked_stage')=='prepare':
            for arm in ARMS:status['jobs'][arm].update(status='blocked_by_prepare')
        status.setdefault('finished',now())
        try:
            collect(root)
        except BaseException as e:
            status.update(status='collection_failed',collection_error=repr(e));traceback.print_exc()
        finally:
            write(root/'RUN_STATUS.json',status);lock.close()


def launch(root,prior):
    root.mkdir(parents=True,exist_ok=False);prior=prior.resolve();repo=Path.cwd().resolve()
    old=read(prior/'config.json')
    if read(prior/'RUN_STATUS.json')['status']!='completed':raise ValueError('SFT run must be complete')
    rows=records(Path(old['data'])/'manifest.jsonl');_,val=select_rows(rows)
    train,activity_threshold=select_grounded_rows(rows)
    cfg=dict(base=old['base'],vae=old['vae'],data=old['data'],prior=str(prior),run=str(root),seed=42,
        initial_checkpoint=str(prior/'DENSE/checkpoint-1024'),train_rows=train,val_rows=val,
        cycles=2,steps_per_phase=8,group_size=4,learning_rate=1e-6,beta=.04,temperature=.75,latent_max_tokens=48,
        warmup_steps=96,warmup_lr=1e-5,pam_weight=.2,pam_mode='history_image_reward_only',
        revision='grounded_v2',activity_threshold=activity_threshold,descriptions=DESCRIPTIONS,
        decode=dict(greedy=True,tokens_per_frame=1024,use_cache=True),physics_verified=False,
        baseline_scope='SWIRL reciprocal rewards adapted to 3-to-2 action-free prediction; common frozen causal IDM proposal, no PAM proposal in baseline; only PAM reward coefficient differs.',
        pam_scope='Reward-only prior learned from train RGB-change weak labels; stationary/small/large change, not physical-law supervision.',
        budget='Each arm: 16 FWM + 16 IDM scheduled groups; zero-variance groups skip optimizer update without resampling; PAM weight 0 vs 0.2; shared three-role 96-step warmup.')
    paths=[prior/'DENSE/checkpoint-1024/adapter_model.safetensors',prior/'DENSE/checkpoint-1024/adapter_config.json',
           Path(old['base'])/'config.json',Path(old['data'])/'manifest.jsonl',Path(old['data'])/'motion_mask_v1.json',
           Path(old['data'])/'file_hashes.json']
    cfg['input_hashes']={str(p):sha256(p) for p in paths}
    write(root/'config.json',cfg)
    (root/'code').mkdir()
    for package in ('domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(repo/'src'/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(repo/'src/image_tokenizer.py',root/'code/image_tokenizer.py')
    write(root/'code_hashes.json',{str(p.relative_to(root/'code')):sha256(p) for p in (root/'code').rglob('*.py')})
    write(root/'RUN_STATUS.json',dict(status='queued',created=now(),host=socket.gethostname(),jobs={s:dict(status='queued') for s in ('prepare',)+ARMS},
        config=str(root/'config.json'),grpo_started=False,final_test_evaluated=False,high_load_sharing=True,excluded_gpu_uuid=BAD_GPU))
    collect(root)
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',PYTHONUNBUFFERED='1')
    with (root/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','domino_pilot.swirl_pam','--root',str(root),'--controller'],env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(root=str(root),controller_pid=child.pid,session=child.pid)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prior');p.add_argument('--controller',action='store_true');p.add_argument('--worker',choices=('prepare',)+ARMS);a=p.parse_args();root=Path(a.root).resolve()
    if a.worker:worker(root,a.worker)
    elif a.controller:controller(root)
    else:launch(root,Path(a.prior))


if __name__=='__main__':main()
