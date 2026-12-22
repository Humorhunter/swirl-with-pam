"""Versioned 256-run data rebuild and finite uniform/stratified B-SEQ experiment."""
import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch

from domino.data import sha256
from domino_action_free.data import motion_mask
from domino_action_free.train import tensor_hash
from future_frame.train import now
from .data import DominoSequence
from .diagnose import read, records, write, event, select_gpu, load_model, token_audit, codec
from .launch import snapshot
from .train import forward, validation, save
from .evaluate import evaluate
from .preflight import verify_vq
from .collect import aggregate, paired, KEYS

ARMS=('UNIFORM','STRATIFIED')


def rank(value, salt='v2'):
    return hashlib.sha256(('42:'+salt+':'+value).encode()).hexdigest()


def select_runs(ids, metadata, count=256):
    """Train-only count/curvature quantiles; round-robin bins ensure coverage."""
    bounds=[np.quantile([metadata[s][key] for s in ids],[.25,.5,.75])
            for key in ('domino_count','mean_curvature')]
    bins=defaultdict(list)
    for s in sorted(ids,key=rank):
        b=tuple(int(np.searchsorted(edge,metadata[s][key],side='right'))
                for key,edge in zip(('domino_count','mean_curvature'),bounds))
        bins[b].append(s)
    selected=[]
    for depth in range(max(map(len,bins.values()))):
        for key in sorted(bins):
            if depth<len(bins[key]):selected.append(bins[key][depth])
            if len(selected)==count:return selected
    raise ValueError('Insufficient training trajectories')


def fit_motion_bins(rows):
    values=[r['motion_density'] for r in rows if r['split']=='train']
    if not values:raise ValueError('No training motion statistics')
    return np.quantile(values,[1/3,2/3]).tolist()


def motion_bin(value,bounds):
    return int(np.searchsorted(bounds,value,side='right'))


def reserve_unseen(old_reserve,seen,splits):
    reserved={s:sorted(set(v)-seen) for s,v in old_reserve.items()}
    if any(not v or not set(v)<=set(splits[s]) for s,v in reserved.items()):
        raise ValueError('Invalid final-test reserve')
    return reserved


def schedule(rows,steps,arm,seed=42):
    if arm not in ARMS:raise ValueError(arm)
    byrun=defaultdict(list)
    for i,row in enumerate(rows):
        if row['split']!='train':raise ValueError('Training schedule cannot contain held-out data')
        byrun[row['scene_id']].append(i)
    scenes=sorted(byrun);order_rng=np.random.default_rng(seed);window_rng=np.random.default_rng(seed+1)
    result=[]
    for _ in range((steps*2+len(scenes)-1)//len(scenes)):
        for sid in order_rng.permutation(scenes):
            choices=byrun[sid]
            if arm=='STRATIFIED':
                bins=sorted({rows[i]['motion_bin'] for i in choices})
                weights=np.array([(.15,.35,.50)[b] for b in bins]);weights/=weights.sum()
                chosen=int(window_rng.choice(bins,p=weights))
                choices=[i for i in choices if rows[i]['motion_bin']==chosen]
            result.append(int(window_rng.choice(choices)))
    return result[:steps*2]


def prepare(cfg,out):
    source=Path(cfg['source']);data=Path(cfg['data']);data.mkdir(parents=True,exist_ok=False)
    splits={s:(source/'splits/count'/f'{s}.txt').read_text().split()
            for s in ('train','val','id_test','ood_test')}
    if sum(map(len,splits.values()))!=len(set(sum(splits.values(),[]))):raise ValueError('Native split overlap')
    metadata={r['run_id']:r for r in records(source/'metadata/run_feature.jsonl')}
    train=select_runs(splits['train'],metadata)
    # All project-local Stage1 val/test exposures plus subsequent Dominoes pilot/diagnostic rows.
    prior_rows=sum([records(Path(p)) for p in cfg['exclusion_manifests']],[])
    seen={r.get('run_id',r.get('scene_id')) for r in prior_rows}
    candidates=sorted(set(splits['val'])-seen,key=lambda x:rank(x,'fresh_val'))
    if len(candidates)<48:raise ValueError('Need 48 unused native-validation runs')
    chosen=dict(train=train,val=candidates[:32],dev=candidates[32:48])
    old_reserve=read(cfg['paper_reserve'])
    # The legacy paper_test inventory includes runs later consumed as dev.
    # Preserve its file, and exclude those known exposures from the new blind reserve.
    reserved=reserve_unseen(old_reserve,seen,splits)
    if any(set(chosen[s])&set(v) for s in chosen for v in reserved.values()):raise ValueError('Final-test leakage')
    write(data/'heldout_test_runs.json',reserved)
    wanted=set(sum(chosen.values(),[]));edges=defaultdict(list)
    for r in records(source/'transitions/count/transitions.jsonl'):
        if r['run_id'] in wanted:edges[r['run_id']].append(r)
    mc=read(cfg['mask']);write(data/'motion_mask_v1.json',mc)

    def build(item):
        split,sid=item;chain=sorted(edges[sid],key=lambda r:r['step'])
        native='train' if split=='train' else 'val'
        if len(chain)!=8 or {r['split'] for r in chain}!={native}:raise ValueError('Invalid native transition chain')
        if any(a['frame_to']!=b['frame_from'] for a,b in zip(chain,chain[1:])):raise ValueError('Disconnected frames')
        frames=[chain[0]['frame_from']]+[r['frame_to'] for r in chain]
        if frames!=list(range(0,121,15)) or not np.allclose([r['dt_seconds'] for r in chain],.5):
            raise ValueError('Unexpected frame/timestamp protocol')
        starts=range(5) if split=='train' else [int(rank(sid,'eval_window'),16)%5]
        local=[];hashes={};images={}
        used=set(f for s in starts for f in frames[s:s+5])
        for f in sorted(used):
            rgb=f'frames/dominoes/{sid}/{f:04d}.png';vq=f'vq_tokens/dominoes/{sid}/{f:04d}.pt'
            for relative in (rgb,vq):
                dest=data/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/relative,dest)
                digest=sha256(dest)
                if digest!=sha256(source/relative):raise ValueError('Staging hash mismatch')
                hashes[relative]=digest
            im=Image.open(data/rgb).convert('RGB')
            if im.size!=(512,512):raise ValueError('Wrong image dimensions')
            codes=torch.load(data/vq,map_location='cpu',weights_only=True).flatten()
            if codes.shape!=(1024,) or codes.min()<256000 or codes.max()>=264192:raise ValueError('Bad VQ cache')
            images[f]=im
        for start in starts:
            ff=frames[start:start+5];rgb=[f'frames/dominoes/{sid}/{f:04d}.png' for f in ff]
            vq=[f'vq_tokens/dominoes/{sid}/{f:04d}.pt' for f in ff]
            densities=[motion_mask(images[ff[2]],images[f],mc)[1]['density'] for f in ff[3:]]
            local.append(dict(scene_id=sid,sample_id=f'{sid}_start{start}',split=split,original_split=native,
                frames=ff,timestamps=[f/30 for f in ff],history_rgb=rgb[:3],target_rgb=rgb[3:],
                history_vq=vq[:3],target_vq=vq[3:],motion_density=float(np.mean(densities)),
                history_motion_density=motion_mask(images[ff[0]],images[ff[2]],mc)[1]['density'],
                future_motion_density=motion_mask(images[ff[3]],images[ff[4]],mc)[1]['density'],
                metadata=metadata[sid]))
        return local,hashes

    rows=[];hashes={};items=[(s,sid) for s in chosen for sid in chosen[s]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(rr,hh) in enumerate(pool.map(build,items)):
            rows.extend(rr);hashes.update(hh)
            if (i+1)%16==0:event(out,'staging',completed_runs=i+1,total_runs=len(items))
    bounds=fit_motion_bins(rows)
    for r in rows:r['motion_bin']=motion_bin(r['motion_density'],bounds)
    (data/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write(data/'file_hashes.json',hashes)
    write(data/'data_audit.json',dict(scenes={k:len(v) for k,v in chosen.items()},scene_ids=chosen,
        windows=dict(Counter(r['split'] for r in rows)),motion_bin_edges=bounds,
        motion_bin_policy='training-window terciles only; RGB-change proxies, not physical state labels',
        split_policy='native train preserved; new val/dev from unused native val; native ID/OOD tests unopened',
        known_exposure_runs=sorted(seen),manifest_sha256=sha256(data/'manifest.jsonl'),
        reserve_exposures_removed={s:len(set(v)&seen) for s,v in old_reserve.items()},
        files_sha256=sha256(data/'file_hashes.json'),original_source=str(source),frame_stride=15,
        timestamps_seconds=True,raw_physics_used=False,action_input_used=False,final_test_evaluated=False))
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(cfg['base']);checks=[]
    for split in chosen:
        ds=DominoSequence(data,split,tokenizer)
        for i in range(len(ds)):
            sample=ds[i]
            if len(sample['input_ids'])>6144 or (sample['labels']!=-100).sum()!=2048:raise ValueError('Causal label/truncation failure')
            if not (sample['labels'][:sample['prompt_length']]==-100).all():raise ValueError('History label leakage')
            if any(int(sample['input_ids'][p])!=tokenizer.encode('<boi>',add_special_tokens=False)[0]
                   for p in sample['boi_positions']):raise ValueError('Target BOI misalignment')
            checks.append(len(sample['input_ids']))
    train_rows=[r for r in rows if r['split']=='train'];scene_orders=[]
    for arm in ARMS:
        order=schedule(train_rows,cfg['steps'],arm)
        scene_orders.append([train_rows[i]['scene_id'] for i in order])
        write(data/f'{arm}_schedule.json',order)
        write(data/f'{arm}_sampling_audit.json',dict(exposures=len(order),
            per_scene=dict(Counter(train_rows[i]['scene_id'] for i in order)),
            per_motion_bin=dict(Counter(str(train_rows[i]['motion_bin']) for i in order)),
            mean_motion_density=float(np.mean([train_rows[i]['motion_density'] for i in order])),
            distinct_windows=len(set(order)),schedule_sha256=sha256(data/f'{arm}_schedule.json')))
    if scene_orders[0]!=scene_orders[1]:raise ValueError('Scene exposure pairing failure')
    write(data/'preflight.json',dict(passed=True,checked_windows=len(checks),checked_files=len(hashes),
        min_length=min(checks),max_length=max(checks),cuda_vq_check='required in each GPU worker'))
    # Input manifest remains a separate immutable artifact after CPU preparation.
    write(out/'RESULT.json',dict(completed=True,data=str(data),manifest_sha256=sha256(data/'manifest.jsonl')))


def run_arm(cfg,out,arm):
    from transformers import AutoTokenizer,set_seed
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from domino_action_free.train import limit_gpu_memory
    data=Path(cfg['data']);tok=AutoTokenizer.from_pretrained(cfg['base'])
    train,val,dev=[DominoSequence(data,s,tok) for s in ('train','val','dev')]
    audit=read(data/'data_audit.json')
    if sha256(data/'manifest.jsonl')!=audit['manifest_sha256']:raise ValueError('Manifest mutated')
    order=read(data/f'{arm}_schedule.json')
    if order!=schedule(train.rows,cfg['steps'],arm):raise ValueError('Schedule changed')
    limit_gpu_memory();write(out/'vq_check.json',dict(passed=True,samples=verify_vq(train,cfg['vae'],count=1)))
    model=load_model(cfg,cfg['b1'],trainable=True)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):raise ValueError('Unexpected trainable parameter')
    write(out/'initialization.json',dict(adapter_hash=tensor_hash(get_peft_model_state_dict(model)),
        manifest_hash=audit['manifest_sha256'],optimizer_reset=True))
    initial=validation(model,None,val,0.);write(out/'initial_validation.json',initial)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=.01)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    set_seed(cfg['seed']);best=float('inf');selected=None;start=time.monotonic()
    for step in range(1,cfg['steps']+1):
        model.train();opt.zero_grad(set_to_none=True);losses=[]
        for j in range(2):
            sample=train[order[2*(step-1)+j]]
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=forward(model,None,sample,0.)
            if not torch.isfinite(loss):raise ValueError('Nonfinite CE')
            (loss/2).backward();losses.append(float(loss.detach()))
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm) or norm<=0:raise ValueError('Invalid gradient')
        opt.step()
        row=dict(step=step,global_ce=float(np.mean(losses)),learning_rate=cfg['learning_rate'],
            grad_norm=float(norm),peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
            target_tokens=step*4096,elapsed_seconds=time.monotonic()-start)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        event(out,'training',arm=arm,**row)
        if step in cfg['checkpoints']:
            ckpt=save(model,None,opt,out,step,cfg);metrics=validation(model,None,val,0.)
            write(ckpt/'validation.json',metrics)
            if metrics['global_ce']<best:
                best=metrics['global_ce'];selected=ckpt
                write(out/'selected_checkpoint.json',dict(path=str(ckpt),step=step,value=best,criterion='minimum fixed validation global CE'))
    set_peft_model_state_dict(model,load_file(str(selected/'adapter_model.safetensors')))
    actual=validation(model,None,val,0.)
    if abs(actual['global_ce']-best)>1e-5:raise ValueError('Checkpoint reload mismatch')
    write(out/'reload_check.json',dict(passed=True,saved_ce=best,reloaded_ce=actual['global_ce']))
    del opt;gc.collect();torch.cuda.empty_cache()
    event(out,'dev_generation',arm=arm,checkpoint=str(selected))
    passed=evaluate(model,None,dev,cfg,out/'dev');token_audit(dev,out/'dev')
    write(out/'RESULT.json',dict(completed=True,checkpoint=str(selected),collapse_screen_passed=passed))


def reference(cfg,out):
    from transformers import AutoTokenizer
    ds=DominoSequence(cfg['data'],'dev',AutoTokenizer.from_pretrained(cfg['base']))
    model=load_model(cfg,cfg['reference_checkpoint'])
    passed=evaluate(model,None,ds,cfg,out/'dev');token_audit(ds,out/'dev')
    write(out/'RESULT.json',dict(completed=True,checkpoint=cfg['reference_checkpoint'],collapse_screen_passed=passed))


def codec_reference(cfg,out):
    rows=[r for r in records(Path(cfg['data'])/'manifest.jsonl') if r['split']=='dev']
    codec(cfg|dict(val_rows=rows,train_rows=[]),out)


def collect(root):
    cfg=read(root/'config.json');data=Path(cfg['data'])
    names=('REFERENCE',)+ARMS
    available={name:records(root/name/'dev/metrics.jsonl') for name in names if (root/name/'RESULT.json').exists()}
    result=dict(complete=len(available)==3 and (root/'codec/RESULT.json').exists(),
        scope='One seed; 16 development scenes from native validation; final test untouched. Historical reference has different training budget.')
    lines=['# Dominoes 256 轨迹重构实验','',result['scope'],'']
    if (data/'data_audit.json').exists():
        result['data']=read(data/'data_audit.json')
        result['sampling']={name:read(data/f'{name}_sampling_audit.json') for name in ARMS if (data/f'{name}_sampling_audit.json').exists()}
    if available:
        scenes={name:aggregate(rows) for name,rows in available.items()}
        first=next(iter(available));scenes['RAW_COPY']=aggregate(available[first],copy=True)
        if (root/'codec/RESULT.json').exists():
            source=records(root/'codec/metrics.jsonl')
            for label,key in [('VQ_COPY','vq_copy'),('GT_VQ_RECONSTRUCTION','gt_reconstruction')]:
                scenes[label]=aggregate([r[key]|dict(scene_id=r['scene_id'],native_split='val') for r in source])
        def mean(group):
            return {k:float(np.mean([r[k] for r in group.values() if r.get(k) is not None]))
                    if any(r.get(k) is not None for r in group.values()) else None for k in KEYS}
        result['means']={name:mean(ss) for name,ss in scenes.items()}
        lines+=['| 方法 | Global LPIPS ↓ | Motion LPIPS ↓ | Background LPIPS ↓ |','|---|---:|---:|---:|']
        for name,m in result['means'].items():
            fmt=lambda v:'NA' if v is None else f'{v:.5f}'
            lines.append('| '+name+' | '+' | '.join(fmt(m[k]) for k in ('global_lpips','motion_lpips','background_lpips'))+' |')
        if result['complete']:
            init=[read(root/name/'initialization.json') for name in ARMS]
            if init[0]!=init[1]:raise ValueError('Paired initialization mismatch')
            expected={r['scene_id'] for r in records(data/'manifest.jsonl') if r['split']=='dev'}
            for name,rr in available.items():
                if len(rr)!=32 or {(r['scene_id'],r['horizon']) for r in rr}!={(s,h) for s in expected for h in (1,2)}:
                    raise ValueError('Incomplete paired dev outputs')
            result['paired_bootstrap']={name:{k:paired(scenes[name],scenes['STRATIFIED'],k) for k in KEYS}
                for name in ('UNIFORM','REFERENCE','RAW_COPY','VQ_COPY')}
            for pp in result['paired_bootstrap'].values():
                for v in pp.values():v['unit']='scene; two horizons averaged; 2000 paired bootstrap resamples'
            result['token_audits']={name:read(root/name/'dev/token_audit.json') for name in names}
            strata={r['scene_id']:r['motion_bin'] for r in records(data/'manifest.jsonl') if r['split']=='dev'}
            result['motion_strata']={name:{str(b):dict(n=sum(strata[s]==b for s in ss),
                metrics=mean({s:r for s,r in ss.items() if strata[s]==b})) for b in range(3)} for name,ss in scenes.items()}
            delta=result['paired_bootstrap']['UNIFORM']['motion_lpips'];lines+=['',f'分层减均匀采样 motion LPIPS：{delta}',
                '', '运动分层只用训练集阈值。自然开发分布的全部窗口均保留，空 motion mask 不记作零误差。',
                '比较历史 REFERENCE 不能把差异全部归因于采样；UNIFORM/STRATIFIED 才是同数据同预算配对。']
            ci=delta['ci95'];result['decision']='MOTION_GAIN_REQUIRES_VISUAL_REVIEW' if ci and ci[1]<0 else 'NO_CLEAR_MOTION_GAIN'
            order=sorted(expected,key=lambda s:(scenes['STRATIFIED'][s]['motion_lpips'] or 0)-(scenes['UNIFORM'][s]['motion_lpips'] or 0))
            selected=list(dict.fromkeys(order[:3]+order[-3:]));parts=['<!doctype html><meta charset="utf-8"><style>img{width:220px}body{font-family:sans-serif}</style><h1>分层减均匀采样：最好/最差案例</h1>']
            for sid in selected:
                parts.append('<h2>'+html.escape(sid)+'</h2><table><tr><th>GT</th><th>REFERENCE</th><th>UNIFORM</th><th>STRATIFIED</th></tr>')
                for h in (1,2):
                    rr={name:next(r for r in available[name] if r['scene_id']==sid and r['horizon']==h) for name in names}
                    paths=[rr['REFERENCE']['target_path']]+[rr[name]['prediction_path'] for name in names]
                    parts.append('<tr>'+''.join('<td><img src="data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()+'"></td>' for p in paths)+'</tr>')
                parts.append('</table>')
            (root/'comparison.html').write_text(''.join(parts))
    write(root/'RESULTS.json',result);(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (root/'NEXT_STEPS.md').write_text('# 结束后安排\n\n1. 检查 RUN_STATUS.json、REPORT.md、RESULTS.json 和 comparison.html。\n'
        '2. 先看相同数据预算下 STRATIFIED-UNIFORM 的 scene 配对 CI、背景质量和 token 复制率；再审查各运动强度与时间窗口。\n'
        '3. 若训练覆盖扩大但仍复制，使用已保存结果定位窗口/优化问题；不自动改时间协议或方法接入。\n'
        '4. 有可靠 baseline 后再单独改方法。保留原测试集，不自动开启 GRPO 或参数搜索。\n')
    return result


def worker(root,stage):
    root=Path(root);cfg=read(root/'config.json');out=root/stage;torch.set_num_threads(2 if stage in ('prepare','codec') else 4)
    try:
        for p,h in cfg['input_hashes'].items():
            if sha256(Path(p))!=h:raise ValueError('Changed frozen input '+p)
        event(out,'starting',status='running')
        if stage=='prepare':prepare(cfg,out)
        elif stage=='codec':codec_reference(cfg,out)
        elif stage=='REFERENCE':reference(cfg,out)
        else:run_arm(cfg,out,stage)
        event(out,'finished',status='completed')
    except BaseException as e:
        event(out,'failed',status='failed',error=repr(e));traceback.print_exc();raise


def controller(root):
    root=Path(root);status=read(root/'RUN_STATUS.json');status.update(status='running',controller_pid=os.getpid(),controller_session=os.getsid(0))
    write(root/'RUN_STATUS.json',status)
    def start(stage):
        env=os.environ.copy();gpu=None;resource=None
        if stage not in ('prepare','codec'):
            choice=select_gpu(snapshot())
            if choice is None:
                status['jobs'][stage]=dict(status='resource_unavailable',at=now());write(root/'RUN_STATUS.json',status);return None
            gpu,resource=choice;env.update(CUDA_VISIBLE_DEVICES=resource['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000')
        else:env['CUDA_VISIBLE_DEVICES']=''
        dest=root/stage;dest.mkdir()
        command=[sys.executable,'-m','domino_pilot.rebuild','--root',str(root),'--worker',stage]
        with (dest/'run.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status['jobs'][stage]=dict(status='running',pid=child.pid,session=child.pid,gpu=gpu,resource=resource,
            started=now(),log=str(dest/'run.log'),output=str(dest),config=str(root/'config.json'))
        write(root/'RUN_STATUS.json',status);return child
    def finish(stage,child):
        code=child.wait();dest=root/stage
        ok=code==0 and (dest/'RESULT.json').exists() and read(dest/'RESULT.json')['completed']
        status['jobs'][stage].update(status='completed' if ok else 'failed',exit_code=code,finished=now())
        write(root/'RUN_STATUS.json',status);collect(root);return ok
    try:
        if not finish('prepare',start('prepare')):
            status.update(status='failed',blocked_stage='prepare',finished=now());write(root/'RUN_STATUS.json',status);return
        cpu=start('codec')
        # Finite sequence, recheck resources once per new GPU job; no polling.
        good=True
        for stage in (*ARMS,'REFERENCE'):
            child=start(stage)
            if child is None:
                status.update(status='resource_unavailable',blocked_stage=stage);good=False;break
            if not finish(stage,child):
                status.update(status='failed',blocked_stage=stage);good=False;break
        codec_ok=finish('codec',cpu)
        if not codec_ok:status.update(status='failed',blocked_stage='codec')
        if good and codec_ok:status['status']='completed'
        status.update(finished=now(),report=str(root/'REPORT.md'));write(root/'RUN_STATUS.json',status)
    except BaseException as e:
        status.update(status='controller_failed',error=repr(e),finished=now());write(root/'RUN_STATUS.json',status);traceback.print_exc();raise


def launch(root):
    repo=Path.cwd().resolve();root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False)
    prior=repo/'outputs/domino_gated_pilot/20260920T024717Z';old=repo/'outputs/domino_action_free_stage1/data'
    cfg=read(prior/'configs/B-SEQ.json')
    cfg.update(source=str((repo/'PhysicalAI-datasets').resolve()),data=str(root/'data'),steps=1024,checkpoints=[256,512,1024],
        seed=42,learning_rate=1e-5,gradient_accumulation=2,training_scenes=256,val_scenes=32,dev_scenes=16,
        reference_checkpoint=read(prior/'B-SEQ/selected_checkpoint.json')['path'],
        mask=str(repo/'configs/domino_action_free/motion_mask_v1.json'),paper_reserve=str(old/'paper_test_runs.json'),
        exclusion_manifests=[str(old/'val_fixed.jsonl'),str(old/'dev_eval.jsonl'),str(repo/'data/domino_gated_pilot/v1/manifest.jsonl')],
        arms=list(ARMS),sampling_weights=[.15,.35,.50],
        purpose='Data coverage and temporal-window sampling attribution; same B1 init, same scene order/exposures, Global CE and decode',
        checkpoint_selection='minimum fixed val Global CE among steps 256/512/1024',
        scientific_claim='RGB future prediction baseline; no physical-law claim; no test evaluation')
    # Remove stale small-pilot annotations rather than misreporting them as current pairing.
    for key in ('manifest_sha256','code_sha256','primary','group','aux_weight','checkpoint_every','val_rows','train_rows'):
        cfg.pop(key,None)
    paths=[Path(cfg['b1'])/'adapter_model.safetensors',Path(cfg['reference_checkpoint'])/'adapter_model.safetensors',
        Path(cfg['mask']),Path(cfg['paper_reserve'])]+[Path(p) for p in cfg['exclusion_manifests']]
    paths += [Path(cfg['source'])/'splits/count'/f'{s}.txt' for s in ('train','val','id_test','ood_test')]
    paths += [Path(cfg['source'])/'metadata/run_feature.jsonl',Path(cfg['source'])/'transitions/count/transitions.jsonl']
    cfg['input_hashes']={str(p):sha256(p) for p in paths};write(root/'config.json',cfg)
    (root/'code').mkdir()
    for package in ('domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(repo/'src'/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(repo/'src/image_tokenizer.py',root/'code/image_tokenizer.py')
    write(root/'code_hashes.json',{str(p.relative_to(root/'code')):sha256(p) for p in (root/'code').rglob('*.py')})
    write(root/'RUN_STATUS.json',dict(status='launching',created=now(),config=str(root/'config.json'),data=str(root/'data'),
        code_snapshot=str(root/'code'),jobs={s:dict(status='queued') for s in ('prepare','codec',*ARMS,'REFERENCE')},
        no_other_processes_stopped=True,grpo_started=False,final_test_evaluated=False))
    collect(root)
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',PYTHONUNBUFFERED='1')
    with (root/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','domino_pilot.rebuild','--root',str(root),'--controller'],
            cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(root=str(root),controller_pid=child.pid,session=child.pid)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--controller',action='store_true')
    p.add_argument('--worker',choices=['prepare','codec','REFERENCE',*ARMS]);a=p.parse_args()
    if a.controller:controller(a.root)
    elif a.worker:worker(a.root,a.worker)
    else:launch(a.root)


if __name__=='__main__':main()
