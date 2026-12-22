"""Dense-history ablation with fixed anchors/targets and immutable sparse reuse."""
import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import html
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback

import numpy as np
from PIL import Image
import torch

from domino.compat import load_vae
from domino.data import sha256
from domino_action_free.data import motion_mask
from domino_action_free.train import limit_gpu_memory
from future_frame.data import make_sequence
from future_frame.train import now
from .data import DominoSequence
from .diagnose import read,records,write,event,View,load_model,teacher_metrics,token_audit,compare_tokens,select_gpu
from .evaluate import evaluate
from .collect import aggregate,paired,KEYS
from .rebuild import run_arm,schedule
from .launch import snapshot

STAGES=('extract','encode','DENSE','interventions')
PROTECTED=('domino_pilot/rebuild.py','domino_pilot/train.py','domino_pilot/data.py',
           'domino_pilot/evaluate.py','domino_pilot/diagnose.py','future_frame/data.py','future_frame/model.py',
           'domino_action_free/train.py','domino_action_free/evaluate.py','image_tokenizer.py')


def dense_row(row):
    r=copy.deepcopy(row);anchor=row['frames'][2]
    if row['frames']!=[anchor-30,anchor-15,anchor,anchor+15,anchor+30]:
        raise ValueError('Unexpected sparse temporal protocol')
    r['frames']=[anchor-10,anchor-5,anchor,anchor+15,anchor+30]
    r['timestamps']=[f/30 for f in r['frames']]
    sid=r['scene_id'];r['history_rgb']=[f'frames/dominoes/{sid}/{f:04d}.png' for f in r['frames'][:3]]
    r['history_vq']=[f'vq_tokens/dominoes/{sid}/{f:04d}.pt' for f in r['frames'][:3]]
    r['history_protocol']='dense_5_frame_stride'
    return r


def verify_pair(sparse,dense):
    if len(sparse)!=len(dense):raise ValueError('Window count changed')
    for a,b in zip(sparse,dense):
        for key in ('sample_id','scene_id','split','original_split','target_rgb','target_vq','motion_bin','motion_density'):
            if a[key]!=b[key]:raise ValueError('Changed paired field: '+key)
        if a['frames'][2:]!=b['frames'][2:] or a['timestamps'][2:]!=b['timestamps'][2:]:
            raise ValueError('Anchor or target time changed')
        if a['history_rgb'][-1]!=b['history_rgb'][-1] or a['history_vq'][-1]!=b['history_vq'][-1]:
            raise ValueError('Current image changed')


def prepare_image(image):
    image=image.convert('RGB');w,h=image.size;side=max(w,h)
    padded=Image.new('RGB',(side,side),(122,116,104));padded.paste(image,((side-w)//2,(side-h)//2))
    return padded.resize((512,512),Image.Resampling.LANCZOS)


def decode_frames(video,indices):
    indices=sorted(set(indices))
    if not indices or min(indices)<0:raise ValueError('Invalid frame indices')
    info=__import__('json').loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(video)],text=True))['streams'][0]
    if (info['width'],info['height'],info['r_frame_rate'])!=(1920,1080,'30/1'):
        raise ValueError('Unexpected original RGB video format')
    selection='+'.join(rf'eq(n\,{n})' for n in indices)
    proc=subprocess.run(['ffmpeg','-v','error','-threads','1','-filter_threads','1','-i',str(video),
        '-vf','select='+selection,'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True)
    size=1920*1080*3
    if len(proc.stdout)!=size*len(indices):raise ValueError('Missing decoded frames')
    return {f:prepare_image(Image.frombytes('RGB',(1920,1080),proc.stdout[i*size:(i+1)*size]))
            for i,f in enumerate(indices)}


def extract(cfg,out):
    old=Path(cfg['sparse_data']);data=Path(cfg['data']);data.mkdir(exist_ok=False)
    sparse=records(old/'manifest.jsonl');dense=[dense_row(r) for r in sparse];verify_pair(sparse,dense)
    hashes=read(old/'file_hashes.json')
    # Only existing files are symlinked; workers never write through these links.
    for relative,digest in hashes.items():
        if sha256(old/relative)!=digest:raise ValueError('Sparse input changed: '+relative)
        target=data/relative;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(old/relative)
    for name in ('motion_mask_v1.json','heldout_test_runs.json','UNIFORM_schedule.json','UNIFORM_sampling_audit.json'):
        shutil.copyfile(old/name,data/name)
    index={r['run_id']:r for r in records(Path(cfg['source'])/'frames/frames_index.jsonl')}
    byrun=defaultdict(list)
    for r in dense:byrun[r['scene_id']].append(r)
    groups=defaultdict(list)
    for sid in byrun:groups[index[sid]['source_tar']].append(sid)
    audits=[];new_files=[]
    def one_archive(item):
        relative,sids=item;done=[];files=[]
        with tarfile.open(Path(cfg['source'])/relative,'r:') as archive, tempfile.TemporaryDirectory(dir=out) as scratch:
            for sid in sids:
                member=index[sid]['source_video']
                if member!=sid+'/ThreeQuarter.mp4':raise ValueError('Not ordinary RGB video')
                video=Path(scratch)/'source.mp4'
                with archive.extractfile(member) as src,video.open('wb') as dst:shutil.copyfileobj(src,dst)
                frames=sorted({f for r in byrun[sid] for f in r['frames'][:2]})
                anchor=byrun[sid][0]['frames'][2]
                decoded=decode_frames(video,frames+[anchor])
                existing=Image.open(old/byrun[sid][0]['history_rgb'][-1]).convert('RGB')
                if not np.array_equal(np.asarray(decoded[anchor]),np.asarray(existing)):
                    raise ValueError('Re-extracted shared anchor differs from original cache: '+sid)
                for f in frames:
                    rel=f'frames/dominoes/{sid}/{f:04d}.png'
                    if (data/rel).exists():raise ValueError('Unexpected dense/sparse file collision')
                    decoded[f].save(data/rel);files.append(rel)
                done.append(dict(scene_id=sid,source_tar=relative,member=member,video_sha256=sha256(video),
                    extracted_frames=frames,anchor_frame=anchor,anchor_rgb_exact=True))
        return done,files
    with ThreadPoolExecutor(max_workers=2) as pool:
        for aa,ff in pool.map(one_archive,sorted(groups.items())):
            audits.extend(aa);new_files.extend(ff)
            event(out,'extracting',completed_runs=len(audits),total_runs=len(byrun),new_frames=len(new_files))
    mc=read(data/'motion_mask_v1.json')
    for row in dense:
        row['history_motion_density']=motion_mask(Image.open(data/row['history_rgb'][0]).convert('RGB'),
            Image.open(data/row['history_rgb'][-1]).convert('RGB'),mc)[1]['density']
    for rel in new_files:hashes[rel]=sha256(data/rel)
    (data/'manifest.jsonl').write_text(''.join(__import__('json').dumps(r)+'\n' for r in dense))
    write(data/'file_hashes.json',hashes);write(data/'new_rgb.json',sorted(new_files));write(data/'extraction_audit.json',audits)
    audit=read(old/'data_audit.json');audit.update(manifest_sha256=sha256(data/'manifest.jsonl'),
        files_sha256=sha256(data/'file_hashes.json'),history_stride_frames=5,future_stride_frames=15,
        sparse_manifest_sha256=sha256(old/'manifest.jsonl'),pairing_verified=True,
        interpretation='Same anchors, targets, splits, scene/window order; only two earlier history frames and truthful timestamps differ.')
    write(data/'data_audit.json',audit)
    write(out/'RESULT.json',dict(completed=True,trajectories=len(byrun),new_frames=len(new_files),
        all_shared_anchors_rgb_exact=True,manifest_sha256=audit['manifest_sha256']))


def encode(cfg,out):
    from transformers import AutoTokenizer
    data=Path(cfg['data']);limit_gpu_memory();vae=load_vae(cfg['vae'],'cuda')
    hashes=read(data/'file_hashes.json');new=read(data/'new_rgb.json')
    # CUDA compatibility check against an old code, before encoding new observations.
    row=records(data/'manifest.jsonl')[0];im=Image.open(data/row['history_rgb'][-1]).convert('RGB')
    with torch.inference_mode():
        actual=vae.encode([im])[0].cpu().flatten()+256000
        cached=torch.load(data/row['history_vq'][-1],weights_only=True).flatten()
        if not torch.equal(actual,cached):raise ValueError('VQ model/cache mismatch')
        for i,rel in enumerate(new):
            if sha256(data/rel)!=hashes[rel]:raise ValueError('Extracted RGB mutated')
            image=Image.open(data/rel).convert('RGB');codes=vae.encode([image])[0].cpu().long().flatten()+256000
            if codes.shape!=(1024,) or codes.min()<256000 or codes.max()>=264192:raise ValueError('Invalid new VQ tokens')
            dest=Path(rel.replace('frames/','vq_tokens/',1)).with_suffix('.pt')
            (data/dest).parent.mkdir(parents=True,exist_ok=True)
            if (data/dest).exists():raise ValueError('Refusing VQ overwrite')
            torch.save(codes,data/dest);hashes[str(dest)]=sha256(data/dest)
            if (i+1)%32==0:event(out,'encoding',completed_frames=i+1,total_frames=len(new))
    del vae;gc.collect();torch.cuda.empty_cache()
    write(data/'file_hashes.json',hashes);audit=read(data/'data_audit.json');audit['files_sha256']=sha256(data/'file_hashes.json')
    write(data/'data_audit.json',audit)
    tok=AutoTokenizer.from_pretrained(cfg['base']);lengths=[];pair_checks=[]
    for split in ('train','val','dev'):
        dense=DominoSequence(data,split,tok);sparse=DominoSequence(cfg['sparse_data'],split,tok)
        verify_pair(sparse.rows,dense.rows)
        for i in range(len(dense)):
            a,b=sparse[i],dense[i]
            if not torch.equal(a['labels'][a['labels']!=-100],b['labels'][b['labels']!=-100]):raise ValueError('Target tokens changed')
            if (b['labels']!=-100).sum()!=2048 or len(b['input_ids'])>6144:raise ValueError('Supervision length failure')
            if not (b['labels'][:b['prompt_length']]==-100).all():raise ValueError('History supervision leakage')
            lengths.append(len(b['input_ids']))
        pair_checks.append(dict(split=split,windows=len(dense),target_tokens_exact=True))
        if split=='train' and schedule(dense.rows,cfg['steps'],'UNIFORM')!=read(data/'UNIFORM_schedule.json'):
            raise ValueError('Window exposure pairing failure')
    write(data/'preflight.json',dict(passed=True,cuda_cache_check=True,checks=pair_checks,
        min_length=min(lengths),max_length=max(lengths),timestamps='True 30fps frame timestamps; no fabricated sparse times'))
    write(out/'RESULT.json',dict(completed=True,encoded_frames=len(new),preflight_passed=True))


class AnchorView(View):
    def __init__(self,root,rows,tokenizer,variant):
        if variant not in ('normal','swap_older','repeat_last'):raise ValueError(variant)
        super().__init__(root,rows,tokenizer,'normal');self.variant=variant

    def inputs(self,index):
        sample=super().inputs(index);history=sample['history_codes']
        if self.variant=='swap_older':history=history[[1,0,2]]
        elif self.variant=='repeat_last':history=history[-1:].expand_as(history).clone()
        sample.update(make_sequence(self.tokenizer,history.tolist(),[],self.rows[index]['timestamps']))
        sample.update(history_codes=history,boi_positions=[sample['prompt_length']-1])
        return sample


def interventions(cfg,out):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cfg['base']);results={}
    for arm,data,checkpoint in [('SPARSE',cfg['sparse_data'],cfg['sparse_checkpoint']),
                                ('DENSE',cfg['data'],read(Path(cfg['run'])/'DENSE/selected_checkpoint.json')['path'])]:
        rows=[r for r in records(Path(data)/'manifest.jsonl') if r['sample_id'] in cfg['intervention_ids']]
        if len(rows)!=2 or any(r['split']!='val' for r in rows):raise ValueError('Intervention selection mismatch')
        model=load_model(cfg,checkpoint);results[arm]={}
        for variant in ('normal','swap_older','repeat_last'):
            ds=AnchorView(data,rows,tok,variant);event(out,'intervention',arm=arm,variant=variant)
            teacher=teacher_metrics(model,None,ds);dest=out/f'{arm}_{variant}'
            evaluate(model,None,ds,cfg,dest);tokens=token_audit(ds,dest)
            results[arm][variant]=dict(teacher=teacher,token_audit=tokens)
            if variant!='normal':results[arm][variant]['vs_normal']=compare_tokens(out/f'{arm}_normal',dest,rows)
        del model;gc.collect();torch.cuda.empty_cache()
    write(out/'RESULT.json',dict(completed=True,results=results,
        scope='Two fixed validation diagnostic scenes; current image and requested times/targets unchanged; interventions are not task scores.'))


def collect(root):
    cfg=read(root/'config.json');available={'SPARSE':records(Path(cfg['prior'])/'UNIFORM/dev/metrics.jsonl')}
    if (root/'DENSE/RESULT.json').exists():available['DENSE']=records(root/'DENSE/dev/metrics.jsonl')
    result=dict(complete='DENSE' in available and (root/'interventions/RESULT.json').exists(),
        scope='Single seed; reused development split; fixed anchors/targets; accurate timestamps; final ID/OOD test untouched.')
    scenes={name:aggregate(rr) for name,rr in available.items()}
    scenes['RAW_COPY']=aggregate(available['SPARSE'],copy=True)
    for label,key in [('VQ_COPY','vq_copy'),('GT_VQ_RECONSTRUCTION','gt_reconstruction')]:
        scenes[label]=aggregate([r[key]|dict(scene_id=r['scene_id'],native_split='val')
            for r in records(Path(cfg['prior'])/'codec/metrics.jsonl')])
    def mean(ss):
        return {k:float(np.mean([r[k] for r in ss.values() if r.get(k) is not None]))
            if any(r.get(k) is not None for r in ss.values()) else None for k in KEYS}
    result['means']={name:mean(ss) for name,ss in scenes.items()}
    lines=['# Dominoes 稀疏 / 密集历史配对','',result['scope'],'',
        '| 组 | Global LPIPS ↓ | Motion LPIPS ↓ | Background LPIPS ↓ |','|---|---:|---:|---:|']
    fmt=lambda v:'NA' if v is None else f'{v:.5f}'
    for name,mm in result['means'].items():lines.append('| '+name+' | '+' | '.join(fmt(mm[k]) for k in ('global_lpips','motion_lpips','background_lpips'))+' |')
    if 'DENSE' in available:
        initial=read(root/'DENSE/initialization.json');original=read(Path(cfg['prior'])/'UNIFORM/initialization.json')
        if initial['adapter_hash']!=original['adapter_hash']:raise ValueError('Different initial B1 adapter')
        for arm,rr in available.items():
            if len(rr)!=32 or len({(r['sample_id'],r['horizon']) for r in rr})!=32:raise ValueError('Incomplete development generation')
        result['paired_bootstrap']={name:{k:paired(scenes[name],scenes['DENSE'],k) for k in KEYS}
            for name in ('SPARSE','RAW_COPY','VQ_COPY')}
        for pp in result['paired_bootstrap'].values():
            for v in pp.values():v['unit']='scene; horizons averaged; paired bootstrap 2000; native validation development subset'
        result['token_audits']={name:read((root/'DENSE' if name=='DENSE' else Path(cfg['prior'])/'UNIFORM')/'dev/token_audit.json') for name in available}
        result['token_means']={name:{key:float(np.mean([r[key] for r in rr]))
            for key in ('source_agreement','target_agreement','predicted_horizon_changed_tokens','target_horizon_changed_tokens')}
            for name,rr in result['token_audits'].items()}
        strata={r['scene_id']:r['motion_bin'] for r in records(Path(cfg['data'])/'manifest.jsonl') if r['split']=='dev'}
        result['motion_strata']={name:{str(b):dict(n=sum(strata[s]==b for s in ss),
            metrics=mean({s:r for s,r in ss.items() if strata[s]==b})) for b in range(3)} for name,ss in scenes.items()}
        delta=result['paired_bootstrap']['SPARSE']['motion_lpips'];lines+=['',f'DENSE-SPARSE motion LPIPS：{delta}',
            '',f"Token 复制与预测时刻变化：{result['token_means']}"]
        ci=delta['ci95'];result['decision']='MOTION_GAIN_REQUIRES_VISUAL_REVIEW' if ci and ci[1]<0 else 'NO_CLEAR_MOTION_GAIN'
        ranking=sorted(scenes['SPARSE'],key=lambda s:(scenes['DENSE'][s]['motion_lpips'] or 0)-(scenes['SPARSE'][s]['motion_lpips'] or 0))
        parts=['<!doctype html><meta charset="utf-8"><style>img{width:220px}body{font-family:sans-serif}</style><h1>Dense minus sparse: best/worst development examples</h1>']
        for sid in dict.fromkeys(ranking[:3]+ranking[-3:]):
            parts.append('<h2>'+html.escape(sid)+'</h2><table><tr><th>Last input</th><th>GT</th><th>Sparse</th><th>Dense</th></tr>')
            for h in (1,2):
                a,b=[next(r for r in available[n] if r['scene_id']==sid and r['horizon']==h) for n in ('SPARSE','DENSE')]
                paths=[a['source_path'],a['target_path'],a['prediction_path'],b['prediction_path']]
                parts.append('<tr>'+''.join('<td><img src="data:image/png;base64,'+base64.b64encode(Path(p).read_bytes()).decode()+'"></td>' for p in paths)+'</tr>')
            parts.append('</table>')
        (root/'comparison.html').write_text(''.join(parts))
    if (root/'interventions/RESULT.json').exists():
        result['interventions']=read(root/'interventions/RESULT.json')
        review=['<!doctype html><meta charset="utf-8"><style>img{width:230px}body{font-family:sans-serif}</style><h1>保持当前图像不变的历史干预（固定验证样本）</h1>']
        lines+=['','## 保持最后历史帧的干预','','| 组 | 干预 | 改变 token / 4096 |','|---|---|---:|']
        for arm,rr in result['interventions']['results'].items():
            for variant in ('swap_older','repeat_last'):
                lines.append(f"| {arm} | {variant} | {sum(x['changed_tokens'] for x in rr[variant]['vs_normal'])} |")
            data=Path(cfg['sparse_data'] if arm=='SPARSE' else cfg['data'])
            for row in records(data/'manifest.jsonl'):
                if row['sample_id'] not in cfg['intervention_ids']:continue
                review.append('<h2>'+html.escape(arm+' / '+row['sample_id'])+'</h2><table><tr><th>Last input</th><th>GT</th><th>Normal</th><th>Swap older</th><th>Repeat last</th></tr>')
                for h in (1,2):
                    paths=[data/row['history_rgb'][-1],data/row['target_rgb'][h-1]]+[root/'interventions'/f'{arm}_{v}'/row['sample_id']/f'future_{h}.png' for v in ('normal','swap_older','repeat_last')]
                    review.append('<tr>'+''.join('<td><img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"></td>' for p in paths)+'</tr>')
                review.append('</table>')
        (root/'intervention_comparison.html').write_text(''.join(review))
        lines+=['','条件影响输出不等于正确运动预测。两条 val 干预不能解释为正式开发集成绩。']
    write(root/'RESULTS.json',result);(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (root/'NEXT_STEPS.md').write_text('# 完成后\n\n1. 读取 REPORT.md、RESULTS.json、comparison.html，检查配对 CI、运动分层和源 token 复制。\n'
        '2. 结合两组保持最后帧的历史干预，判断较密历史是否改善运动信息利用。\n'
        '3. 若无明确改善，先区分优化不足与历史条件使用；再选择一个单因素修正，不自动换数据划分或增大模型。\n'
        '4. 本轮不扩充更早的预测起点、不改 padding loss、不加新方法支路、不启动 GRPO。\n')
    return result


def worker(root,stage):
    root=Path(root);cfg=read(root/'config.json');out=root/stage;torch.set_num_threads(2 if stage=='extract' else 4)
    try:
        for path,digest in cfg['input_hashes'].items():
            if sha256(Path(path))!=digest:raise ValueError('Frozen input changed: '+path)
        event(out,'starting',status='running')
        if stage=='extract':extract(cfg,out)
        elif stage=='encode':encode(cfg,out)
        elif stage=='DENSE':run_arm(cfg,out,'UNIFORM')
        else:interventions(cfg,out)
        event(out,'finished',status='completed')
    except BaseException as e:
        event(out,'failed',status='failed',error=repr(e));traceback.print_exc();raise


def controller(root):
    import fcntl
    root=Path(root);lock=(root/'controller.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=read(root/'RUN_STATUS.json')
    status.update(status='running',controller_pid=os.getpid(),controller_session=os.getsid(0));status.pop('finished',None);status.pop('blocked_stage',None)
    write(root/'RUN_STATUS.json',status)
    try:
        for stage in STAGES:
            if status['jobs'][stage]['status']=='completed':
                if not read(root/stage/'RESULT.json')['completed']:raise ValueError('Invalid reusable stage')
                continue
            dest=root/stage
            if dest.exists():raise ValueError('Partial stage exists; refusing overwrite: '+stage)
            gpu=None;resource=None;env=os.environ.copy()
            if stage!='extract':
                choice=select_gpu(snapshot())
                if choice is None:
                    status['jobs'][stage]=dict(status='resource_unavailable',at=now())
                    status.update(status='resource_unavailable',blocked_stage=stage,finished=now());write(root/'RUN_STATUS.json',status);return
                gpu,resource=choice;env.update(CUDA_VISIBLE_DEVICES=resource['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000')
            else:env['CUDA_VISIBLE_DEVICES']=''
            dest.mkdir()
            with (dest/'run.log').open('ab',buffering=0) as log:
                child=subprocess.Popen([sys.executable,'-m','domino_pilot.temporal','--root',str(root),'--worker',stage],
                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            status['jobs'][stage]=dict(status='running',pid=child.pid,session=child.pid,gpu=gpu,resource=resource,
                started=now(),log=str(dest/'run.log'),output=str(dest),config=str(root/'config.json'))
            write(root/'RUN_STATUS.json',status)
            code=child.wait();ok=code==0 and (dest/'RESULT.json').exists() and read(dest/'RESULT.json')['completed']
            status['jobs'][stage].update(status='completed' if ok else 'failed',exit_code=code,finished=now())
            write(root/'RUN_STATUS.json',status);collect(root)
            if not ok:
                status.update(status='failed',blocked_stage=stage,finished=now());write(root/'RUN_STATUS.json',status);return
        result=collect(root);status.update(status='completed' if result['complete'] else 'incomplete',finished=now(),report=str(root/'REPORT.md'))
        write(root/'RUN_STATUS.json',status)
    except BaseException as e:
        status.update(status='controller_failed',error=repr(e),finished=now());write(root/'RUN_STATUS.json',status);traceback.print_exc();raise
    finally:
        lock.close()


def detach(root):
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',PYTHONUNBUFFERED='1')
    with (root/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','domino_pilot.temporal','--root',str(root),'--controller'],
            env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(__import__('json').dumps(dict(root=str(root),controller_pid=child.pid,session=child.pid)),flush=True)


def launch(root,prior):
    repo=Path.cwd().resolve();root=Path(root).resolve();prior=Path(prior).resolve()
    if read(prior/'RUN_STATUS.json')['status']!='completed':raise ValueError('Sparse reference incomplete')
    for name in PROTECTED:
        if sha256(repo/'src'/name)!=sha256(prior/'code'/name):raise ValueError('Sparse protocol implementation changed: '+name)
    cfg=read(prior/'config.json');old=Path(cfg['data'])
    val=[r for r in records(old/'manifest.jsonl') if r['split']=='val']
    # One medium and one high motion validation diagnostic; predetermined by the old train bins.
    diagnostic=[next(r for r in val if r['motion_bin']==b)['sample_id'] for b in (1,2)]
    cfg.update(run=str(root),prior=str(prior),sparse_data=str(old),data=str(root/'data'),
        sparse_checkpoint=read(prior/'UNIFORM/selected_checkpoint.json')['path'],
        intervention_ids=diagnostic,history_protocol='dense [t-10,t-5,t] at 30fps',
        future_protocol='unchanged [t+15,t+30]',training_sampler='UNIFORM',arms=['SPARSE_REUSED','DENSE'],
        purpose='Paired history-spacing ablation; same B1, target tokens, anchor, window/scene order and budget',
        sparse_reuse='Read-only completed UNIFORM from prior; training and evaluation implementations hash matched')
    extra=[prior/'config.json',old/'manifest.jsonl',old/'file_hashes.json',old/'UNIFORM_schedule.json',
        Path(cfg['sparse_checkpoint'])/'adapter_model.safetensors',Path(cfg['source'])/'frames/frames_index.jsonl',
        prior/'UNIFORM/dev/metrics.jsonl',prior/'codec/metrics.jsonl']
    cfg['input_hashes'].update({str(p):sha256(p) for p in extra})
    root.mkdir(parents=True,exist_ok=False);write(root/'config.json',cfg);(root/'code').mkdir()
    for package in ('domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(repo/'src'/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(repo/'src/image_tokenizer.py',root/'code/image_tokenizer.py')
    write(root/'code_hashes.json',{str(p.relative_to(root/'code')):sha256(p) for p in (root/'code').rglob('*.py')})
    (root/'SPARSE').symlink_to(prior/'UNIFORM',target_is_directory=True)
    write(root/'RUN_STATUS.json',dict(status='launching',created=now(),config=str(root/'config.json'),
        code_snapshot=str(root/'code'),reused_sparse=str(prior/'UNIFORM'),
        jobs={stage:dict(status='queued') for stage in STAGES},no_other_processes_stopped=True,final_test_evaluated=False,grpo_started=False))
    collect(root);detach(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prior')
    p.add_argument('--worker',choices=STAGES);p.add_argument('--controller',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.worker:worker(a.root,a.worker)
    elif a.controller:controller(a.root)
    elif a.resume:
        root=Path(a.root).resolve();status=read(root/'RUN_STATUS.json')
        if status['status']!='resource_unavailable' or Path(f"/proc/{status.get('controller_pid')}").exists():
            raise ValueError('Only a stopped resource-unavailable controller can resume')
        for name,digest in read(root/'code_hashes.json').items():
            if sha256(root/'code'/name)!=digest:raise ValueError('Snapshot changed')
        detach(root)
    else:
        if not a.prior:p.error('--prior required')
        launch(a.root,a.prior)


if __name__=='__main__':main()
