"""Freeze and detach a single diagnostic -> conditional GRPO run."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .audit import digest, write, now, BAD_GPU

# Codex-reviewed image-pair descriptions: diagnostic controls only, never SFT labels.
CONTROLS = [
    ('The green ball shifts slightly to the left while the domino arrangement stays nearly unchanged.',
     'The domino arrangement remains nearly unchanged as the green ball moves a little leftward.',
     'The green ball shifts slightly to the right while the domino arrangement stays nearly unchanged.',
     'The domino arrangement remains nearly unchanged as the green ball moves a little rightward.'),
    ('The ball shifts slightly to the right while the fallen dominoes remain in place.',
     'The fallen dominoes stay in place as the ball moves a little rightward.',
     'The ball shifts slightly to the left while the fallen dominoes remain in place.',
     'The fallen dominoes stay in place as the ball moves a little leftward.'),
    ('The ball and the scattered dominoes remain in nearly the same positions.',
     'There is little visible change in the ball or the scattered dominoes.',
     'The ball moves across the platform and the scattered dominoes stand upright.',
     'The scattered dominoes rise upright as the ball crosses the platform.'),
    ('The ball and the arrangement of brown dominoes remain nearly unchanged.',
     'There is little visible change in the ball or the brown domino arrangement.',
     'The ball moves across the platform and the brown dominoes stand upright.',
     'The brown dominoes rise upright as the ball crosses the platform.'),
    ('The silver ball moves slightly to the left while the domino arrangement stays nearly unchanged.',
     'The domino arrangement stays nearly unchanged as the silver ball shifts a little leftward.',
     'The silver ball moves slightly to the right while the domino arrangement stays nearly unchanged.',
     'The domino arrangement stays nearly unchanged as the silver ball shifts a little rightward.'),
    ('The ball is no longer visible in the second image while the domino arrangement stays nearly unchanged.',
     'The domino arrangement changes little and the ball is outside the visible image in the second frame.',
     'The ball remains visible in the same position while the domino arrangement stays nearly unchanged.',
     'The domino arrangement changes little and the ball stays at its original visible position in the second frame.'),
]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=a.out.resolve()
    if (out/'config.json').exists():raise ValueError('Refusing duplicate launch or overwrite')
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    resources=[[s.strip() for s in line.split(',')] for line in raw.strip().splitlines()]
    eligible=[r for r in resources if r[1]!=BAD_GPU and int(r[2])>=34096]
    if not eligible:raise RuntimeError('No eligible GPU; no worker launched')
    gpu=min(eligible,key=lambda r:(int(r[3]),-int(r[2])))
    data=Path('outputs/domino_temporal_v3/20260920T145152Z/data').resolve()
    old=Path('outputs/natural_language_idm/20260922_native_caption_audit').resolve()
    previous=json.loads((old/'config.json').read_text())
    ids=[r['sample_id'] for r in previous['items'] if r['variant']=='forward']
    manifest={r['sample_id']:r for r in (json.loads(line) for line in (data/'manifest.jsonl').read_text().splitlines())}
    rows=[]
    for sid,controls in zip(ids,CONTROLS):
        row=manifest[sid].copy();row['control']=dict(zip(('positive','paraphrase','negative','negative_paraphrase'),controls))
        if row['split'] not in ('train','val'):raise ValueError('No dev/test access')
        rows.append(row)
    if len(rows)!=6 or len({r['scene_id'] for r in rows})!=6:raise ValueError('Unexpected pair set')
    for i,row in enumerate(rows):
        for side,path in [('source',row['history_rgb'][-1]),('target',row['target_rgb'][0])]:
            if digest(data/path)!=digest(old/f'inputs/{i}_{side}.png'):
                raise ValueError('Reviewed image changed')
    fetch=json.loads((out/'FETCH_RETRY_LAUNCH.json').read_text())
    adapter=Path('outputs/domino_temporal_v3/20260920T145152Z/DENSE/checkpoint-1024').resolve()
    input_paths=[data/'manifest.jsonl',adapter/'adapter_model.safetensors',adapter/'adapter_config.json']
    for row in rows:input_paths += [data/p for p in row['history_vq']+[row['target_vq'][0]]]
    cfg=dict(seed=42,rows=rows,data=str(data),fwm_base='/villa/wanghao26/models/domino_swirl_fdm',
        fwm_adapter=str(adapter),idm_base=fetch['model'],fetch_pid=fetch['pid'],
        idm_repository='cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_idp-vidgen-option-1',
        idm_revision='26e4ef80767e89ec35469dad023f5daedd82451e',gpu=int(gpu[0]),gpu_uuid=gpu[1],
        launch_free_mib=int(gpu[2]),allocator_cap_mib=30000,reward_margin=1e-4,
        gates=dict(min_plain_text_rate=.75,min_train_control_wins=3,min_val_control_wins=1,
                   min_informative_train_groups=3,min_reward_margin=1e-4,max_repeat_error=1e-5),
        diagnostic_group_size=4,training_group_size=2,steps_per_phase=4,cycles=1,learning_rate=5e-7,
        beta=.04,temperature=.8,top_p=1.,top_k=0,max_text_tokens=128,image_tokens=1024,
        scope='First-horizon mechanism pilot: retain DENSE 3->2 prompt but score/generate first 0.5s image only. Posterior-conditioned; not causal forecasting evaluation.',
        annotation_source='Codex direct inspection of all six source/target pairs; diagnostic contrasts only; not independent human ground truth',
        pam_enabled=False,legacy_grpo_resume=False,input_hashes={str(p):digest(p) for p in input_paths})
    write(out/'config.json',cfg)
    code=out/'code';code.mkdir()
    for package in ('natural_language_idm','domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(Path('src')/package,code/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for file in ('utils.py','image_tokenizer.py'):shutil.copyfile(Path('src')/file,code/file)
    write(out/'code_hashes.json',{str(p.relative_to(code)):digest(p) for p in code.rglob('*.py')})
    write(out/'RUN_STATUS.json',dict(status='prepared',stage='ready',created_at=now(),gpu=cfg['gpu'],gpu_uuid=cfg['gpu_uuid'],
        config=str(out/'config.json'),output=str(out),log=str(out/'run.log'),training_started=False,legacy_grpo_resumed=False))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=cfg['gpu_uuid'],PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
        PYTHONPATH=str(code)+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
    with (out/'run.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','natural_language_idm.paired_probe','--out',str(out)],env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(out/'LAUNCH.json',dict(pid=child.pid,session=child.pid,gpu=cfg['gpu'],started_at=now(),log=str(out/'run.log'),output=str(out)))
    print((out/'LAUNCH.json').read_text())


if __name__=='__main__':main()
