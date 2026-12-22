"""Detach one finite paired train/evaluate/collect pipeline, using frozen code."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from datetime import datetime,timezone

from domino.data import sha256
from future_frame.train import write,now
from .collect import collect


def snapshot():
    result=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(p[0]):dict(uuid=p[1],free_mib=int(p[2]),utilization=int(p[3]))
            for line in result.strip().splitlines() for p in [[s.strip() for s in line.split(',')]]}


def controller(root):
    root=Path(root);status=json.loads((root/'RUN_STATUS.json').read_text())
    status.update(controller_pid=os.getpid(),controller_session=os.getsid(0),status='starting')
    children={}
    def start(group,gpu):
        r=snapshot()[gpu]
        if r['free_mib']<34096 or r['utilization']>30:
            status['jobs'][group]=dict(status='resource_unavailable',gpu=gpu,snapshot=r)
            write(root/'RUN_STATUS.json',status);return False
        out=root/group;out.mkdir(exist_ok=True)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=r['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000',OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled')
        command=[sys.executable,'-m','domino_pilot.train','--config',str(root/'configs'/f'{group}.json'),'--out',str(out)]
        with (out/'train.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children[group]=child
        status['jobs'][group]=dict(status='started',pid=child.pid,session=child.pid,gpu=gpu,gpu_uuid=r['uuid'],
            started=now(),config=str(root/'configs'/f'{group}.json'),log=str(out/'train.log'),output=str(out),
            allocator_cap_mib=30000,launch_snapshot=r,command=command)
        write(root/'RUN_STATUS.json',status);return True
    def finish(group):
        code=children[group].wait()
        p=root/group/'STATUS.json';result=json.loads(p.read_text()) if p.exists() else {'status':'failed','error':'Worker exited without status'}
        status['jobs'][group].update(status=result['status'],result=result,exit_code=code,finished=now())
        write(root/'RUN_STATUS.json',status)
        return code==0 and result['status']=='completed'
    try:
        gpus=[i for i,r in snapshot().items() if r['free_mib']>=34096 and r['utilization']<=30]
        gpus.sort(key=lambda i:(i not in (1,4),i))
        if not gpus:
            status.update(status='resource_unavailable',next_step='Relaunch into a fresh run when a suitable GPU is available; no process stopped.')
            write(root/'RUN_STATUS.json',status);return
        bgpu=gpus[0];mgpu=gpus[1] if len(gpus)>1 else bgpu
        reuse=status.get('reused_baseline') is not None
        b=False if reuse else start('B-SEQ',bgpu)
        baseline_finished=reuse
        if reuse:mgpu=bgpu
        if len(gpus)==1 and b:finish('B-SEQ');baseline_finished=True
        m=start('G-BASE',mgpu)
        status['status']='training_and_evaluation_running';write(root/'RUN_STATUS.json',status)
        if m and finish('G-BASE'):
            if start('G-DYN',mgpu):finish('G-DYN')
        else:
            status['jobs']['G-DYN']=dict(status='blocked_by_G_BASE_failure_or_resource',next_step='Inspect shared architecture before running G-DYN')
        if b and not baseline_finished:finish('B-SEQ')
        result=collect(root)
        status.update(status='completed' if result['complete'] else 'incomplete_requires_followup',
            decision=result['decision'],finished=now(),report=str(root/'REPORT.md'),next_steps=str(root/'NEXT_STEPS.md'),
            physical_law_verified=False)
        write(root/'RUN_STATUS.json',status)
    except BaseException as e:
        status.update(status='controller_failed',error=repr(e),at=now(),
            next_step='Inspect controller.log; existing workers and outputs are preserved. Do not duplicate active jobs.')
        write(root/'RUN_STATUS.json',status);traceback.print_exc();raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--controller',action='store_true');p.add_argument('--root')
    p.add_argument('--reuse-baseline',help='Completed prior run: reuse B-SEQ read-only, run only G-BASE/G-DYN')
    a=p.parse_args()
    if a.controller:controller(a.root);return
    repo=Path.cwd().resolve();data=repo/'data/domino_gated_pilot/v1'
    if not json.loads((data/'preflight.json').read_text())['passed']:raise ValueError('Data/VQ preflight missing')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root=Path(a.root).resolve() if a.root else repo/'outputs/domino_gated_pilot'/stamp
    root.mkdir(parents=True,exist_ok=False);(root/'configs').mkdir();(root/'code').mkdir()
    for package in ('domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(repo/'src'/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(repo/'src/image_tokenizer.py',root/'code/image_tokenizer.py')
    files={str(p.relative_to(root/'code')):sha256(p) for p in (root/'code').rglob('*.py')}
    write(root/'code_hashes.json',files)
    b1=repo/'checkpoints/domino_action_free_stage1/B1/20260914T182240Z/overfit64/checkpoint-128'
    common=dict(base='/villa/wanghao26/models/domino_swirl_fdm',b1=str(b1),b1_sha256=sha256(b1/'adapter_model.safetensors'),
        data=str(data),manifest_sha256=sha256(data/'manifest.jsonl'),vae='/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        seed=42,history=3,horizon=2,steps=128,gradient_accumulation=2,batch_size=1,checkpoint_every=64,
        learning_rate=1e-5,module_learning_rate=3e-4,gate_learning_rate=5e-3,
        training_scenes=32,val_scenes=8,dev_scenes=16,decode=dict(greedy=True,tokens_per_frame=1024,use_cache=True),
        primary='dev scene-paired motion LPIPS; G-DYN vs B-SEQ and G-BASE',
        provisional_background_lpips_margin=.02,gate_max_relative_embedding_rms=.1,
        scientific_claim='RGB latent-dynamics prototype; no verified physical-law constraints',
        checkpoint_selection='minimum mean val global CE at steps 64/128',code_sha256=sha256(root/'code_hashes.json'))
    for group,weight in [('B-SEQ',0.),('G-BASE',0.),('G-DYN',1.)]:
        write(root/'configs'/f'{group}.json',common|dict(group=group,aux_weight=weight))
    reused=None;jobs={g:{'status':'queued'} for g in ('B-SEQ','G-BASE','G-DYN')}
    if a.reuse_baseline:
        prior=Path(a.reuse_baseline).resolve();baseline=prior/'B-SEQ'
        previous=json.loads((baseline/'STATUS.json').read_text())
        if previous['status']!='completed' or not json.loads((baseline/'dev/summary.json').read_text())['completed']:
            raise ValueError('Cannot reuse incomplete baseline')
        old_config=json.loads((baseline/'config.json').read_text())
        comparable=lambda c:{k:v for k,v in c.items() if k not in ('group','aux_weight','code_sha256')}
        if comparable(old_config)!=comparable(common):raise ValueError('Baseline protocol differs')
        # Reuse is valid only when model, data, loss and evaluation code are unchanged.
        protected=('domino_pilot/data.py','domino_pilot/model.py','domino_pilot/train.py',
                   'domino_pilot/evaluate.py','future_frame/model.py','domino_action_free/evaluate.py')
        if any(sha256(prior/'code'/p)!=sha256(root/'code'/p) for p in protected):
            raise ValueError('Model/data/evaluation implementation changed; baseline reuse requires review')
        (root/'B-SEQ').symlink_to(baseline,target_is_directory=True)
        write(root/'configs/B-SEQ.json',old_config)
        reused=dict(run=str(prior),output=str(baseline),read_only_reuse=True,
                    reason='Scalar tensor hashing failure before G-BASE first step; training/evaluation math unchanged',
                    dev_metrics_sha256=sha256(baseline/'dev/metrics.jsonl'))
        jobs['B-SEQ']=dict(status='completed',reused_from=str(baseline),result=previous)
    write(root/'RUN_STATUS.json',dict(status='launching',created=now(),repository=str(repo),data=str(data),
        stages=['preflight and exact no-op check','fixed B1 initial reference','paired continued SFT','validation checkpoint selection',
                'validation generation collapse screen','fixed dev paired evaluation','bootstrap report and next steps'],
        jobs=jobs,reused_baseline=reused,
        no_other_processes_stopped=True,raw_physics_labels_used=False,grpo_started=False,code_snapshot=str(root/'code'),
        automatic_train_evaluate_collect=True))
    (root/'NEXT_STEPS.md').write_text('# 自动安排\n\n当前无需手工启动下一阶段。控制器将完成三组训练、验证选 checkpoint、生成门禁、开发集评估和配对报告。\n\n'
        '完成后读取 RUN_STATUS.json、REPORT.md、PAIRED_RESULTS.json 和 comparison.html；审查最佳/最差轨迹。\n\n'
        '若失败，仅查看相关日志最后 40 行并保留结果；先修正失败阶段，再决定是否扩大训练。不会自动进入 GRPO 或超参数搜索。\n')
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code')+':'+str(repo/'src')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',OMP_NUM_THREADS='4')
    with (root/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','domino_pilot.launch','--controller','--root',str(root)],
            cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(run=str(root),controller_pid=child.pid,session=child.pid)),flush=True)


if __name__=='__main__':main()
