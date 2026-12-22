"""Detached bounded smoke controller. Waits on child exit; no status polling loop."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from .train import write
from domino.data import sha256

REPO = Path(__file__).resolve().parents[2]
B1 = REPO/'checkpoints/domino_action_free_stage1/B1/20260914T182240Z/overfit64/checkpoint-128'


def gpu_snapshot():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return {int(p[0]): dict(uuid=p[1], free_mib=int(p[2]), utilization=int(p[3]))
            for line in text.strip().splitlines() for p in [[s.strip() for s in line.split(',')]]}


def controller(root):
    root = Path(root)
    status = json.loads((root/'RUN_STATUS.json').read_text())
    status.update(status='starting', controller_pid=os.getpid(), controller_session=os.getsid(0))
    children = {}

    def start(group, gpu):
        current = gpu_snapshot()[gpu]
        if current['free_mib'] < 42000 or current['utilization'] > 30:
            status['experiments'][group] = dict(status='resource_unavailable', gpu=gpu, snapshot=current)
            write(root/'RUN_STATUS.json', status)
            return None
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=current['uuid'], DOMINO_GPU_MEMORY_LIMIT_MIB='36000',
            PYTHONPATH=str(REPO/'src')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
            OMP_NUM_THREADS='4', WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false')
        out = root/group
        out.mkdir(exist_ok=True)
        log = out/'train.log'
        command = [sys.executable, '-m', 'future_frame.train', '--config', str(root/'configs'/f'{group}.json'), '--output', str(out)]
        with log.open('ab', buffering=0) as f:
            process = subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                                       stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        status['experiments'][group] = dict(status='started', pid=process.pid, session=process.pid,
            gpu=gpu, gpu_uuid=current['uuid'], started=datetime.now(timezone.utc).isoformat(),
            log=str(log), output=str(out), config=str(root/'configs'/f'{group}.json'),
            command=command, allocator_cap_mib=36000, launch_snapshot=current)
        write(root/'RUN_STATUS.json', status)
        children[group] = process
        return process

    def finish(group):
        process = children[group]
        code = process.wait()
        record = status['experiments'][group]
        state_path = Path(record['output'])/'STATUS.json'
        latest = json.loads(state_path.read_text()) if state_path.exists() else {}
        record.update(status=latest.get('status', 'finished' if code == 0 else 'failed'), exit_code=code,
                      finished=datetime.now(timezone.utc).isoformat(), result=latest)
        write(root/'RUN_STATUS.json', status)
        return code

    available = [gpu for gpu, r in gpu_snapshot().items()
                 if gpu in (1, 4) and r['free_mib'] >= 42000 and r['utilization'] <= 30]
    if not available:
        status.update(status='resource_unavailable', formal_pilot_started=False)
        write(root/'RUN_STATUS.json', status)
        return
    baseline_gpu = available[0]
    method_gpu = available[1] if len(available) > 1 else baseline_gpu
    baseline = start('B-SEQ', baseline_gpu)
    baseline_finished = False
    if len(available) == 1 and baseline is not None:
        finish('B-SEQ')
        baseline_finished = True
    method = start('P-BASE', method_gpu)
    status['status'] = 'smoke_running'
    write(root/'RUN_STATUS.json', status)
    # P-BASE and P-PHYS run sequentially on the same physical GPU.
    if method is not None and finish('P-BASE') == 0:
        physics = start('P-PHYS', method_gpu)
        if physics is not None:
            finish('P-PHYS')
    else:
        status['experiments']['P-PHYS'] = dict(status='blocked_by_P_BASE_smoke')
    if baseline is not None and not baseline_finished:
        finish('B-SEQ')
    completed = all(status['experiments'].get(g, {}).get('status') == 'smoke_complete_await_learning_review'
                    for g in ('B-SEQ', 'P-BASE', 'P-PHYS'))
    status.update(status='smoke_complete_await_learning_review' if completed else 'smoke_incomplete',
                  finished=datetime.now(timezone.utc).isoformat(), formal_pilot_started=False)
    write(root/'RUN_STATUS.json', status)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-root')
    p.add_argument('--controller', action='store_true')
    a = p.parse_args()
    if a.controller:
        try:
            controller(a.output_root)
        except BaseException:
            traceback.print_exc()
            raise
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = Path(a.output_root).resolve() if a.output_root else REPO/'outputs/future_frame_pilot/movi_a'/stamp
    root.mkdir(parents=True, exist_ok=False)
    (root/'configs').mkdir()
    common = dict(base='/villa/wanghao26/models/domino_swirl_fdm', b1=str(B1),
        data=str(REPO/'data/future_frame/movi_a_128'), vae='/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        seed=42, history=3, horizon=2, steps=8, batch_size=1, gradient_accumulation=1,
        learning_rate=1e-5, stage='engineering_smoke', max_length=6144,
        initialization='B1 selected checkpoint-128; optimizer reset',
        decode=dict(samples=1, horizon=2, tokens_per_image=1024, do_sample=False, use_cache=True))
    for group, weight in [('B-SEQ', 0.), ('P-BASE', 0.), ('P-PHYS', .1)]:
        write(root/'configs'/f'{group}.json', common | dict(group=group, physics_weight=weight))
    write(root/'RUN_STATUS.json', dict(status='launching', created=datetime.now(timezone.utc).isoformat(),
        purpose='8-step engineering smoke; no method efficacy claim', experiments={'P-PHYS': {'status': 'queued_after_P_BASE'}},
        configuration_sha256={g: sha256(root/'configs'/f'{g}.json') for g in ('B-SEQ', 'P-BASE', 'P-PHYS')},
        initialization=str(B1), data_manifest=str(REPO/'data/future_frame/movi_a_128/manifest.jsonl'),
        formal_pilot_started=False, stage1_outputs_modified=False))
    env = os.environ.copy()
    env['PYTHONPATH'] = str(REPO/'src')
    with (root/'controller.log').open('ab', buffering=0) as log:
        proc = subprocess.Popen([sys.executable, '-m', 'future_frame.launch', '--controller', '--output-root', str(root)],
            env=env, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(output=str(root), controller_pid=proc.pid, session=proc.pid)), flush=True)


if __name__ == '__main__':
    main()
