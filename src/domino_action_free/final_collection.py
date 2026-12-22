"""Frozen dev evaluation and result collection only; never invokes training."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
STATUS = ROOT / 'outputs/domino_action_free_stage1/RUN_STATUS.json'
DATA = ROOT / 'outputs/domino_action_free_stage1/data'
KEYS = ['global_psnr', 'global_ssim', 'global_lpips', 'motion_psnr', 'motion_ssim',
        'motion_lpips', 'background_lpips', 'source_copy_rate', 'valid_image_rate',
        'blank_corrupt_rate', 'target_token_nll']


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def audit(out):
    from .data import paired_config
    import yaml
    status = read(STATUS)
    jobs = status['jobs']
    b, m = Path(jobs['B1']['output_dir']), Path(jobs['M1']['output_dir'])
    bc, mc = read(b/'config.json'), read(m/'config.json')
    paired_config(bc, mc)
    assert yaml.safe_load(Path(jobs['B1']['config']).read_text()) == bc
    assert yaml.safe_load(Path(jobs['M1']['config']).read_text()) == mc
    ih = read(b/'input_hashes.json')
    assert ih == read(m/'input_hashes.json')
    assert sha(DATA/'overfit64.jsonl') == ih['train_sha256']
    assert sha(DATA/'val_fixed.jsonl') == ih['val_sha256']
    for name, expected in ih['model']['files'].items():
        assert sha(Path(os.environ['FDM_MODEL_PATH'])/name) == expected, name
    init = read(b/'overfit64/initialization.json')
    assert init == read(m/'overfit64/initialization.json')
    assert init['old_adapter_used'] is False and init['resume'] is None
    acb, acm = read(b/'overfit64/checkpoint-128/adapter_config.json'), read(m/'overfit64/checkpoint-128/adapter_config.json')
    acb['target_modules'] = sorted(acb['target_modules'])
    acm['target_modules'] = sorted(acm['target_modules'])
    assert acb == acm
    rb, rm = read(b/'overfit64/runtime_and_memory.json'), read(m/'overfit64/runtime_and_memory.json')
    assert rb['steps'] == rm['steps'] == 128
    assert rb['effective_target_tokens'] == rm['effective_target_tokens'] == 1048576
    dev = rows(DATA/'dev_eval.jsonl')
    ids = {r['run_id'] for r in dev}
    assert len(dev) == len(ids) == 128
    assert sum(r['split'] == 'id_test' for r in dev) == 64
    assert sum(r['split'] == 'ood_test' for r in dev) == 64
    assert not ids.intersection(r['run_id'] for r in rows(DATA/'overfit64.jsonl'))
    assert not ids.intersection(r['run_id'] for r in rows(DATA/'val_fixed.jsonl'))
    # Check the small, completed diagnostics without confusing them with dev.
    for phase in ('B0', 'overfit64', 'val_fixed'):
        bp = read(Path(jobs['B1']['eval_dir'])/phase/'protocol.json')
        mp = read(Path(jobs['M1']['eval_dir'])/phase/'protocol.json')
        assert bp == mp
    checkpoints = {}
    for name, job in jobs.items():
        selected = read(Path(job['output_dir'])/'overfit64/best_checkpoint.json')
        checkpoint = Path(selected['path'])
        validations = {str(p.parent): read(p)['global_nll'] for p in (Path(job['output_dir'])/'overfit64').glob('checkpoint-*/validation.json')}
        assert validations[str(checkpoint)] == min(validations.values())
        checkpoints[name] = {'selected': str(checkpoint), 'selected_by': 'minimum val_fixed global NLL; frozen before dev',
                             'selected_step': int(checkpoint.name.split('-')[-1]),
                             'selected_adapter_sha256': sha(checkpoint/'adapter_model.safetensors'),
                             'final_step': 128, 'final_checkpoint': str(Path(job['output_dir'])/'overfit64/checkpoint-128'),
                             'final_adapter_sha256': sha(Path(job['output_dir'])/'overfit64/checkpoint-128/adapter_model.safetensors'),
                             'validation': read(checkpoint/'validation.json')}
    report = {'passed': True, 'checked_at': now(), 'same_source_and_weight_hashes': True,
              'same_initial_adapter_hash': init['adapter_sha256'], 'same_lora': acb,
              'same_train_val_manifests': ih, 'optimizer_steps_each': 128,
              'effective_target_tokens_each': 1048576, 'training_seed': 42,
              'training_seeds_count': 1, 'generation_protocol': bc['evaluation'],
              'dev_manifest': str(DATA/'dev_eval.jsonl'), 'dev_manifest_sha256': sha(DATA/'dev_eval.jsonl'),
              'dev_runs': 128, 'dev_id_runs': 64, 'dev_ood_runs': 64,
              'checkpoints': checkpoints, 'paper_test_used': False,
              'existing_evaluator_sha256': sha(ROOT/'src/domino_action_free/evaluate.py'),
              'note': 'Same trained budget; selected checkpoint steps differ under the same preregistered val rule.'}
    write(out/'pairing_audit.json', report)
    return report


def worker(out, method, gpu, budget):
    # This process only loads frozen weights and calls the existing evaluation.
    import torch
    from transformers import AutoTokenizer, set_seed
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from domino.train import load_base, attach_adapter
    from .train import model_args, limit_gpu_memory
    from .data import ActionFreeDataset
    from .evaluate import generate_evaluate, load_local_lpips
    assert torch.cuda.device_count() == 1
    limit_gpu_memory()
    audit_report = read(out/'pairing_audit.json')
    assert sha(DATA/'dev_eval.jsonl') == audit_report['dev_manifest_sha256']
    job = read(STATUS)['jobs']['M1' if method == 'M1' else 'B1']
    cfg = read(Path(job['output_dir'])/'config.json')
    cfg['experiment'] = method
    assert load_local_lpips() is not None, 'Required LPIPS weights unavailable'
    model_path = os.environ['FDM_MODEL_PATH']
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    args = model_args(cfg, model_path)
    set_seed(cfg['seed'])
    started = time.monotonic()
    model = load_base(args).to('cuda')
    if method != 'B0':
        ckpt = audit_report['checkpoints'][method]
        assert sha(Path(ckpt['selected'])/'adapter_model.safetensors') == ckpt['selected_adapter_sha256']
        model, _ = attach_adapter(model, args)
        set_peft_model_state_dict(model, load_file(str(Path(ckpt['selected'])/'adapter_model.safetensors')))
    model.requires_grad_(False)
    ds = ActionFreeDataset(os.environ['DATA_ROOT'], DATA/'dev_eval.jsonl', tok, cfg['max_length'])
    print(json.dumps({'event': 'dev_evaluation_started', 'method': method, 'pid': os.getpid(),
                      'gpu': gpu, 'runs': len(ds), 'generations': len(ds)*5, 'time': now()}), flush=True)
    generate_evaluate(model, tok, ds, cfg, out/method, os.environ['VAE_PATH'], limit=128)
    protocol = read(out/method/'protocol.json')
    protocol.update(manifest_split='dev_eval: id_test + ood_test', split_counts={'id_test':64,'ood_test':64}, manifest_sha256=audit_report['dev_manifest_sha256'])
    write(out/method/'protocol.json', protocol)
    elapsed = time.monotonic() - started
    write(out/method/'runtime_and_memory.json', {'elapsed_seconds': elapsed, 'gpu_hours': elapsed/3600,
          'peak_allocated_gb': torch.cuda.max_memory_allocated()/1e9,
          'generations': len(ds)*5, 'generations_per_second': len(ds)*5/elapsed,
          'gpu': gpu, 'allocator_cap_mib': budget})
    write(out/method/'completion.json', {'completed': True, 'finished_at': now(), 'runs': len(ds),
          'manifest_sha256': audit_report['dev_manifest_sha256'], 'method': method,
          'checkpoint': audit_report['checkpoints'].get(method), 'training_performed': False})
    print(json.dumps({'event': 'dev_evaluation_completed', 'method': method, 'time': now()}), flush=True)


def comparison(method_dirs, output, expected_ids=None):
    import numpy as np
    from .compare import aggregate_seeds
    from .evaluate import paired_bootstrap
    output.mkdir(parents=True, exist_ok=True)
    records = {name: rows(path/'per_sample_metrics.jsonl') for name, path in method_dirs.items()}
    protocols = {name: read(path/'protocol.json') for name, path in method_dirs.items()}
    identities = [{(r['run_id'], r['transition_id'], r['decode'], r['seed'], r['generation_seed']) for r in group} for group in records.values()]
    assert all(identity == identities[0] for identity in identities)
    assert all(p == protocols['B1'] for p in protocols.values())
    for name, group in records.items():
        assert len(group) == len(identities[0]), 'Duplicate evaluations'
        if expected_ids is not None:
            assert {r['transition_id'] for r in group} == expected_ids
            assert len(group) == 5*len(expected_ids)
    agg = {name: aggregate_seeds(group, KEYS) for name, group in records.items()}
    control = read(method_dirs['B1']/'source_copy_metrics.json')
    agg['source_copy'] = control
    ci = {key: paired_bootstrap(agg['B1'], agg['M1'], key) for key in KEYS}
    means = {}
    for name, group in agg.items():
        means[name] = {}
        for key in KEYS:
            values = [r[key] for r in group if r.get(key) is not None]
            means[name][key] = {'mean': float(np.mean(values)) if values else None,
                               'median': float(np.median(values)) if values else None,
                               'std': float(np.std(values, ddof=1)) if len(values)>1 else None,
                               'n': len(values), 'unavailable': len(group)-len(values)}
    failure_summary = {name: {'decode_failures': sum(r.get('valid_image_rate') == 0 for r in group),
                            'empty_motion_masks': sum(bool(r.get('empty_motion_mask')) for r in group),
                            'records': len(group)} for name, group in records.items()}
    bmap = {r['run_id']: r for r in agg['B1']}
    worst = []
    for r in agg['M1']:
        b = bmap[r['run_id']]
        worst.append({'run_id': r['run_id'], 'motion_lpips_delta': None if r.get('motion_lpips') is None or b.get('motion_lpips') is None else r['motion_lpips']-b['motion_lpips'],
                      'background_lpips_delta': None if r.get('background_lpips') is None or b.get('background_lpips') is None else r['background_lpips']-b['background_lpips'],
                      'B1': b, 'M1': r})
    worst.sort(key=lambda r: r['motion_lpips_delta'] if r['motion_lpips_delta'] is not None else float('-inf'), reverse=True)
    result = {'means': means, 'paired_bootstrap': ci, 'failure_summary': failure_summary,
              'worst_motion_regressions': worst[:5], 'training_seeds': 1, 'sampling_seeds': [42,43,44,45],
              'resampling_unit': 'trajectory after averaging all four generation seeds',
              'bootstrap_repetitions': 2000, 'bootstrap_seed': 42,
              'motion_missing_note': 'Empty masks are undefined region metrics, not decode failures; retained in rate denominators.',
              'rate_ci_caveat': 'All-zero/all-one paired rates yield degenerate empirical bootstrap CI; no assurance against unseen rare failures.',
              'scene_integrity': 'Human review required; no validated ball/domino detector.'}
    write(output/'paired_bootstrap.json', ci)
    write(output/'aggregate_metrics.json', result)
    write(output/'per_trajectory_metrics.json', agg)
    # Keep greedy separate from the four-seed primary comparison.
    greedy = {name: [r for r in group if r['decode']=='greedy'] for name, group in records.items()}
    write(output/'greedy_paired_bootstrap.json', {key: paired_bootstrap(greedy['B1'],greedy['M1'],key) for key in KEYS})
    return result, records


def gate(result, cfg):
    ci = result['paired_bootstrap']
    checks = {'motion_lpips_improved': ci['motion_lpips']['ci95'] is not None and ci['motion_lpips']['ci95'][1] < 0,
              'motion_ssim_improved': ci['motion_ssim']['ci95'] is not None and ci['motion_ssim']['ci95'][0] > 0}
    for key, margin in cfg['evaluation']['noninferiority_margins'].items():
        bounds = ci[key]['ci95']
        checks[key+'_noninferior'] = bounds is not None and (bounds[0] >= -margin if key=='valid_image_rate' else bounds[1] <= margin)
    return {'statistical_checks': checks, 'statistical_gate_passed': all(checks.values()),
            'scene_integrity_review': 'pending', 'overall_gate_passed': False,
            'status': 'AWAIT_SCENE_REVIEW' if all(checks.values()) else 'NOT_PASSED',
            'pilot_authorized': False, 'new_training_started': False}


def table(result):
    names = ['B0','B1','M1','source_copy']
    lines = ['| 指标 | B0 | B1 | M1 | Source copy | M1−B1 [95% CI] |', '|---|---:|---:|---:|---:|---|']
    def fmt(value):
        return 'N/A' if value is None else f'{value:.5f}'
    for key in KEYS:
        vals = [fmt(result['means'][name][key]['mean']) for name in names]
        d = result['paired_bootstrap'][key]
        delta = 'N/A' if d['ci95'] is None else f"{d['mean']:+.5f} [{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}] (n={d['n']})"
        lines.append('| '+key+' | '+' | '.join(vals)+' | '+delta+' |')
    return '\n'.join(lines)


def report(out, result, scope, status_text, gate_result=None):
    audit_report = read(out/'pairing_audit.json')
    ck = audit_report['checkpoints']
    text = '# Dominoes Stage 1 配对结果\n\n'
    text += f'更新时间：{now()}。{status_text}\n\n'
    text += '训练完成的是 64-run overfit、128 optimizer steps（每组 1,048,576 target tokens）；pilot/final 未训练。单训练 seed=42；四个生成 seed 不代表多训练 seed。\n\n'
    text += '## 配对审计\n\n'
    text += f"公共模型和初始 LoRA 哈希、train/val manifest、LoRA、学习率、训练 steps、seed、生成协议均一致，审计通过。B1 使用 val 选定 step {ck['B1']['selected_step']}；M1 使用 val 选定 step {ck['M1']['selected_step']}。两者最终保存步数均为 128，选中步数不同来自同一个预注册规则，未依据 dev 更换 checkpoint。\n\n"
    text += f"审计与权重 SHA256：`{out/'pairing_audit.json'}`。固定 dev manifest SHA256：`{audit_report['dev_manifest_sha256']}`。\n\n"
    text += '## '+scope+'\n\n'+table(result)+'\n\n'
    text += 'PSNR 越高越好，SSIM 越高越好，LPIPS 越低越好。所有主表先在每个 trajectory 内平均四个固定 seed，再做 2,000 次 trajectory paired bootstrap。greedy 另存；不选最好 seed。空运动 mask 的区域指标为 N/A，不当成坏图；有效率/坏图率保留全部样本。\n\n'
    text += 'Source-copy 使用未经过 VQ 重建的原始 source，包含编码重建优势；copy rate 的 MAE<0.01 阈值不能排除“重建后的 source copying”。valid/blank 是解码和像素代理，不是球、骨牌或物理动态正确性。全零错误率的 bootstrap CI 退化，不能证明未来零失败。\n\n'
    text += '## 门禁与失败案例\n\n'
    text += (json.dumps(gate_result,ensure_ascii=False,indent=2) if gate_result else '完整 dev 尚未完成，门禁不放行；当前验证诊断不能代替 dev 结论。')+'\n\n'
    for case in result['worst_motion_regressions'][:3]:
        text += f"- `{case['run_id']}`：四-seed 平均 motion LPIPS Δ={case['motion_lpips_delta']}，background LPIPS Δ={case['background_lpips_delta']}。这是指标退化案例，物体级原因需图像审阅。\n"
    text += '\n下一步：先完成固定 dev 和盲审，检查球/骨牌保留、运动方向及场景伪影；未通过不进入 pilot。不得据本轮 dev 做新的超参数选择。没有启动 GRPO、多场景、新训练或 sweep。\n\n'
    if (out/'validation_visual_review.json').exists():
        text += f"已审阅的验证失败图记录：`{out/'validation_visual_review.json'}`。3733 seed43 出现构图/背景及骨牌排列漂移；6405 seed44 球移到下沿且背景改变。属于验证失败案例，不是 dev 失败率。\n\n"
    text += f"结果目录：`{out}`。完整日志不读取；本次训练日志仅 tail -n 200（每个实际不足 200 行）。\n"
    tmp = ROOT/'STAGE1_EXPERIMENT_REPORT.md.tmp'
    tmp.write_text(text)
    os.replace(tmp, ROOT/'STAGE1_EXPERIMENT_REPORT.md')


def finish(out):
    status = read(STATUS)
    expected = {r['transition_id'] for r in rows(DATA/'dev_eval.jsonl')}
    result, records = comparison({name: out/name for name in ('B0','B1','M1')}, out/'paired', expected)
    cfg = read(Path(status['jobs']['B1']['output_dir'])/'config.json')
    g = gate(result, cfg)
    write(out/'paired/gate.json', g)
    from .compare import blind_review
    blind_review(DATA/'dev_eval.jsonl', records, out/'paired', Path(os.environ['DATA_ROOT']))
    # Descriptive ID/OOD strata, kept separate from the pooled primary endpoints.
    from .compare import aggregate_seeds
    from .evaluate import paired_bootstrap
    splits = {r['run_id']: r['split'] for r in rows(DATA/'dev_eval.jsonl')}
    grouped = {}
    for split in ('id_test', 'ood_test'):
        group = {name: aggregate_seeds([r for r in rr if splits[r['run_id']]==split], KEYS) for name,rr in records.items()}
        grouped[split] = {key: paired_bootstrap(group['B1'], group['M1'], key) for key in KEYS}
    write(out/'paired/id_ood_paired_bootstrap.json', grouped)
    report(out, result, '固定 dev：128 trajectories（ID/OOD 各 64），每方法 640 次生成', '训练与固定 dev 评估均完成。', g)
    status['final_evaluation'].update(state='completed', completed_at=now(), results=str(out/'paired/aggregate_metrics.json'),
                                     gate=g, blinded_review=str(out/'paired/blinded_review.html'))
    status['status'] = 'dev_evaluation_completed_gate_'+g['status'].lower()
    status['checked_at'] = now()
    write(STATUS, status)


def supervise(out):
    status = read(STATUS)
    evaluation = status['final_evaluation']
    processes = {}
    snapshot = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
    write(out/'launch_gpu_snapshot.json', {'time':now(), 'snapshot':snapshot})
    free = {int(line.split(',')[0]):int(line.split(',')[1]) for line in snapshot.splitlines()}
    for job in evaluation['jobs'].values():
        assert free[job['gpu']] >= job['memory_budget_mib']+4096, 'Insufficient free GPU memory; no processes stopped'
    handles = []
    for name, job in evaluation['jobs'].items():
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(job['gpu']), DOMINO_GPU_MEMORY_LIMIT_MIB=str(job['memory_budget_mib']),
                   WANDB_MODE='disabled', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        log = open(job['log'], 'a', buffering=1)
        handles.append(log)
        command = [sys.executable, '-u', '-m', 'domino_action_free.final_collection', '--worker', name,
                   '--output', str(out), '--gpu', str(job['gpu']), '--budget', str(job['memory_budget_mib'])]
        proc = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes[name] = proc
        job.update(pid=proc.pid, started_at=now(), state='running')
    evaluation.update(state='running', supervisor_pid=os.getpid(), started_at=now())
    status['status'] = 'training_completed_dev_evaluation_running'
    write(STATUS, status)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(proc.wait): name for name,proc in processes.items()}
        for future in as_completed(futures):
            name = futures[future]
            code = future.result()
            status = read(STATUS)
            status['final_evaluation']['jobs'][name].update(exit_code=code, finished_at=now(), state='completed' if code==0 else 'failed')
            write(STATUS, status)
    for handle in handles:
        handle.close()
    if any(proc.returncode for proc in processes.values()):
        status = read(STATUS)
        status['final_evaluation']['state'] = 'failed'
        status['status'] = 'training_completed_dev_evaluation_failed'
        write(STATUS, status)
        diagnostic = read(out/'val_diagnostic/aggregate_metrics.json')
        report(out, diagnostic, '已有 8-run validation 诊断；非 dev 最终结果', '训练完成；固定 dev 评估有失败，详见 RUN_STATUS 和落盘日志。')
        return
    finish(out)


def recover_b0(out, wait_pid):
    """Wait on process-exit notification, then reuse the freed B1 GPU; no polling."""
    import select
    try:
        if hasattr(os, 'pidfd_open'):
            fd = os.pidfd_open(wait_pid)
        else:
            # Local x86_64 unistd_64.h defines __NR_pidfd_open=434.
            import ctypes
            import platform
            assert platform.machine() == 'x86_64'
            libc = ctypes.CDLL(None, use_errno=True)
            fd = libc.syscall(434, wait_pid, 0)
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
    except ProcessLookupError:
        fd = None
    if fd is not None:
        select.select([fd], [], [])
        os.close(fd)
    status = read(STATUS)
    assert (out/'B1/completion.json').exists() and (out/'M1/completion.json').exists(), 'B1/M1 dev did not finish; B0 retry not launched'
    job = status['final_evaluation']['jobs']['B0']
    snapshot = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True)
    free = {int(line.split(',')[0]):int(line.split(',')[1]) for line in snapshot.splitlines()}
    assert free[0] >= 24576+4096, 'GPU 0 lacks retry memory; no other process stopped'
    if (out/'B0').exists():
        (out/'B0').rename(out/'B0_attempt1_oom')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', DOMINO_GPU_MEMORY_LIMIT_MIB='24576', WANDB_MODE='disabled',
               PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    log_path = out/'B0_retry.log'
    with log_path.open('a', buffering=1) as log:
        proc = subprocess.Popen([sys.executable,'-u','-m','domino_action_free.final_collection','--worker','B0',
                                 '--output',str(out),'--gpu','0','--budget','24576'], env=env, cwd=ROOT,
                                stdout=log,stderr=subprocess.STDOUT)
        job.update(state='running',gpu=0,memory_budget_mib=24576,pid=proc.pid,log=str(log_path),started_at=now())
        job.pop('exit_code',None)
        job.pop('finished_at',None)
        status['final_evaluation'].update(state='running_b0_retry',active_supervisor_pid=os.getpid())
        status['status']='training_completed_dev_evaluation_running'
        write(STATUS,status)
        code=proc.wait()
    status=read(STATUS)
    status['final_evaluation']['jobs']['B0'].update(state='completed' if code==0 else 'failed',exit_code=code,finished_at=now())
    write(STATUS,status)
    assert code==0, 'B0 retry failed; see B0_retry.log'
    finish(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', choices=['B0','B1','M1'])
    p.add_argument('--gpu', type=int)
    p.add_argument('--budget', type=int)
    p.add_argument('--supervise', action='store_true')
    p.add_argument('--recover-b0', type=int, metavar='SUPERVISOR_PID')
    a = p.parse_args()
    if a.worker:
        worker(a.output, a.worker, a.gpu, a.budget)
    elif a.supervise or a.recover_b0 is not None:
        try:
            if a.recover_b0 is not None:
                recover_b0(a.output,a.recover_b0)
            else:
                supervise(a.output)
        except Exception as exc:
            write(a.output/'collection_error.json', {'error': str(exc), 'traceback': traceback.format_exc(), 'time': now()})
            status = read(STATUS)
            status['final_evaluation'].update(state='collection_failed', error=str(exc))
            write(STATUS, status)
            raise


if __name__ == '__main__':
    main()
