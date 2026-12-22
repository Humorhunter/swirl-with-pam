"""Finite, detached attribution diagnostics; old runs and protocols are immutable."""
import argparse
import copy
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
from torch.nn import functional as F

from domino.data import sha256
from domino.compat import load_vae
from domino_action_free.data import motion_mask, pool_mask
from domino_action_free.evaluate import image_metrics, load_local_lpips
from domino_action_free.train import limit_gpu_memory
from future_frame.data import make_sequence
from future_frame.train import now
from .data import DominoSequence
from .model import GatedDynamics, condition_embeddings
from .evaluate import evaluate, prediction
from .train import forward
from .launch import snapshot


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def records(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def event(out, stage, **fields):
    value = dict(at=now(), stage=stage, pid=os.getpid()) | fields
    write(Path(out)/'STATUS.json', value)
    print(json.dumps(value), flush=True)


class View(DominoSequence):
    """Intervene on history only; targets, requested times and metric source stay fixed."""
    def __init__(self, root, rows, tokenizer, mode='normal'):
        if mode not in ('normal', 'reverse', 'repeat_last'):
            raise ValueError(mode)
        self.root, self.rows, self.tokenizer = Path(root), copy.deepcopy(rows), tokenizer
        self.cache, self.mode = {}, mode

    def inputs(self, index):
        result = super().inputs(index)
        history = result['history_codes']
        if self.mode == 'reverse':
            history = history.flip(0)
        elif self.mode == 'repeat_last':
            history = history[-1:].expand_as(history).clone()
        result.update(make_sequence(self.tokenizer, history.tolist(), [], self.rows[index]['timestamps']))
        result.update(history_codes=history, boi_positions=[result['prompt_length']-1])
        return result


def select_training(rows, densities):
    """Pick scenes by seed hash, then one active window each and two quiet controls."""
    train = [r for r in rows if r['split'] == 'train']
    scenes = sorted({r['scene_id'] for r in train},
                    key=lambda s: hashlib.sha256(('42:attribution:'+s).encode()).hexdigest())[:8]
    if len(scenes) != 8:
        raise ValueError('Eight training scenes required')
    active = [max((r for r in train if r['scene_id'] == s),
                  key=lambda r: (densities[r['sample_id']], r['sample_id'])) for s in scenes]
    ids = {r['sample_id'] for r in active}
    quiet = sorted((r for r in train if r['scene_id'] in scenes and r['sample_id'] not in ids),
                   key=lambda r: (densities[r['sample_id']], r['sample_id']))[:2]
    if len(quiet) != 2 or any(densities[r['sample_id']] <= 0 for r in active):
        raise ValueError('Missing active windows or quiet controls')
    return active + quiet


def select_gpu(resources):
    # Shared GPUs are authorized; preserve 4 GiB outside our 30 GiB allocator cap.
    eligible = [(i, v) for i, v in resources.items()
                if v['free_mib'] >= 34096 and v['utilization'] <= 70]
    return min(eligible, key=lambda p: (p[1]['utilization'], -p[1]['free_mib'])) if eligible else None


def dataset(cfg, rows, mode='normal'):
    from transformers import AutoTokenizer
    return View(cfg['data'], rows, AutoTokenizer.from_pretrained(cfg['base']), mode)


def codec(cfg, out):
    """Reference reconstructions on all fixed val and ten train diagnostic windows."""
    rows = cfg['val_rows'] + cfg['train_rows']
    root = Path(cfg['data'])
    vae, lpips = load_vae(cfg['vae'], 'cpu'), load_local_lpips()
    if lpips is None:
        raise ValueError('Local LPIPS required')
    mask_cfg = read(root/'motion_mask_v1.json')
    metric_cfg = dict(blank_std_threshold=.005, copy_mae_threshold=.01)
    output = []
    with torch.inference_mode():
        for row in rows:
            dest = out/row['sample_id']; dest.mkdir()
            source = Image.open(root/row['history_rgb'][-1]).convert('RGB')
            codes = torch.load(root/row['history_vq'][-1], weights_only=True).reshape(1,1024)-256000
            copied = vae.decode(codes)[0]; copied.save(dest/'vq_source.png')
            for h in range(2):
                target = Image.open(root/row['target_rgb'][h]).convert('RGB')
                codes = torch.load(root/row['target_vq'][h], weights_only=True).reshape(1,1024)-256000
                recon = vae.decode(codes)[0]; recon.save(dest/f'vq_target_{h+1}.png')
                mask, info = motion_mask(source, target, mask_cfg)
                result = dict(sample_id=row['sample_id'], scene_id=row['scene_id'], split=row['split'],
                    horizon=h+1, motion_density=info['density'],
                    raw_copy=image_metrics(source,target,source,mask,metric_cfg,lpips),
                    vq_copy=image_metrics(source,target,copied,mask,metric_cfg,lpips),
                    gt_reconstruction=image_metrics(source,target,recon,mask,metric_cfg,lpips))
                output.append(result)
                with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
            event(out, 'codec', completed_windows=len(output)//2, total_windows=len(rows))
    write(out/'RESULT.json', dict(completed=True, windows=len(rows), frames=len(output),
          notes='GT reconstruction is a codec reference, not a strict achievable error bound.'))


def load_model(cfg, checkpoint, trainable=False):
    from transformers import AutoModelForCausalLM, set_seed
    from peft import PeftModel
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one visible GPU required')
    limit_gpu_memory(); set_seed(cfg['seed'])
    model = AutoModelForCausalLM.from_pretrained(cfg['base'], torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', low_cpu_mem_usage=True, use_cache=False)
    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=trainable).cuda()
    if trainable:
        model.enable_input_require_grads()
    return model.eval()


def token_audit(ds, generated):
    output = []
    for row in ds.rows:
        source = ds.tokens([row['history_vq'][-1]])[0]-256000
        targets = ds.tokens(row['target_vq'])-256000
        preds = torch.stack([torch.load(Path(generated)/row['sample_id']/f'future_{h}.pt',
                                       weights_only=True).flatten() for h in (1,2)])
        for h in range(2):
            output.append(dict(sample_id=row['sample_id'], horizon=h+1,
                source_agreement=float((preds[h]==source).float().mean()),
                target_agreement=float((preds[h]==targets[h]).float().mean()),
                source_target_agreement=float((source==targets[h]).float().mean()),
                predicted_horizon_changed_tokens=int((preds[0]!=preds[1]).sum()),
                target_horizon_changed_tokens=int((targets[0]!=targets[1]).sum())))
    write(Path(generated)/'token_audit.json', output)
    return output


def compare_tokens(left, right, rows):
    result = []
    for row in rows:
        for h in (1,2):
            sub = Path(row['sample_id'])/f'future_{h}.pt'
            a,b = [torch.load(Path(p)/sub, weights_only=True).flatten() for p in (left,right)]
            result.append(dict(sample_id=row['sample_id'], horizon=h, changed_tokens=int((a!=b).sum())))
    return result


@torch.inference_mode()
def teacher_metrics(model, method, ds):
    """Full-vocabulary teacher-forced CE/accuracy, with separate motion accounting."""
    model.eval(); model.gradient_checkpointing_disable()
    if method is not None: method.eval()
    mask_cfg = read(ds.root/'motion_mask_v1.json')
    values = []
    for i, row in enumerate(ds.rows):
        sample = ds[i]
        ids = sample['input_ids'][None].cuda(); labels = sample['labels'][None].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            emb = model.get_input_embeddings()(ids)
            if method is not None:
                emb = condition_embeddings(emb,prediction(model,method,sample),sample['boi_positions'])
            hidden = model.get_base_model().model(inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                                                  use_cache=False).last_hidden_state
            valid = labels[:,1:] != -100
            states, targets = hidden[:,:-1][valid], labels[:,1:][valid]
            ce, correct = [], []
            for j in range(0,len(targets),128):
                logits = model.get_output_embeddings()(states[j:j+128]).float()
                ce.append(F.cross_entropy(logits, targets[j:j+128], reduction='none').cpu())
                correct.append((logits.argmax(-1)==targets[j:j+128]).float().cpu())
            ce, correct = torch.cat(ce), torch.cat(correct)
        source = Image.open(ds.root/row['history_rgb'][-1]).convert('RGB')
        masks = []
        for path in row['target_rgb']:
            target = Image.open(ds.root/path).convert('RGB')
            masks.extend(pool_mask(motion_mask(source,target,mask_cfg)[0]).tolist())
        motion = torch.tensor(masks).bool()
        values.append(dict(sample_id=row['sample_id'], global_ce=float(ce.mean()),
            motion_ce=float(ce[motion].mean()) if motion.any() else None,
            token_accuracy=float(correct.mean()),
            motion_token_accuracy=float(correct[motion].mean()) if motion.any() else None,
            first_horizon_ce=float(ce[:1024].mean()), second_horizon_ce=float(ce[1024:].mean())))
    return values


def interventions(cfg, out):
    ds = dataset(cfg, cfg['intervention_rows'])
    results = {}
    model = load_model(cfg,cfg['bseq_checkpoint'])
    results['normal_teacher'] = teacher_metrics(model,None,ds)
    for mode in ('repeat_last','reverse'):
        altered = dataset(cfg,cfg['intervention_rows'],mode)
        event(out, 'intervention', variant='B-SEQ_'+mode)
        results[mode+'_teacher'] = teacher_metrics(model,None,altered)
        dest = out/('B-SEQ_'+mode)
        evaluate(model,None,altered,cfg,dest)
        token_audit(ds,dest)
        results[mode+'_vs_normal'] = compare_tokens(Path(cfg['prior'])/'B-SEQ/val',dest,ds.rows)
    del model; gc.collect(); torch.cuda.empty_cache()
    model = load_model(cfg,cfg['gdyn_checkpoint'])
    method = GatedDynamics(model.config.hidden_size).cuda()
    method.load_state_dict(torch.load(Path(cfg['gdyn_checkpoint'])/'dynamics.pt',weights_only=True,map_location='cpu'))
    results['gate_on_teacher'] = teacher_metrics(model,method,ds)
    with torch.no_grad(): method.gate.zero_()
    results['gate_off_teacher'] = teacher_metrics(model,method,ds)
    event(out, 'intervention', variant='G-DYN_gate_off')
    dest = out/'G-DYN_gate_off'
    evaluate(model,method,ds,cfg,dest)
    token_audit(ds,dest)
    results['gate_off_vs_normal'] = compare_tokens(Path(cfg['prior'])/'G-DYN/val',dest,ds.rows)
    write(out/'RESULT.json',dict(completed=True,results=results,
        scope='Two fixed validation scenes; input interventions are diagnostic, not task scores. Times/targets/greedy decode remain fixed.'))


def overfit(cfg, out):
    from transformers import set_seed
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    train = dataset(cfg,cfg['train_rows']); val = dataset(cfg,cfg['overfit_val_rows'])
    model = load_model(cfg,cfg['bseq_checkpoint'],trainable=True)
    if any('lora_' not in n for n,p in model.named_parameters() if p.requires_grad):
        raise ValueError('Only LoRA training is allowed')
    before = dict(train=teacher_metrics(model,None,train),val=teacher_metrics(model,None,val))
    write(out/'teacher_before.json',before)
    event(out,'overfit_initial_generation')
    evaluate(model,None,train,cfg,out/'before_train')
    token_audit(train,out/'before_train')
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=.01)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    set_seed(cfg['seed']); rng = np.random.default_rng(cfg['seed'])
    # Fixed complete epochs, no outcome-based sample selection.
    order = np.concatenate([rng.permutation(len(train)) for _ in range(
        (cfg['overfit_steps']*2+len(train)-1)//len(train))])
    start = time.monotonic()
    for step in range(1,cfg['overfit_steps']+1):
        model.train(); optimizer.zero_grad(set_to_none=True); losses=[]
        for j in range(2):
            sample = train[int(order[(step-1)*2+j])]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_ = forward(model,None,sample,0.)
            if not torch.isfinite(loss): raise ValueError('Nonfinite overfit loss')
            (loss/2).backward(); losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm) or norm<=0: raise ValueError('Invalid overfit gradient')
        optimizer.step()
        row = dict(step=step,global_ce=float(np.mean(losses)),grad_norm=float(norm),
            learning_rate=cfg['learning_rate'],peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
            elapsed_seconds=time.monotonic()-start,at=now())
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        event(out,'overfit_training',**row)
        if step in (128,cfg['overfit_steps']):
            ckpt=out/f'checkpoint-{step}';ckpt.mkdir();model.save_pretrained(ckpt,safe_serialization=True)
    final = out/f"checkpoint-{cfg['overfit_steps']}"
    # Always evaluate the fixed final step; no selection using val/dev.
    expected = teacher_metrics(model,None,val)
    set_peft_model_state_dict(model,load_file(str(final/'adapter_model.safetensors')))
    actual = teacher_metrics(model,None,val)
    if max(abs(a['global_ce']-b['global_ce']) for a,b in zip(expected,actual))>1e-5:
        raise ValueError('Overfit checkpoint reload mismatch')
    write(out/'teacher_after.json',dict(train=teacher_metrics(model,None,train),val=actual))
    write(out/'reload_check.json',dict(passed=True,checkpoint=str(final)))
    event(out,'overfit_final_generation',checkpoint=str(final))
    train_passed=evaluate(model,None,train,cfg,out/'after_train');token_audit(train,out/'after_train')
    val_passed=evaluate(model,None,val,cfg,out/'after_val');token_audit(val,out/'after_val')
    write(out/'RESULT.json',dict(completed=True,checkpoint=str(final),steps=cfg['overfit_steps'],
        train_collapse_screen_passed=train_passed,val_collapse_screen_passed=val_passed,
        scope='Eight train scenes, ten windows; finite capacity/optimization diagnostic, not a new paired benchmark.'))


def means(rows, keys):
    return {k:float(np.mean([r[k] for r in rows if r.get(k) is not None]))
            for k in keys if any(r.get(k) is not None for r in rows)}


def collect(root):
    cfg=read(root/'config.json');result={};lines=['# Dominoes 归因排查结果','',
        '固定验证集条件干预与八轨迹过拟合诊断；不属于新的 dev 成绩或物理规律验证。','']
    if (root/'codec/RESULT.json').exists():
        entries=records(root/'codec/metrics.jsonl');result['codec']={}
        lines += ['## 编解码对照','','| split / reference | Global LPIPS ↓ | Motion LPIPS ↓ |','|---|---:|---:|']
        for split in ('train','val'):
            for key in ('raw_copy','vq_copy','gt_reconstruction'):
                m=means([r[key] for r in entries if r['split']==split],['global_lpips','motion_lpips'])
                result['codec'][split+'_'+key]=m
                lines.append(f"| {split} / {key} | {m['global_lpips']:.5f} | {m['motion_lpips']:.5f} |")
    if (root/'interventions/RESULT.json').exists():
        data=read(root/'interventions/RESULT.json')['results'];result['interventions']=data
        lines += ['','## 条件是否影响输出','','| 干预 | 相对正常条件改变 token / 4096 |','|---|---:|']
        for name in ('repeat_last','reverse','gate_off'):
            n=sum(x['changed_tokens'] for x in data[name+'_vs_normal'])
            lines.append(f'| {name} | {n} |')
        lines += ['','干预改变输出表示条件有影响；不等于条件被正确用于预测。两条轨迹不能代表全部场景。']
    if (root/'overfit/RESULT.json').exists():
        p=root/'overfit';result['overfit']=dict(result=read(p/'RESULT.json'))
        lines += ['','## 训练子集与独立验证','','| 集合 / 时点 | TF global CE ↓ | TF motion CE ↓ | 生成 motion LPIPS ↓ | 与输入 token 一致率 |','|---|---:|---:|---:|---:|']
        for split in ('train','val'):
            for phase in ('before','after'):
                tf=means(read(p/f'teacher_{phase}.json')[split],['global_ce','motion_ce','token_accuracy','motion_token_accuracy'])
                if split=='val' and phase=='before':
                    wanted={r['sample_id'] for r in cfg['overfit_val_rows']}
                    gen=[r for r in records(Path(cfg['prior'])/'B-SEQ/val/metrics.jsonl') if r['sample_id'] in wanted]
                    audit=None
                else:
                    dest=p/f'{phase}_{split}';gen=records(dest/'metrics.jsonl');audit=means(read(dest/'token_audit.json'),['source_agreement','target_agreement','source_target_agreement'])
                met=means(gen,['motion_lpips','global_lpips','background_lpips'])
                result['overfit'][split+'_'+phase]=dict(teacher=tf,generation=met,tokens=audit)
                agreement=f"{audit['source_agreement']:.3%}" if audit else '见原对比'
                lines.append(f"| {split} / {phase} | {tf['global_ce']:.5f} | {tf['motion_ce']:.5f} | {met['motion_lpips']:.5f} | {agreement} |")
        lines += ['','过拟合结果只诊断可学习性；没有在 dev 上选择窗口、checkpoint 或参数。','',
            '若 TF 改善而自由生成仍复制，优先查条件使用与 rollout；若训练生成改善但 val 无改善，优先查覆盖与泛化；若门控干预几乎无影响，优先改方法接入。']
    write(root/'RESULTS.json',result);(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # A local HTML review includes every diagnostic scene, without cherry-picking.
    sections=['<!doctype html><meta charset="utf-8"><title>Dominoes diagnostics</title>',
              '<style>body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #aaa;padding:6px}img{width:230px}</style>',
              '<h1>Dominoes 归因排查：全部固定样本</h1>']
    if (root/'overfit/RESULT.json').exists():
        sections.append('<h2>训练轨迹：输入 / GT / VQ GT / VQ copy / 训练前 / 训练后</h2><table>')
        for row in cfg['train_rows']:
            for h in (1,2):
                paths=[Path(cfg['data'])/row['history_rgb'][-1],Path(cfg['data'])/row['target_rgb'][h-1],
                    root/'codec'/row['sample_id']/f'vq_target_{h}.png',root/'codec'/row['sample_id']/'vq_source.png',
                    root/'overfit/before_train'/row['sample_id']/f'future_{h}.png',root/'overfit/after_train'/row['sample_id']/f'future_{h}.png']
                sections.append('<tr><th>'+html.escape(row['sample_id'])+f' h{h}</th>'+''.join(
                    '<td><img src="'+html.escape(os.path.relpath(p,root),quote=True)+'"></td>' for p in paths)+'</tr>')
        sections.append('</table>')
    if (root/'interventions/RESULT.json').exists():
        sections.append('<h2>验证轨迹：GT / B-SEQ / repeat_last / reverse / G-DYN / gate_off</h2><table>')
        for row in cfg['intervention_rows']:
            for h in (1,2):
                paths=[Path(cfg['data'])/row['target_rgb'][h-1],Path(cfg['prior'])/'B-SEQ/val'/row['sample_id']/f'future_{h}.png',
                    root/'interventions/B-SEQ_repeat_last'/row['sample_id']/f'future_{h}.png',
                    root/'interventions/B-SEQ_reverse'/row['sample_id']/f'future_{h}.png',
                    Path(cfg['prior'])/'G-DYN/val'/row['sample_id']/f'future_{h}.png',
                    root/'interventions/G-DYN_gate_off'/row['sample_id']/f'future_{h}.png']
                sections.append('<tr><th>'+html.escape(row['sample_id'])+f' h{h}</th>'+''.join(
                    '<td><img src="'+html.escape(os.path.relpath(p,root),quote=True)+'"></td>' for p in paths)+'</tr>')
        sections.append('</table>')
    (root/'comparison.html').write_text('\n'.join(sections))
    (root/'NEXT_STEPS.md').write_text('# 结束后安排\n\n读取 REPORT.md、RESULTS.json 和 comparison.html，按以下顺序归因：\n\n'
        '1. 对照 GT VQ 重建和 VQ source-copy，分离编解码与运动误差。\n'
        '2. 检查历史干预、gate 开关的 token 变化及 teacher-forcing CE。\n'
        '3. 检查八轨迹训练生成是否改善，再对照独立 val；不要把 CE 下降等同于运动预测改善。\n'
        '4. 根据证据选择下一项单因素修正。本任务不自动扩大数据、不调参搜索、不启动 GRPO。\n')


def worker(root, stage):
    root=Path(root);out=root/stage;cfg=read(root/'config.json')
    torch.set_num_threads(4 if stage!='codec' else 2)
    try:
        # Fail closed if reference data/checkpoints changed after freezing the protocol.
        for name,expected in cfg['input_hashes'].items():
            if sha256(Path(name)) != expected: raise ValueError('Changed input: '+name)
        event(out,'starting',status='running')
        {'codec':codec,'interventions':interventions,'overfit':overfit}[stage](cfg,out)
        event(out,'finished',status='completed')
    except BaseException as e:
        event(out,'failed',status='failed',error=repr(e));traceback.print_exc();raise


def controller(root):
    root=Path(root);status=read(root/'RUN_STATUS.json')
    status.update(controller_pid=os.getpid(),controller_session=os.getsid(0),status='running')
    write(root/'RUN_STATUS.json',status)
    def start(stage):
        env=os.environ.copy();gpu=None;resource=None
        if stage!='codec':
            choice=select_gpu(snapshot())
            if choice is None:
                status['jobs'][stage]=dict(status='resource_unavailable',at=now())
                write(root/'RUN_STATUS.json',status);return None
            gpu,resource=choice
            env.update(CUDA_VISIBLE_DEVICES=resource['uuid'],DOMINO_GPU_MEMORY_LIMIT_MIB='30000')
        else:env['CUDA_VISIBLE_DEVICES']=''
        dest=root/stage;dest.mkdir()
        command=[sys.executable,'-m','domino_pilot.diagnose','--worker',stage,'--root',str(root)]
        with (dest/'run.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
        status['jobs'][stage]=dict(status='running',pid=child.pid,session=child.pid,gpu=gpu,
            resource=resource,started=now(),log=str(dest/'run.log'),output=str(dest),command=command)
        write(root/'RUN_STATUS.json',status);return child

    def finish(stage,child):
        code=child.wait()  # background controller blocks on child exit; no polling/sleep
        dest=root/stage
        success=code==0 and (dest/'RESULT.json').exists() and read(dest/'RESULT.json')['completed']
        status['jobs'][stage].update(status='completed' if success else 'failed',exit_code=code,finished=now())
        write(root/'RUN_STATUS.json',status);collect(root)
        return success

    try:
        # CPU reconstruction and fixed-checkpoint GPU interventions are independent.
        cpu=start('codec');effects=start('interventions')
        cpu_ok=finish('codec',cpu)
        effects_ok=finish('interventions',effects) if effects is not None else False
        if not cpu_ok or not effects_ok:
            status.update(status='resource_unavailable' if cpu_ok and effects is None else 'failed',finished=now())
            write(root/'RUN_STATUS.json',status);return
        training=start('overfit')
        if training is None:
            status.update(status='resource_unavailable',blocked_stage='overfit',finished=now())
            write(root/'RUN_STATUS.json',status);return
        if not finish('overfit',training):
            status.update(status='failed',blocked_stage='overfit',finished=now())
            write(root/'RUN_STATUS.json',status);return
        status.update(status='completed',finished=now(),report=str(root/'REPORT.md'))
        write(root/'RUN_STATUS.json',status)
    except BaseException as e:
        status.update(status='controller_failed',error=repr(e),finished=now())
        write(root/'RUN_STATUS.json',status);traceback.print_exc();raise


def launch(prior, root):
    repo=Path.cwd().resolve();prior=Path(prior).resolve();root=Path(root).resolve()
    cfg=read(prior/'G-DYN/config.json');rows=records(Path(cfg['data'])/'manifest.jsonl')
    if read(prior/'RUN_STATUS.json')['status']!='completed':raise ValueError('Reference run incomplete')
    root.mkdir(parents=True,exist_ok=False)
    mask_cfg=read(Path(cfg['data'])/'motion_mask_v1.json');densities={}
    for row in rows:
        if row['split']!='train':continue
        source=Image.open(Path(cfg['data'])/row['history_rgb'][-1]).convert('RGB')
        densities[row['sample_id']]=float(np.mean([motion_mask(source,
            Image.open(Path(cfg['data'])/p).convert('RGB'),mask_cfg)[1]['density'] for p in row['target_rgb']]))
    train=select_training(rows,densities);val=[r for r in rows if r['split']=='val']
    cfg.update(prior=str(prior),train_rows=train,val_rows=val,intervention_rows=val[:2],overfit_val_rows=val[:2],
        bseq_checkpoint=read(prior/'B-SEQ/selected_checkpoint.json')['path'],
        gdyn_checkpoint=read(prior/'G-DYN/selected_checkpoint.json')['path'],overfit_steps=256,
        selection='8 train scenes by seeded hash; maximum train-only motion window per scene; 2 quiet controls; val manifest order',
        scope='Attribution diagnostic; no dev generation, no physical-law claim, no search',
        gpu_policy=dict(min_free_mib=34096,max_utilization=70,allocator_cap_mib=30000))
    watched=[Path(cfg['data'])/'manifest.jsonl',Path(cfg['data'])/'motion_mask_v1.json',
        Path(cfg['bseq_checkpoint'])/'adapter_model.safetensors',Path(cfg['gdyn_checkpoint'])/'adapter_model.safetensors',
        Path(cfg['gdyn_checkpoint'])/'dynamics.pt']
    # Verify all used staged files once now; workers recheck small protocol/checkpoint hashes.
    hashes=read(Path(cfg['data'])/'file_hashes.json')
    used={p for row in train+val for key in ('history_rgb','target_rgb','history_vq','target_vq') for p in row[key]}
    for p in used:
        if sha256(Path(cfg['data'])/p)!=hashes[p]:raise ValueError('Changed data file: '+p)
    cfg['input_hashes']={str(p):sha256(p) for p in watched}
    write(root/'config.json',cfg);write(root/'selection.json',dict(train_rows=train,
        train_motion_densities={r['sample_id']:densities[r['sample_id']] for r in train},
        intervention_ids=[r['sample_id'] for r in val[:2]],checked_files=len(used)))
    (root/'code').mkdir()
    for package in ('domino_pilot','future_frame','domino','domino_action_free'):
        shutil.copytree(repo/'src'/package,root/'code'/package,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(repo/'src/image_tokenizer.py',root/'code/image_tokenizer.py')
    write(root/'code_hashes.json',{str(p.relative_to(root/'code')):sha256(p) for p in (root/'code').rglob('*.py')})
    write(root/'RUN_STATUS.json',dict(status='launching',created=now(),prior=str(prior),config=str(root/'config.json'),
        code_snapshot=str(root/'code'),jobs={s:dict(status='queued') for s in ('codec','interventions','overfit')},
        no_other_processes_stopped=True,grpo_started=False,dev_evaluation_started=False))
    collect(root)
    env=os.environ.copy();env.update(PYTHONPATH=str(root/'code')+':/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon',
        OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',PYTHONUNBUFFERED='1')
    with (root/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','domino_pilot.diagnose','--controller','--root',str(root)],
            env=env,cwd=repo,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(root=str(root),controller_pid=child.pid,session=child.pid)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prior')
    p.add_argument('--controller',action='store_true');p.add_argument('--worker',choices=['codec','interventions','overfit'])
    args=p.parse_args()
    if args.controller:controller(args.root)
    elif args.worker:worker(args.root,args.worker)
    else:
        if not args.prior:p.error('--prior required for launch')
        launch(args.prior,args.root)


if __name__=='__main__':main()
