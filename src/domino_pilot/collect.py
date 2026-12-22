"""Collect paired scene-level dev metrics and an explicit next-stage decision."""
import argparse
import html
import json
from pathlib import Path

import numpy as np
from domino.data import read_jsonl
from future_frame.train import write,now

GROUPS=('B-SEQ','G-BASE','G-DYN')
KEYS=('global_psnr','global_ssim','global_lpips','motion_psnr','motion_ssim','motion_lpips',
      'background_lpips','valid_image_rate','blank_corrupt_rate','source_copy_rate','collapse_screen_failed')


def aggregate(rows,copy=False):
    result={}
    for scene in sorted({r['scene_id'] for r in rows}):
        subset=[r for r in rows if r['scene_id']==scene]
        entry={'native_split':subset[0]['native_split']}
        for key in KEYS:
            values=[(r['source_copy_metrics'] if copy else r).get(key) for r in subset]
            values=[float(x) for x in values if x is not None]
            entry[key]=float(np.mean(values)) if values else None
        result[scene]=entry
    return result


def paired(left,right,key,seed=42):
    if set(left)!=set(right):raise ValueError('Pairing mismatch')
    ids=[s for s in left if left[s].get(key) is not None and right[s].get(key) is not None]
    if len(ids)<2:return dict(n=len(ids),mean=None,ci95=None)
    delta=np.array([right[s][key]-left[s][key] for s in ids])
    rng=np.random.default_rng(seed);samples=np.zeros(2000)
    for split in sorted({left[s]['native_split'] for s in ids}):
        indices=np.array([i for i,s in enumerate(ids) if left[s]['native_split']==split])
        samples+=rng.choice(delta[indices],size=(2000,len(indices)),replace=True).sum(1)/len(ids)
    return dict(n=len(ids),mean=float(delta.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
                unit='scene; two horizons averaged before resampling; stratified ID/OOD',training_seeds=1)


def collect(root):
    root=Path(root);statuses={g:json.loads((root/g/'STATUS.json').read_text()) if (root/g/'STATUS.json').exists() else {'status':'not_started'} for g in GROUPS}
    available={g:read_jsonl(root/g/'dev/metrics.jsonl') for g in GROUPS if (root/g/'dev/summary.json').exists()}
    result=dict(created=now(),statuses=statuses,complete=all(g in available for g in GROUPS),physics_claim_allowed=False,
        limits='32 training scenes; 16 previously used development scenes; one training seed. RGB latent consistency is not verified physical-law consistency.')
    if not result['complete']:
        result['decision']='INCOMPLETE_OR_GENERATION_GATE_FAILED'
        write(root/'PAIRED_RESULTS.json',result)
        next_steps='先查看失败组 STATUS.json 和 train.log 最后 40 行。保留全部 checkpoint；定位失败后只重跑必要阶段，不自动扩大数据或重复已完成评估。若为画面坍塌，先修正门控和条件学习，不能直接进入 GRPO。'
        (root/'REPORT.md').write_text('# Dominoes 配对 pilot\n\n三组完整开发评估尚未全部通过，不能报告完整配对优劣。\n\n'+json.dumps(statuses,indent=2,ensure_ascii=False)+'\n')
    else:
        configs={g:json.loads((root/g/'config.json').read_text()) for g in GROUPS}
        inputs={g:json.loads((root/g/'input_hashes.json').read_text()) for g in GROUPS}
        init={g:json.loads((root/g/'initialization.json').read_text()) for g in GROUPS}
        if len({json.dumps(x,sort_keys=True) for x in inputs.values()})!=1:raise ValueError('Shared input audit failed')
        if len({x['adapter_tensor_sha256'] for x in init.values()})!=1:raise ValueError('Different B1 initialization')
        if init['G-BASE']['method_tensor_sha256']!=init['G-DYN']['method_tensor_sha256']:raise ValueError('Different method initialization')
        shared=lambda c:{k:v for k,v in c.items() if k not in ('group','aux_weight')}
        if shared(configs['G-BASE'])!=shared(configs['G-DYN']):raise ValueError('Method configurations differ beyond objective')
        scenes={g:aggregate(rows) for g,rows in available.items()};scenes['SOURCE-COPY']=aggregate(available['B-SEQ'],copy=True)
        for g,rows in available.items():
            if len(rows)!=32 or len({(r['scene_id'],r['horizon']) for r in rows})!=32:raise ValueError('Incomplete/duplicate dev frames')
        means={g:{k:float(np.mean([r[k] for r in ss.values() if r.get(k) is not None]))
                  if any(r.get(k) is not None for r in ss.values()) else None for k in KEYS} for g,ss in scenes.items()}
        pairs={name:{k:paired(scenes[left],scenes[right],k) for k in KEYS}
               for name,left,right in [('G-DYN_minus_B-SEQ','B-SEQ','G-DYN'),('G-DYN_minus_G-BASE','G-BASE','G-DYN'),
                                       ('G-DYN_minus_SOURCE-COPY','SOURCE-COPY','G-DYN')]}
        main=pairs['G-DYN_minus_B-SEQ'];mechanism=pairs['G-DYN_minus_G-BASE']
        improving=lambda r:r['ci95'] is not None and r['ci95'][1]<0
        checks=dict(motion_lpips_improves_baseline=improving(main['motion_lpips']),
                    motion_lpips_improves_ablation=improving(mechanism['motion_lpips']),
                    motion_lpips_improves_copy=improving(pairs['G-DYN_minus_SOURCE-COPY']['motion_lpips']),
                    background_within_provisional_margin=main['background_lpips']['ci95'] is not None and main['background_lpips']['ci95'][1]<=.02,
                    no_invalid_blank_or_collapse=all(means['G-DYN'][k]==0 for k in ('blank_corrupt_rate','collapse_screen_failed')) and means['G-DYN']['valid_image_rate']==1)
        passed=all(checks.values());result.update(means=means,paired_bootstrap=pairs,checks=checks,
            decision='PROMISING_PILOT_REQUIRES_VISUAL_REVIEW' if passed else 'NOT_YET_IMPROVED',
            margins='Background LPIPS +0.02 is a preregistered engineering tolerance, not a validated scientific noninferiority margin.',
            input_pairing_verified=True,selected_checkpoints={g:statuses[g].get('checkpoint') for g in GROUPS})
        write(root/'PAIRED_RESULTS.json',result)
        lines=['# Dominoes 配对 pilot','',f"结果：{result['decision']}。",'',
            '| 组别 | Global LPIPS ↓ | Motion LPIPS ↓ | Motion SSIM ↑ | Background LPIPS ↓ | Collapse screen |',
            '|---|---:|---:|---:|---:|---:|']
        def fmt(v):return 'NA' if v is None else f'{v:.4f}'
        for g,m in means.items():lines.append('| '+g+' | '+' | '.join(fmt(m[k]) for k in ('global_lpips','motion_lpips','motion_ssim','background_lpips','collapse_screen_failed'))+' |')
        lines+=['','差值为右侧方法减参考方法，LPIPS 负值更好；按 scene 聚合两个预测时刻，再分层重采样 2000 次。','']
        for name,pair in pairs.items():lines.append(f"- {name}: motion LPIPS {pair['motion_lpips']}")
        lines+=['','这些是开发集、单训练 seed 的初步结果。状态为 RGB 视觉特征，不是经过验证的物理状态；物理一致性尚未证实。',
                '画面边缘保留仅筛查严重退化，不能代替对象存在/身份/运动方向审查。',
                '评价 mask 为固定 RGB 变化代理；三个方法和 source-copy 完全共用。',
                '前景/运动细节不能由低 global loss 或背景占比主导的指标替代。']
        (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
        ranking=sorted(scenes['B-SEQ'],key=lambda s:(scenes['G-DYN'][s]['motion_lpips'] or 0)-(scenes['B-SEQ'][s]['motion_lpips'] or 0))
        selected=list(dict.fromkeys(ranking[:3]+ranking[-3:]))
        parts=['<!doctype html><meta charset="utf-8"><title>Dominoes paired review</title><style>body{font-family:sans-serif}img{width:240px}table{border-collapse:collapse}td{padding:5px}</style>',
               '<h1>Best/worst motion-LPIPS differences: G-DYN minus B-SEQ</h1><p>Development examples, not selected test evidence. Inspect both predicted horizons.</p>']
        for scene in selected:
            parts.append('<h2>'+html.escape(scene)+'</h2><table><tr><th>horizon</th><th>GT</th>'+''.join('<th>'+g+'</th>' for g in GROUPS)+'</tr>')
            for h in (1,2):
                entries={g:next(r for r in available[g] if r['scene_id']==scene and r['horizon']==h) for g in GROUPS}
                # Embed data so the exported HTML remains portable.
                import base64
                def image(path):return '<img src="data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()+'">'
                parts.append('<tr><td>'+str(h)+'</td><td>'+image(entries['B-SEQ']['target_path'])+'</td>'+''.join('<td>'+image(entries[g]['prediction_path'])+'</td>' for g in GROUPS)+'</tr>')
            parts.append('</table>')
        (root/'comparison.html').write_text(''.join(parts))
        next_steps=('1. 审查 comparison.html 的最佳/最差轨迹，确认物体保留、运动方向与时间顺序。\n'
                    '2. 检查 PAIRED_RESULTS.json 的门禁、motion mask 覆盖和按时刻误差；单 seed CI 不代表训练稳定性。\n'
                    '3. 若审查通过，再从相同 B1 初始化扩至 128 条训练轨迹并增加 3 个训练 seed；保留独立最终测试集。\n'
                    '4. 物理规律方法需另行完成 RGB/3D 状态对齐和预测图像状态测量，当前不进入 GRPO。') if passed else (
                    '1. 查看 REPORT.md 与 comparison.html，先区分未学会运动、门控未启用、潜状态误差或画面退化。\n'
                    '2. 若 gate 近零或辅助 loss 不下降，在原训练/验证集上做一个预注册修正；不根据 dev 最差样本选参数。\n'
                    '3. 若 source-copy 更好，先在 8 条训练轨迹验证运动过拟合能力，再考虑扩大到 128 条。\n'
                    '4. 本轮不自动增加训练、不进行超参数搜索或 GRPO。')
    (root/'NEXT_STEPS.md').write_text('# 完成后的下一步\n\n'+next_steps+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();collect(a.run)
