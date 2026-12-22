"""CPU-only review of saved images; foreground metrics use fixed GT masks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
try:
    from skimage.metrics import structural_similarity
except ImportError:
    from ssim_compat import structural_similarity
import torch
from torch.nn import functional as F

from domino_action_free.evaluate import load_local_lpips
from .train import write


def rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), np.float32)/255


def metrics(pred, target, source, foreground, perceptual):
    error = ((pred-target)**2).mean(-1)
    _, ssim = structural_similarity(pred, target, data_range=1., channel_axis=2, full=True)
    result = dict(source_copy_mae=float(np.abs(pred-source).mean()),
                  image_std=float(pred.std()), foreground_pixels=int(foreground.sum()))
    if perceptual is not None:
        with torch.inference_mode():
            a, b = [torch.from_numpy(x.copy()).permute(2, 0, 1)[None]*2-1 for x in (pred, target)]
            lp = perceptual(a, b)
    for name, mask in [('global', np.ones_like(foreground)), ('foreground', foreground), ('background', ~foreground)]:
        result[name+'_psnr'] = float(-10*np.log10(max(float(error[mask].mean()), 1e-10))) if mask.any() else None
        result[name+'_ssim'] = float(ssim.mean(-1)[mask].mean()) if mask.any() else None
        result[name+'_lpips'] = None
        if perceptual is not None and mask.any():
            weights = F.interpolate(torch.from_numpy(mask.astype(np.float32))[None, None], size=lp.shape[-2:], mode='area')
            result[name+'_lpips'] = float((lp*weights).sum()/weights.sum())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    a = p.parse_args()
    root = Path(a.run)
    out = root/'generation_review'
    out.mkdir(exist_ok=True)
    cfg = json.loads((root/'B-SEQ/config.json').read_text())
    data = Path(cfg['data'])
    scene = json.loads((root/'B-SEQ/decode.json').read_text())['scene_id']
    row = next(json.loads(s) for s in (data/'manifest.jsonl').read_text().splitlines() if json.loads(s)['scene_id'] == scene)
    source = rgb(data/row['history_rgb'][-1])
    targets = [rgb(data/f) for f in row['target_rgb']]
    foreground = []
    for frame in row['frames'][3:]:
        with Image.open(data/'scenes'/scene/f'{frame:02d}_mask.png') as mask:
            foreground.append(np.asarray(mask.resize((512, 512), Image.Resampling.NEAREST)) > 0)
    groups = [(g, root/g) for g in ('B-SEQ', 'P-BASE', 'P-PHYS')]
    for name in ('P-BASE_without_prefix', 'B-SEQ_with_P-BASE_prefix'):
        directory = out/'prefix_ablation'/name
        if (directory/'decode.json').exists():
            groups.append((name, directory))
    perceptual = load_local_lpips()
    records = []
    predictions = {}
    for group, path in groups+[('Source-copy', None)]:
        predictions[group] = []
        for i in range(2):
            pred = rgb(path/f'future_{i+1}.png') if path is not None else source
            predictions[group].append(pred)
            value = metrics(pred, targets[i], source, foreground[i], perceptual)
            value.update(group=group, future_index=i+1, frame=row['frames'][3+i], scene_id=scene)
            if path is not None:
                codes = torch.load(path/f'future_{i+1}_tokens.pt', weights_only=True).flatten()
                _, counts = codes.unique(return_counts=True)
                probs = counts.float()/len(codes)
                value.update(unique_vq_codes=len(counts), vq_entropy_bits=float(-(probs*probs.log2()).sum()))
            records.append(value)
    means = {}
    for group in predictions:
        selected = [r for r in records if r['group'] == group]
        means[group] = {key: float(np.mean([r[key] for r in selected])) for key in selected[0]
                       if key not in ('group', 'scene_id', 'frame', 'future_index') and selected[0][key] is not None}
    write(out/'image_metrics.json', dict(scene_id=scene, independent_scenes=1, frames_per_group=2,
        protocol='Full 512x512 image, no Dominoes crop; GT instance mask union for foreground, complement for background. Spatial LPIPS area-weighted; coarse regions include receptive-field context.',
        limits='Diagnostic only: no object detector/count, no physics-consistency proof, no bootstrap with one scene.',
        rows=records, means=means))
    display = [('GT', targets)] + [(g, predictions[g]) for g, _ in groups]
    fig, axes = plt.subplots(len(display)+1, 2, figsize=(9, 4.2*(len(display)+1)))
    axes[0, 0].imshow(source); axes[0, 0].set_title(f"Scene {scene}: last observed frame {row['frames'][2]}")
    axes[0, 1].imshow(foreground[0], cmap='gray'); axes[0, 1].set_title('GT foreground mask, first future frame')
    for j, (group, imgs) in enumerate(display, 1):
        for i, im in enumerate(imgs):
            axes[j, i].imshow(im)
            axes[j, i].set_title(f"{group}: future +{i+1} / frame {row['frames'][3+i]}")
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=120)
    plt.close(fig)
    headers = ['group', 'global_psnr', 'foreground_psnr', 'background_psnr', 'global_lpips', 'foreground_lpips']
    rows = ''.join('<tr>'+''.join(f'<td>{g if k == "group" else str(round(m[k],4)) if k in m else "NA"}</td>' for k in headers)+'</tr>' for g,m in means.items())
    (out/'comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>Future-frame smoke review</title>'
        '<style>body{font-family:sans-serif;max-width:1200px;margin:auto}td,th{padding:8px;border:1px solid #ddd}img{max-width:100%}</style>'
        '<h1>Scene 3017: saved predictions and prefix diagnostics</h1><p>One validation scene; engineering review, not method efficacy evidence.</p>'
        '<table><tr>'+''.join('<th>'+k+'</th>' for k in headers)+'</tr>'+rows+'</table><img src="comparison.png">')
    print(json.dumps(means, indent=2), flush=True)


if __name__ == '__main__':
    main()
