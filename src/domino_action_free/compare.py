"""Pair all declared seeds, preserve failures, and blind 100-run reviews when available."""
import argparse
import base64
from collections import defaultdict
import io
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
from domino.data import read_jsonl,write_json
from .evaluate import paired_bootstrap


def aggregate_seeds(rows,keys):
    groups=defaultdict(list)
    for r in rows:
        if r['decode']=='sampling':groups[r['run_id']].append(r)
    result=[]
    for run,records in groups.items():
        seeds=[r['seed'] for r in records]
        if sorted(seeds)!=[42,43,44,45]:raise ValueError('All four fixed seeds required; no best-seed selection')
        r={'run_id':run}
        for key in keys:
            values=[x.get(key) for x in records]
            r[key]=float(np.mean(values)) if all(v is not None for v in values) else None
        result.append(r)
    return result


def image_uri(path):
    with Image.open(path) as im:
        im=im.convert('RGB');im.thumbnail((320,320));buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=85)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()


def blind_review(manifest,methods,out,root,seed=42):
    """methods maps B0/B1/M1 to per-sample rows, retaining failed decodes as text."""
    rows=read_jsonl(manifest);byrun={r['run_id']:r for r in rows}
    if len(byrun)<100:raise ValueError('100 distinct runs required; do not pad/repeat successful cases')
    rng=random.Random(seed);runs=sorted(byrun);rng.shuffle(runs);runs=runs[:100]
    lookup={m:{r['run_id']:r for r in records if r['decode']=='sampling' and r['seed']==42} for m,records in methods.items()}
    if any(not set(runs).issubset(table) for table in lookup.values()):raise ValueError('Missing fixed review runs; do not select successes')
    mapping=[];parts=['<!doctype html><meta charset="utf-8"><title>Blinded Dominoes review</title><style>body{font:15px system-ui}img{width:19%}article{border:1px solid #aaa;padding:12px;margin:12px}textarea{width:95%}</style><h1>Blind review, seed 42 predeclared</h1><button onclick="save()">Export review</button>']
    for run in runs:
        row=byrun[run];names=['B0','B1','M1','source_copy'];rng.shuffle(names)
        mapping.append({'run_id':run,'anonymous_order':names})
        parts.append(f'<article data-run="{run}"><h2>{run}</h2><p>Source / target followed by anonymous A–D</p><img src="{image_uri(root/row["image_from"])}"><img src="{image_uri(root/row["image_to"])}"><div>')
        for i,name in enumerate(names):
            path=root/row['image_from'] if name=='source_copy' else Path(lookup[name][run]['image_path'])
            parts.append(f'<span>{chr(65+i)} '+(f'<img src="{image_uri(path)}">' if path.exists() else 'DECODE FAILED')+'</span>')
        parts.append('</div><p>Rate scene integrity, ball/domino retention, motion/direction, source copying, target similarity, new objects/artifacts.</p><textarea placeholder="Reviewer and A–D scores; no true method names"></textarea></article>')
    parts.append('<script>function save(){let r=[...document.querySelectorAll("article")].map(a=>({run_id:a.dataset.run,review:a.querySelector("textarea").value}));let a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(r,null,2)],{type:"application/json"}));a.download="human_scores.json";a.click()}</script>')
    (out/'blinded_review.html').write_text('\n'.join(parts));write_json(out/'anonymous_mapping.json',mapping)


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True);p.add_argument('--motion',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    keys=['motion_lpips','motion_ssim','global_lpips','global_ssim','background_lpips','valid_image_rate','blank_corrupt_rate','source_copy_rate']
    b=read_jsonl(Path(a.baseline)/'per_sample_metrics.jsonl');m=read_jsonl(Path(a.motion)/'per_sample_metrics.jsonl')
    def identity(rows):return {(x['run_id'],x['transition_id'],x['decode'],x['seed'],x['generation_seed']) for x in rows}
    if identity(b)!=identity(m):raise ValueError('Generation protocols/samples differ')
    left,right=aggregate_seeds(b,keys),aggregate_seeds(m,keys)
    write_json(out/'paired_bootstrap.json',{k:paired_bootstrap(left,right,k) for k in keys})
    write_json(out/'aggregate_metrics.json',{'B1':left,'M1':right,'training_seeds':1,'generation_seeds_per_sample':4,
        'primary_endpoints':['motion_lpips','motion_ssim'],'paper_test_used':False,'automatic_success_claim':False})


if __name__=='__main__':main()
