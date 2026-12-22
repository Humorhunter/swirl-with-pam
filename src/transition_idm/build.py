"""Finite CPU build and weak-evidence review; no GRPO or automatic model training."""
import argparse
import base64
import hashlib
import html
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .contract import canonical,completion,history_view,verbalize
from .extract import extract,DEFAULTS
from .evaluate import negatives,compare


def choose(rows,ntrain=32,nval=8):
    membership={};ids=set()
    for row in rows:
        sid=row['scene_id']
        if sid in membership and membership[sid]!=row['split']:raise ValueError('Scene split leakage')
        if row['sample_id'] in ids:raise ValueError('Duplicate sample')
        membership[sid]=row['split'];ids.add(row['sample_id'])
    selected=[]
    for split,count in (('train',ntrain),('val',nval)):
        candidates=sorted((r for r in rows if r['split']==split),key=lambda r:hashlib.sha256(('42:transition:'+r['sample_id']).encode()).hexdigest())
        seen=set()
        for row in candidates:
            if row['scene_id'] in seen:continue
            selected.append(row);seen.add(row['scene_id'])
            if len(seen)==count:break
        if len(seen)!=count:raise ValueError('Insufficient distinct scenes')
    return selected


def picture(frame,entities,index):
    raw=base64.b64encode(Path(frame['path']).read_bytes()).decode();x0,y0,x1,y1=frame['roi_xyxy'];marks=[]
    from PIL import Image
    w,h=Image.open(frame['path']).size
    for e in entities:
        p=e['states'][index]['position']
        if p:
            x,y=x0+p[0]*(x1-x0),y0+p[1]*(y1-y0)
            marks.append(f'<circle cx="{x}" cy="{y}" r="5" fill="none" stroke="cyan" stroke-width="2"/><text x="{x+6}" y="{y}" fill="cyan" font-size="13">{e["id"]}</text>')
    return f'<svg width="240" viewBox="0 0 {w} {h}"><image href="data:image/png;base64,{raw}" width="{w}" height="{h}"/>'+''.join(marks)+'</svg>'


def build(root,out,roi,ntrain=32,nval=8,dataset='unspecified',camera='unknown'):
    root,out=Path(root).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    source=root/'manifest.jsonl';rows=choose([json.loads(s) for s in source.read_text().splitlines()],ntrain,nval)
    entries=[];pages=['<!doctype html><meta charset="utf-8"><style>body{font-family:sans-serif}pre{white-space:pre-wrap}section{border-top:1px solid #aaa;padding:12px}</style><h1>Visual transition evidence — unreviewed weak labels</h1><p>Cyan points are tracked patches, not semantic objects. Unknown tracking does not mean disappearance. No contact/force/pose supervision.</p>'];templates=[]
    for i,row in enumerate(rows):
        row=dict(row,dataset=dataset);record=extract(row,root,roi,camera=camera)
        hist=extract(row,root,roi,history_only=True,camera=camera)
        fullview=history_view(record);histview=history_view(hist)
        if fullview['anchors']!=histview['anchors']:raise ValueError('Future-dependent anchor selection')
        neg=negatives(record);entry={'source':row,'record':record,'target':completion(record),'text':verbalize(record),'negatives':neg}
        entries.append(entry)
        with (out/'transitions.jsonl').open('a') as f:f.write(canonical(entry)+'\n')
        pages.append('<section><h2>'+html.escape(row['sample_id'])+' / '+row['split']+'</h2>')
        pages.extend(picture(frame,record['entities'],j) for j,frame in enumerate(record['frames']))
        pages.append('<pre>'+html.escape(entry['text'])+'</pre><details><summary>Structured target and counter-descriptions</summary><pre>'+html.escape(json.dumps({'target':entry['target'],'negatives':neg},indent=2))+'</pre></details></section>')
        templates.append({'sample_id':row['sample_id'],'reviewed':False,'reviewer':None,'trusted_entity_horizons':[],
            'notes':'Confirm correspondence using displayed images; never approve contact/force from point tracks.'})
        print(json.dumps({'stage':'extract','done':i+1,'total':len(rows),'sample_id':row['sample_id'],'tracks':len(record['entities']),'negative_count':len(neg)}),flush=True)
    (out/'review.html').write_text(''.join(pages));(out/'review_annotations.template.json').write_text(json.dumps(templates,indent=2)+'\n')
    return summarize(root,out,entries,roi,dataset,camera)


def summarize(root,out,entries,roi,dataset,camera):
    root,out=Path(root),Path(out);source=root/'manifest.jsonl'
    stats={}
    for split in ('train','val'):
        rr=[e for e in entries if e['source']['split']==split]
        pairs=[d for e in rr for t in e['target']['tracks'] for d in t['delta']]
        stats[split]={'scenes':len(rr),'tracks':sum(len(e['target']['tracks']) for e in rr),
            'supported_entity_horizons':sum(d is not None for d in pairs),'unknown_entity_horizons':sum(d is None for d in pairs),
            'moving_supported_pairs':sum(bool(d is not None and np.linalg.norm(d)>.003) for d in pairs),
            'counter_description_types':dict(Counter(n['kind'] for e in rr for n in e['negatives'])),
            'scenes_with_counter_descriptions':sum(bool(e['negatives']) for e in rr)}
    result={'completed':True,'created':datetime.now(timezone.utc).isoformat(),'dataset':dataset,'split_statistics':stats,
        'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'extractor':DEFAULTS,
        'roi_xyxy':roi,'camera_assumption':camera,'source_root':str(root),
        'history_only_anchor_check_passed':True,'independently_reviewed':0,'physics_verified':False,
        'learned_idm_evaluated':False,'independent_direction_accuracy':None,'independent_ranking_accuracy':None,
        'grpo_allowed':False,'claim':'CPU visual-patch evidence and interfaces implemented; not learned object dynamics or verified physical consistency.'}
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    (out/'code_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    report=['# 通用 IDM 转移表征首版','','已完成 CPU 提取、历史/未来隔离及候选数据生成；没有启动新 GRPO。',
        '这些是自动图像特征点轨迹，不能冒充骨牌身份、姿态或物理规律真值。未知对应不表示物体消失。',
        '','| 划分 | 场景 | 支持的实体/时刻 | 未知实体/时刻 | 运动支持数 | 可构造对比的场景 |','|---|---:|---:|---:|---:|---:|']
    for split,s in stats.items():report.append(f'| {split} | {s["scenes"]} | {s["supported_entity_horizons"]} | {s["unknown_entity_horizons"]} | {s["moving_supported_pairs"]} | {s["scenes_with_counter_descriptions"]} |')
    report+=['','[图像与轨迹审查](review.html)。训练/验证按轨迹隔离；未打开 dev/test 图像。',
        '','后续：审核轨迹对应，再训练/评价独立 IDM；使用未参与训练的审核参考验证方向、位移、对象对应和错误转移排序。',
        '纯提取器与自己生成的负例的区分不算学习准确率；尚无独立真值，因此 accuracy 返回 null。',
        '下一步扩展为有证据的对象跟踪适配器及姿态字段；RGB/仿真时间对齐问题解决前不导入旧物理标签。']
    (out/'REPORT.md').write_text('\n'.join(report)+'\n');return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--roi',type=int,nargs=4,required=True);p.add_argument('--camera',choices=('static','unknown'),default='unknown')
    p.add_argument('--train-scenes',type=int,default=32);p.add_argument('--val-scenes',type=int,default=8);a=p.parse_args()
    print(json.dumps(build(a.source,a.out,a.roi,a.train_scenes,a.val_scenes,a.dataset,a.camera)),flush=True)


if __name__=='__main__':main()
