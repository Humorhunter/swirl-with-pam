"""Freeze paired manifests, train-only RGB calibration, and verified model hashes."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import yaml
from domino.data import read_jsonl,sha256,write_json,SOURCE,REVISION
from domino.physics_contract import check_splits
from .data import difference,motion_mask,pool_mask,paired_config


def otsu(hist):
    hist=hist.astype(float);p=hist/hist.sum();centers=(np.arange(len(hist))+.5)/len(hist)
    weight=np.cumsum(p);mean=np.cumsum(p*centers)
    score=(mean[-1]*weight-mean)**2/np.maximum(weight*(1-weight),np.finfo(float).eps)
    return float(centers[np.argmax(score)])


def select_rows(rows,cfg):
    splits=check_splits(rows);byrun=defaultdict(list)
    for row in rows:byrun[row['run_id']].append(row)
    rng=random.Random(cfg['seed']);by_split={}
    for split in ('train','val','id_test','ood_test'):
        runs=sorted(r for r,s in splits.items() if s==split);rng.shuffle(runs);by_split[split]=runs
    def choose(runs,count,per_run):
        if len(runs)<count:raise ValueError('Insufficient unique trajectories')
        result=[]
        for i,run in enumerate(runs[:count]):
            group=sorted(byrun[run],key=lambda r:r['frame_from'])
            for j in range(per_run):result.append(group[(i+j*len(group)//per_run)%len(group)])
        return result
    train=choose(by_split['train'],cfg['pilot_runs'],cfg['transitions_per_run'])
    overfit=choose(by_split['train'],64,1)
    return {'train_pilot':train,'overfit64':overfit,'smoke8':overfit[:8],
            'val_fixed':choose(by_split['val'],cfg['val_runs'],1),
            'dev_eval':choose(by_split['id_test'][:cfg['dev_runs']//2]+by_split['ood_test'][:cfg['dev_runs']//2],cfg['dev_runs'],1)},splits


def main():
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--model',required=True)
    p.add_argument('--output',default='outputs/domino_action_free_stage1');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);dest=out/'data'
    if dest.exists():raise ValueError('Preserve existing manifest directory; choose a new output root')
    dest.mkdir();(dest/'masks').mkdir();root=Path(a.data_root)
    b=yaml.safe_load(Path('configs/domino_action_free/stage1_global_ce.yaml').read_text());m=yaml.safe_load(Path('configs/domino_action_free/stage1_motion_ce.yaml').read_text());paired_config(b,m)
    rows=read_jsonl(root/'transitions/count/transitions.jsonl');selected,splits=select_rows(rows,b)
    cfg=json.loads(Path('configs/domino_action_free/motion_mask_v1.json').read_text())
    histogram=np.zeros(256,np.int64);x0,y0,x1,y1=cfg['valid_image_region_xyxy'];audit=[]
    calibration=selected['overfit64'][:cfg['calibration_transitions']]
    for row in calibration:
        with Image.open(root/row['image_from']) as source,Image.open(root/row['image_to']) as target:
            d=difference(source.convert('RGB'),target.convert('RGB'))[y0:y1,x0:x1]
        histogram+=np.histogram(d,bins=256,range=(0,1))[0]
        audit.append({'transition_id':row['transition_id'],'split':row['split'],'p50_p90_p99':np.quantile(d,[.5,.9,.99]).tolist()})
    proposed=otsu(histogram);cfg['threshold']=float(np.clip(proposed,cfg['threshold_min'],cfg['threshold_max']))
    write_json(dest/'motion_mask_v1.json',cfg)
    write_json(dest/'motion_calibration.json',{'split':'train','samples':audit,'histogram':histogram.tolist(),'otsu_raw':proposed,'frozen_threshold':cfg['threshold'],
         'interpretation':'RGB change proxy includes shadows/reflections/antialiasing. Padding excluded; component size/dilation fixed in advance. No claim of true physical motion segmentation.'})
    metadata={r['run_id']:r for r in read_jsonl(root/'metadata/run_feature.jsonl')}
    unique={r['transition_id']:r for group in selected.values() for r in group}
    def materialize(row):
        tid=row['transition_id'];record={k:row[k] for k in ('transition_id','run_id','frame_from','frame_to','split','image_from','image_to')}
        record['vq_from']=f'vq_tokens/dominoes/{row["run_id"]}/{row["frame_from"]:04d}.pt'
        record['vq_to']=f'vq_tokens/dominoes/{row["run_id"]}/{row["frame_to"]:04d}.pt'
        record['sha256']={k:sha256(root/record[k]) for k in ('image_from','image_to','vq_from','vq_to')}
        with Image.open(root/row['image_from']) as source,Image.open(root/row['image_to']) as target:
            mask,stats=motion_mask(source.convert('RGB'),target.convert('RGB'),cfg)
        pixel=f'masks/{tid}.png';tokens=f'masks/{tid}.npy'
        Image.fromarray(mask.astype(np.uint8)*255).save(dest/pixel);np.save(dest/tokens,pool_mask(mask))
        record.update(motion_pixel_mask=pixel,motion_token_mask=tokens,motion=stats,domino_count=metadata[row['run_id']]['domino_count'])
        return tid,record
    with ThreadPoolExecutor(max_workers=8) as executor:records=dict(executor.map(materialize,unique.values()))
    manifests={}
    for name,group in selected.items():
        path=dest/f'{name}.jsonl';path.write_text(''.join(json.dumps(records[r['transition_id']],sort_keys=True)+'\n' for r in group))
        manifests[name]={'sha256':sha256(path),'samples':len(group),'runs':len({r['run_id'] for r in group})}
    # Paper test membership remains the native run split. No paper images are evaluated here.
    write_json(dest/'paper_test_runs.json',{s:sorted(r for r,x in splits.items() if x==s) for s in ('id_test','ood_test')})
    write_json(dest/'manifest_audit.json',{'seed':b['seed'],'sampling':'shuffle whole runs, cap 2 transitions/run in pilot, round-robin temporal positions; 64 distinct overfit runs',
        'source_sha256':sha256(root/'transitions/count/transitions.jsonl'),'manifests':manifests,'paired_manifest_identical':True,
        'mask_anomalies':dict(Counter(r['motion']['anomaly'] or 'normal' for r in records.values())),
        'test_used_for_tuning':False,'physics_arrays_used':False})
    model=Path(a.model);provenance=json.loads((model/'source_provenance.json').read_text())
    if provenance['repository']!=SOURCE or provenance['revision']!=REVISION:raise ValueError('Wrong public initialization')
    hashes={}
    for name,expected in provenance['verified_sha256'].items():
        if name.endswith('.safetensors') or name in ('config.json','tokenizer.json'):
            actual=sha256(model/name)
            if actual!=expected:raise ValueError(f'Model hash mismatch {name}')
            hashes[name]=actual
    write_json(dest/'model_hashes.json',{'source':SOURCE,'revision':REVISION,'files':hashes,'B1_M1_same_initialization':True,'old_overfit_adapter_used':False})
    write_json(out/'checkpoint_index.json',{'B0':{'path':str(model),'source':SOURCE,'revision':REVISION},'B1':None,'M1':None,'pilot_started':False,'paper_test_evaluated':False})
    print(json.dumps({'threshold':cfg['threshold'],'manifests':manifests,'model_hashes_verified':True}),flush=True)


if __name__=='__main__':main()
