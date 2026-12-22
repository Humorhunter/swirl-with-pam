#!/usr/bin/env python
"""Post-build reproducibility and artifact verification. No human review is inferred."""
import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path
import re
import subprocess
import time
import os
from PIL import Image
from domino.data import read_jsonl, sha256, write_json
from domino.physics_contract import canonical, check_splits, fdm_condition, metrics, schema, validate
from domino.physics_extract import extract
from domino.physics_pipeline import Archives, load_state

p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--data-root',required=True);p.add_argument('--wait',action='store_true')
a=p.parse_args();out=Path(a.output_dir);root=Path(a.data_root)
while a.wait and not (out/'COMPLETE.json').exists():
    status=json.loads((out/'status.json').read_text())
    try:os.kill(status['pid'],0)
    except ProcessLookupError:raise SystemExit('Build process ended without COMPLETE.json; inspect pipeline.log and resume')
    time.sleep(10)
if not (out/'COMPLETE.json').exists():raise SystemExit('Build not complete')
if (out/'verification.json').exists():raise SystemExit('Verification already exists; preserve it')
cfg={k:v['value'] for k,v in json.loads((out/'thresholds_v1.json').read_text())['thresholds'].items()}
rows=read_jsonl(root/'transitions/count/transitions.jsonl');splits=check_splits(rows)
assert splits==json.loads((out/'splits.json').read_text())
by_id={r['transition_id']:r for r in rows}
archives=Archives(root,out);archives.build()
review=json.loads((out/'review_manifest.json').read_text());matches=0;errors=[]
for item in review['samples']:
    run=item['run_id'];record=json.loads((out/'runs'/f'{run}.json').read_text())
    s,hashes,error=load_state(archives,run,cfg)
    assert hashes==record['input_hashes']
    old=next(x for x in record['samples'] if x['transition_id']==item['transition_id'])
    new=extract(by_id[old['transition_id']],s,cfg,error)
    history=[r for r in rows if r['run_id']==run and r['frame_from']<=old['frame_from']]
    new['input']['history_images']=[r['image_from'] for r in sorted(history,key=lambda x:x['frame_from'])[-3:]]
    validate(new);fdm_condition(new)
    if canonical(new)==canonical(old):matches+=1
    else:errors.append(old['transition_id'])
    print('reproduced',matches,'/',len(review['samples']),flush=True)
html=(out/'review_120.html').read_text();images=re.findall(r'src="data:image/jpeg;base64,([^"]+)"',html)
assert len(review['samples'])>=100 and len(images)==2*len(review['samples'])
assert not re.search(r'(?:src|href)="https?://',html)
for image in images:
    with Image.open(io.BytesIO(base64.b64decode(image))) as im:im.verify()
metrics_by_split={}
for split,part in [('train','train_high_confidence'),('val','val_high_confidence'),('id_test','test_id'),('ood_test','test_ood')]:
    records=read_jsonl(out/'datasets'/f'physics_{part}.jsonl')
    assert all(r['split']==split for r in records)
    metrics_by_split[split]=metrics([{'run_id':r['run_id'],'reference':{'event':r['target']['event']},'prediction':None} for r in records])
write_json(out/'metrics_by_split.json',metrics_by_split)
assert json.loads((out/'schema.json').read_text())==schema()
result={'reproduced_samples':matches,'compared_samples':len(review['samples']),'mismatches':errors,
        'input_member_sha256_verified':True,'trajectory_splits_verified':True,'self_contained_html_images_verified':len(images),
        'human_review_completed':False,'gate_passed':False,
        'reproducibility_scope':'All review samples from distinct trajectories, regenerated from raw archives; per-run content hashes checked. Full dataset deterministic construction tested by analytic fixtures; this is not a full 70,232-sample second extraction.',
        'source_transition_sha256':sha256(root/'transitions/count/transitions.jsonl')}
assert not errors
write_json(out/'verification.json',result)
print(canonical(result))
