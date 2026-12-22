#!/usr/bin/env python
"""CPU evaluator for physics IDM completions; never runs inference/training."""
import argparse
import json
from pathlib import Path
from domino.data import read_jsonl, write_json
from domino.physics_dataset import load_run
from domino.physics_evaluation import evaluate_completions

p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--predictions',required=True)
p.add_argument('--annotations');p.add_argument('--output',required=True);a=p.parse_args()
output=Path(a.output)
if output.exists():raise SystemExit('Refusing to overwrite metrics')
manifest=Path(a.manifest);samples=[]
for row in read_jsonl(manifest):
    samples.append(load_run(str((manifest.parent/row['sample_file']).resolve()))['samples'][row['sample_index']])
predictions={r['transition_id']:r['prediction'] for r in read_jsonl(a.predictions)}
annotations={r['transition_id']:r for r in read_jsonl(a.annotations)} if a.annotations else {}
result=evaluate_completions(samples,predictions,annotations)
write_json(output,result);print(json.dumps(result,indent=2))
