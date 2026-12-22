#!/usr/bin/env python3
"""Compute exact length histograms by unique prompt/target metadata (no truncation)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from transformers import AutoTokenizer
from domino.data import DominoDataset, write_json

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data_root',required=True)
    p.add_argument('--data_path',required=True)
    p.add_argument('--tokenizer_path',required=True)
    p.add_argument('--output_path',required=True)
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(a.tokenizer_path)
    report={}
    for mode,h,n in [('fdm',1,1),('fdm',2,1),('fdm',2,2),('fdm',3,2),('fdm',3,4),('idm',1,1)]:
        key=f'{mode}_history{h}_horizon{n}';report[key]={}
        for split in ('train','val','test'):
            ds=DominoDataset(a.data_root,a.data_path,tok,mode,split,h,n)
            cache={};lengths=Counter()
            for i,w in enumerate(ds.windows):
                c=w[h-1]
                k=json.dumps([c['condition'],c['physical_context'],c['label']],sort_keys=True)
                if k not in cache:
                    cache[k]=len(ds[i]['input_ids'])
                lengths[cache[k]]+=1
            report[key][split]={'samples':len(ds),'sequence_length_histogram':dict(lengths),
                               'min':min(lengths),'max':max(lengths),'truncated_fraction':0}
    write_json(a.output_path,report)
