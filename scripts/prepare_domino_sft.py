#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from domino.data import prepare

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--annotations', help='Optional evidenced transition annotations JSONL')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    print(json.dumps(prepare(a.data_root, a.output_dir, a.seed, a.annotations), indent=2))
