import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch

from domino.data import sha256, read_jsonl, write_json
from future_frame.data import make_sequence, OFFSET, END


def ordered(runs):
    return sorted(set(runs), key=lambda r: hashlib.sha256(('42:domino-pilot:'+r).encode()).hexdigest())


def prepare(source, old, out):
    source, old, out = Path(source), Path(old), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    chosen = {'train': ordered(r['run_id'] for r in read_jsonl(old/'overfit64.jsonl'))[:32],
              'val': ordered(r['run_id'] for r in read_jsonl(old/'val_fixed.jsonl'))[:8]}
    dev = read_jsonl(old/'dev_eval.jsonl')
    chosen['dev'] = sum([ordered(r['run_id'] for r in dev if r['split'] == s)[:8] for s in ('id_test', 'ood_test')], [])
    if any(set(chosen[a]) & set(chosen[b]) for a,b in [('train','val'),('train','dev'),('val','dev')]):
        raise ValueError('Split overlap')
    groups = defaultdict(list)
    wanted = set(sum(chosen.values(), []))
    for r in read_jsonl(source/'transitions/count/transitions.jsonl'):
        if r['run_id'] in wanted:
            groups[r['run_id']].append(r)
    rows, copies = [], {}
    for split, runs in chosen.items():
        for run in runs:
            edges = sorted(groups[run], key=lambda r: r['step'])
            native = {r['split'] for r in edges}
            allowed = {'id_test','ood_test'} if split == 'dev' else {split}
            if len(edges) != 8 or len(native) != 1 or not native <= allowed:
                raise ValueError('Invalid native run/split')
            if any(a['frame_to'] != b['frame_from'] for a,b in zip(edges, edges[1:])):
                raise ValueError('Broken transition chain')
            frames = [edges[0]['frame_from']] + [r['frame_to'] for r in edges]
            times = np.r_[0., np.cumsum([r['dt_seconds'] for r in edges])].tolist()
            if frames[-1] > 120 or not np.allclose(np.diff(times), .5):
                raise ValueError('Unexpected frame range/timing')
            for start in (range(5) if split == 'train' else [0]):
                ff, tt = frames[start:start+5], times[start:start+5]
                rgb = [f'frames/dominoes/{run}/{f:04d}.png' for f in ff]
                vq = [f'vq_tokens/dominoes/{run}/{f:04d}.pt' for f in ff]
                for p in rgb+vq:
                    copies[p] = (source/p, out/p)
                rows.append(dict(scene_id=run, sample_id=f'{run}_start{start}', split=split,
                    original_split=next(iter(native)), frames=ff, timestamps=tt,
                    history_rgb=rgb[:3], target_rgb=rgb[3:], history_vq=vq[:3], target_vq=vq[3:]))
    def copy(pair):
        src, dst = pair
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return str(dst.relative_to(out)), sha256(dst)
    with ThreadPoolExecutor(max_workers=4) as executor:
        hashes = dict(executor.map(copy, copies.values()))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    shutil.copyfile(old/'motion_mask_v1.json', out/'motion_mask_v1.json')
    write_json(out/'file_hashes.json', hashes)
    write_json(out/'data_audit.json', dict(scenes={k:len(v) for k,v in chosen.items()},
        windows={s:sum(r['split']==s for r in rows) for s in chosen}, scene_ids=chosen,
        manifest_sha256=sha256(out/'manifest.jsonl'), files_sha256=sha256(out/'file_hashes.json'),
        source_manifest_sha256=sha256(source/'transitions/count/transitions.jsonl'),
        frame_protocol='3 history + 2 future; verified native transition chain; 0.5s intervals',
        train_windows='all five starts in first nine frames', evaluation_windows='fixed start 0 for all scenes, no outcome selection',
        splits_disjoint=True, physics_arrays_used=False, action_text_used=False,
        split_limit='B1 already trained on these training runs. Dev scenes reused from earlier Stage1 development, not a pristine paper test.',
        training_scene_membership_shared_with_B1=True))
    print(json.dumps(dict(event='prepared', output=str(out), windows=len(rows), files=len(hashes))), flush=True)


class DominoSequence:
    def __init__(self, root, split, tokenizer):
        self.root, self.tokenizer = Path(root), tokenizer
        all_rows = read_jsonl(self.root/'manifest.jsonl')
        membership = defaultdict(set)
        for r in all_rows:
            membership[r['scene_id']].add(r['split'])
        if any(len(v) != 1 for v in membership.values()):
            raise ValueError('Scene split leakage')
        self.rows = [r for r in all_rows if r['split'] == split]
        if not self.rows:
            raise ValueError('Empty split')
        self.cache = {}

    def tokens(self, paths):
        result = []
        for path in paths:
            if path not in self.cache:
                x = torch.load(self.root/path, map_location='cpu', weights_only=True).long().flatten()
                if x.shape != (1024,) or x.min() < OFFSET or x.max() >= END:
                    raise ValueError('VQ shape/range invalid')
                self.cache[path] = x
            result.append(self.cache[path])
        return torch.stack(result)

    def inputs(self, index):
        row = self.rows[index]
        history = self.tokens(row['history_vq'])
        sample = make_sequence(self.tokenizer, history.tolist(), [], row['timestamps'])
        sample.update(history_codes=history, times=torch.tensor(row['timestamps'])-row['timestamps'][2],
                      scene_id=row['scene_id'], sample_id=row['sample_id'], boi_positions=[sample['prompt_length']-1])
        return sample

    def __getitem__(self, index):
        sample = self.inputs(index)
        row = self.rows[index]
        target = self.tokens(row['target_vq'])
        sample.update(make_sequence(self.tokenizer, sample['history_codes'].tolist(), target.tolist(), row['timestamps']))
        sample.update(target_codes=target, boi_positions=[sample['prompt_length']-1, sample['prompt_length']+1025])
        if len(sample['input_ids']) > 6144:
            raise ValueError('No truncation allowed')
        return sample

    def __len__(self):
        return len(self.rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--old',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();prepare(a.source,a.old,a.out)
