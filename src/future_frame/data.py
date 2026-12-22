"""Explicit RGB-only inference interface; annotations are a separate loss input."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

OFFSET, END, FRAME_TOKENS = 256000, 264192, 1024


def make_sequence(tokenizer, history, future, times, frame_tokens=FRAME_TOKENS):
    if len(history) != 3 or len(times) != 5 or len(future) not in (0, 2):
        raise ValueError('Protocol requires 3 historical and 2 requested future frames')
    if not np.all(np.diff(times) > 0):
        raise ValueError('Timestamps must increase')
    specials = [tokenizer.encode(t, add_special_tokens=False) for t in ('<boi>', '<eoi>')]
    if any(len(s) != 1 for s in specials):
        raise ValueError('Image delimiters must each be one token')
    boi, eoi = [s[0] for s in specials]
    ids = [tokenizer.bos_token_id]
    for tokens in history:
        if len(tokens) != frame_tokens:
            raise ValueError('Incorrect frame token count')
        ids += [boi] + list(tokens) + [eoi]
    relative = np.asarray(times) - times[2]
    instruction = ('\nPredict the next two images of the passive scene. '
                   'Historical times (seconds): ' + ','.join(f'{t:.6f}' for t in relative[:3])
                   + '. Future times (seconds): ' + ','.join(f'{t:.6f}' for t in relative[3:]) + '.\n')
    ids += tokenizer.encode(instruction, add_special_tokens=False)
    # Predicted-state embeddings, if used, are inserted here, before all targets.
    prefix_at = len(ids)
    ids += [boi]
    prompt_length = len(ids)
    labels = [-100] * prompt_length
    for i, tokens in enumerate(future):
        if len(tokens) != frame_tokens:
            raise ValueError('Incorrect target frame token count')
        if i:
            ids += [boi]
            labels += [-100]
        ids += list(tokens) + [eoi]
        labels += list(tokens) + [-100]
    return dict(input_ids=torch.tensor(ids), labels=torch.tensor(labels),
                prefix_at=prefix_at, prompt_length=prompt_length)


class SequenceDataset:
    def __init__(self, root, split, tokenizer, max_length=6144):
        self.root, self.tokenizer, self.max_length = Path(root), tokenizer, max_length
        self.rows = [json.loads(s) for s in (self.root/'manifest.jsonl').read_text().splitlines()]
        groups = {}
        for row in self.rows:
            if row['scene_id'] in groups and groups[row['scene_id']] != row['split']:
                raise ValueError('Scene crosses train/validation split')
            groups[row['scene_id']] = row['split']
        self.rows = [r for r in self.rows if r['split'] == split]
        if not self.rows:
            raise ValueError('Empty dataset split')

    def _tokens(self, paths):
        result = []
        for path in paths:
            t = torch.load(self.root/path, map_location='cpu', weights_only=True).long().flatten()
            if len(t) != FRAME_TOKENS or t.min() < OFFSET or t.max() >= END:
                raise ValueError('VQ cache shape/range mismatch')
            result.append(t.tolist())
        return result

    def inputs(self, index):
        """Inference calls this method; never opens future RGB/VQ or annotations."""
        row = self.rows[index]
        result = make_sequence(self.tokenizer, self._tokens(row['history_vq']), [], row['timestamps'])
        images = []
        for path in row['history_rgb']:
            with Image.open(self.root/path) as im:
                images.append(torch.from_numpy(np.array(im.convert('RGB'), copy=True)).permute(2, 0, 1).float()/255)
        result['rgb'] = torch.stack(images)
        result['times'] = torch.tensor(row['timestamps'], dtype=torch.float32) - row['timestamps'][2]
        result['scene_id'] = row['scene_id']
        return result

    def __getitem__(self, index):
        result = self.inputs(index)
        row = self.rows[index]
        sequence = make_sequence(self.tokenizer, self._tokens(row['history_vq']),
                                 self._tokens(row['target_vq']), row['timestamps'])
        if len(sequence['input_ids']) + 20 > self.max_length:
            raise ValueError('Sequence too long; truncation is forbidden')
        result.update(sequence)
        with np.load(self.root/row['supervision'], allow_pickle=False) as f:
            result['supervision'] = {k: torch.from_numpy(f[k].copy()) for k in f.files}
        return result

    def __len__(self):
        return len(self.rows)
