"""Audited native transition schema; no future action text in FDM inputs."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

SOURCE = 'cohort-rlwm/Liquid_V1_7B-pico-aurora-multiturn-iter1-sft_grpo_fdp-vidgen-option-1'
REVISION = '76bb2c08f512f5aba054b1f538774c14cee9d150'
EVENTS = {'INITIAL_PUSH', 'PASSIVE_GRAVITY', 'CONTACT_PROPAGATION', 'NO_EXTERNAL_INTERVENTION', 'unknown'}
FIELDS = {'external_intervention', 'target_object', 'direction', 'strength', 'transition_mechanism'}


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def valid_label(x):
    return (isinstance(x, dict) and set(x) == FIELDS
            and x['external_intervention'] in ('initial_push', 'none', 'unknown')
            and x['direction'] in ('left', 'right', 'none', 'unknown')
            and x['strength'] in ('weak', 'medium', 'strong', 'unknown')
            and x['transition_mechanism'] in ('gravity', 'contact_propagation', 'static', 'unknown')
            and (x['target_object'] == 'unknown' or type(x['target_object']) is int and x['target_object'] >= 0))


def label_for(row, annotation=None):
    # Aggregate motion does not identify applied force, contact, or agent intent.
    action = row.get('action') or '{}'
    action = json.loads(action) if isinstance(action, str) else action
    result = dict(external_intervention='unknown', target_object='unknown',
                  direction='unknown', strength='unknown', transition_mechanism='unknown')
    if action.get('n_moved') == 0 and action.get('n_toppled') == 0:
        result['transition_mechanism'] = 'static'
    if annotation:
        if not annotation.get('evidence'):
            raise ValueError('Mechanism annotations require an evidence description')
        result.update(annotation.get('label', {}))
    if not valid_label(result):
        raise ValueError(f'Invalid structured label: {result}')
    return result


def prepare(root, destination, seed=42, annotations=None):
    root, destination = Path(root), Path(destination)
    rows = read_jsonl(root / 'transitions/count/transitions.jsonl')
    if any(not r.get('action') for r in rows):
        action_path = root / 'vq_tokens/actions_index.jsonl'
        actions = {r['transition_id']: r['action'] for r in read_jsonl(action_path)} if action_path.exists() else {}
        for row in rows:
            if not row.get('action'):
                row['action'] = actions.get(row['transition_id'])
    extra = {r['transition_id']: r for r in read_jsonl(annotations)} if annotations else {}
    metadata = {r['run_id']: r for r in read_jsonl(root / 'metadata/run_feature.jsonl')}
    groups = defaultdict(list)
    tids = set()
    for row in rows:
        for k in ('run_id', 'transition_id', 'step', 'frame_from', 'frame_to', 'image_from', 'image_to', 'split'):
            if k not in row:
                raise ValueError(f'Missing native field {k}')
        if row['transition_id'] in tids:
            raise ValueError('Duplicate transition ID')
        tids.add(row['transition_id'])
        groups[row['run_id']].append(row)
    # Preserve the existing trajectory split and OOD designation; never recycle test data.
    splits = defaultdict(list)
    mapping = {'train': 'train', 'val': 'val', 'id_test': 'test', 'ood_test': 'test', 'test': 'test'}
    counts = defaultdict(Counter)
    label_counts = defaultdict(lambda: defaultdict(Counter))
    output = []
    for run, transitions in sorted(groups.items()):
        original = {r['split'] for r in transitions}
        if len(original) != 1 or next(iter(original)) not in mapping:
            raise ValueError(f'Conflicting/unrecognized run split: {run}: {original}')
        split = mapping[next(iter(original))]
        splits[split].append(run)
        for r in sorted(transitions, key=lambda x: x['step']):
            if r['frame_to'] <= r['frame_from']:
                raise ValueError('Non-forward transition')
            a = extra.get(r['transition_id'], {})
            label = label_for(r, a)
            condition = a.get('fdm_condition', {'event': 'unknown', 'external_intervention': 'unknown'})
            if a.get('fdm_condition') and not (a.get('known_at_frame_from') is True and a.get('evidence')):
                raise ValueError('FDM annotation must be evidenced and known_at_frame_from')
            if condition.get('event') not in EVENTS or set(condition) - {'event', 'external_intervention'}:
                raise ValueError('FDM condition only accepts finite causal categories')
            if condition.get('external_intervention') not in ('initial_push', 'none', 'unknown'):
                raise ValueError('Invalid external intervention')
            output.append({k: r[k] for k in ('run_id', 'transition_id', 'step', 'frame_from', 'frame_to', 'image_from', 'image_to')} | {
                'split': split, 'original_split': r['split'], 'label': label, 'condition': condition,
                'physical_context': {'domino_count': metadata.get(run, {}).get('domino_count', 'unknown')},
                'label_evidence': a.get('evidence', 'native aggregate motion; causal mechanism unavailable')})
            counts[split][label['transition_mechanism']] += 1
            for key, value in label.items():
                label_counts[split][key][str(value)] += 1
    for split in ('train', 'val', 'test'):
        if not splits[split]:
            raise ValueError(f'Empty {split}')
        p = destination / 'splits' / f'{split}_runs.json'
        if p.exists() and json.loads(p.read_text()) != splits[split]:
            raise ValueError(f'Refusing to change existing split {p}')
        write_json(p, splits[split])
    destination.mkdir(parents=True, exist_ok=True)
    content = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in output)
    manifest = destination / 'transitions.jsonl'
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError('Use a new data directory for changed annotations or sources')
    manifest.write_text(content)
    report = {'seed': seed, 'split_policy': 'preserve native run split; id_test and ood_test retained within test',
              'source_sha256': sha256(root / 'transitions/count/transitions.jsonl'),
              'manifest_sha256': sha256(manifest), 'annotations_sha256': sha256(annotations) if annotations else None,
              'runs': {k: len(v) for k, v in splits.items()},
              'pairs': {k: sum(v.values()) for k, v in counts.items()},
              'mechanisms': dict(counts),
              'structured_label_counts': {k: dict(v) for k, v in label_counts.items()},
              'mechanism_proportions': {k: {c: n / sum(v.values()) for c, n in v.items()} for k, v in counts.items()}}
    write_json(destination / 'summary.json', report)
    return report


class DominoDataset(Dataset):
    def __init__(self, root, manifest, tokenizer, mode, split='train', history=1, horizon=1, max_length=8192, limit=None):
        if mode not in ('fdm', 'idm') or history < 1 or horizon < 1:
            raise ValueError('Invalid mode/history/horizon')
        if mode == 'idm' and (history, horizon) != (1, 1):
            raise ValueError('IDM uses exactly one consecutive pair')
        self.root, self.tokenizer, self.mode = Path(root), tokenizer, mode
        self.history, self.horizon, self.max_length = history, horizon, max_length
        self.vq = json.loads((self.root / 'vq_tokens/vq_tokens.done.json').read_text())['vq_model']
        self.offset = self.vq['vocab_offset']
        self.end = self.vq['expected_range'][1]
        self.frame_tokens = self.vq['tokens_per_image']
        self.boi, self.eoi = [self.special(t) for t in ('<boi>', '<eoi>')]
        groups = defaultdict(list)
        for row in read_jsonl(manifest):
            if row['split'] == split:
                groups[row['run_id']].append(row)
        self.windows = []
        for rows in groups.values():
            rows.sort(key=lambda x: x['step'])
            for i in range(len(rows) - history - horizon + 2):
                window = rows[i:i + history + horizon - 1]
                if any(a['frame_to'] != b['frame_from'] or a['step'] + 1 != b['step'] for a, b in zip(window, window[1:])):
                    raise ValueError('Non-contiguous trajectory; cannot synthesize missing frames')
                self.windows.append(window)
        self.full_window_count = len(self.windows)
        if limit:
            self.windows = self.windows[:limit]
        if not self.windows:
            raise ValueError('No valid windows')

    def special(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == self.tokenizer.unk_token_id:
            raise ValueError(f'Not an atomic known image boundary: {text}')
        return ids[0]

    def frame(self, run, index):
        p = self.root / 'vq_tokens/dominoes' / run / f'{index:04d}.pt'
        x = torch.load(p, map_location='cpu', weights_only=True)
        if x.dtype != torch.int64 or x.shape != (self.frame_tokens,) or not (self.offset <= x.min() and x.max() < self.end):
            raise ValueError(f'Invalid VQ shape/dtype/range: {p}')
        return x.tolist()

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        w = self.windows[i]
        current = w[self.history - 1]
        run = current['run_id']
        enc = lambda s: self.tokenizer.encode(s, add_special_tokens=False)
        prompt = [self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else []
        if self.mode == 'fdm':
            frames = [x['frame_from'] for x in w[:self.history]]
        else:
            frames = [current['frame_from'], current['frame_to']]
        for f in frames:
            prompt += [self.boi] + self.frame(run, f) + [self.eoi]
        context = json.dumps(current['physical_context'], sort_keys=True)
        target, supervised = [], []
        if self.mode == 'fdm':
            prompt += enc('\nPhysical context: ' + context + '\nModify the provided image based on the given instruction: '
                          + json.dumps(current['condition'], sort_keys=True) + f' Predict the next {self.horizon} observation(s).') + [self.boi]
            for j, row in enumerate(w[self.history - 1:]):
                if j:
                    target += [self.boi]; supervised += [-100]
                codes = self.frame(run, row['frame_to'])
                target += codes + [self.eoi]
                supervised += codes + [-100]
        else:
            prompt += enc('\nStatic physical context: ' + context + '\nInfer the intervention and transition mechanism. Return JSON with external_intervention, target_object, direction, strength, transition_mechanism. Use unknown when unsupported.\n')
            target = enc(json.dumps(current['label'], sort_keys=True, separators=(',', ':'))) + [self.tokenizer.eos_token_id]
            supervised = target.copy()
        ids = prompt + target
        if len(ids) > self.max_length:
            raise ValueError(f'{current["transition_id"]}: length {len(ids)} > {self.max_length}; truncation forbidden')
        labels = [-100] * len(prompt) + supervised
        return {'input_ids': ids, 'labels': labels, 'prompt_length': len(prompt), 'target_length': len(target),
                'run_id': run, 'transition_id': current['transition_id'], 'label': current['label'],
                'target_frames': [x['frame_to'] for x in w[self.history - 1:]]}


def collate(batch, pad_id):
    from torch.nn.utils.rnn import pad_sequence
    ids = [torch.tensor(x['input_ids']) for x in batch]
    return {'input_ids': pad_sequence(ids, batch_first=True, padding_value=pad_id),
            'labels': pad_sequence([torch.tensor(x['labels']) for x in batch], batch_first=True, padding_value=-100),
            'attention_mask': pad_sequence([torch.ones(len(x), dtype=torch.long) for x in ids], batch_first=True, padding_value=0)}
