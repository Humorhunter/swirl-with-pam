"""Native SWIRL two-image posterior and completion-only natural-text supervision."""
import hashlib
import torch
from transformers import LogitsProcessor
from utils import tokenizer_image_token, LIQUID_IMAGE_TOKEN_INDEX

INSTRUCTION = (
    'Given two consecutive images, identify and briefly describe the action that most likely '
    'caused the change from the first to the second. Use clear, concise natural language '
    'to explain the state transition.'
)
OFFSET, END = 256000, 264192


def posterior_prompt():
    """Match SWIRL's Gemma user turn and open model turn (BOS added by tokenizer).

    See liquid/tokenize_dataset.py::_process_idp_sample and
    liquid/tokenize_grpo_dataset.py::_process_sample_idp. Keep this small literal
    dependency-free so experiment snapshots can freeze the protocol in isolation.
    The regression test compares it with the baseline conversation formatter.
    """
    content = '<boi><image><eoi><boi><image><eoi>\n' + INSTRUCTION
    return '<start_of_turn>user\n' + content + '<end_of_turn>\n<start_of_turn>model\n'


def posterior_sequence(tokenizer, source, target, description=None, max_length=4096):
    """Target image is legal only for posterior inference/training, never causal prediction."""
    frames = []
    for frame in (source, target):
        frame = torch.as_tensor(frame).flatten().long()
        if len(frame) != 1024 or frame.min() < OFFSET or frame.max() >= END:
            raise ValueError('Expected 1024 offset Liquid VQ tokens per image')
        frames.append(frame.tolist())
    template = posterior_prompt()
    native = tokenizer_image_token(template, tokenizer, LIQUID_IMAGE_TOKEN_INDEX)
    ids, image_index = [], 0
    for token in native:
        if token == LIQUID_IMAGE_TOKEN_INDEX:
            ids.extend(frames[image_index]); image_index += 1
        else:
            ids.append(token)
    if image_index != 2:
        raise ValueError('Expected exactly two image placeholders')
    at = len(ids)
    labels = [-100] * at
    if description is not None:
        if not isinstance(description, str) or not description.strip():
            raise ValueError('Nonempty natural-language description required')
        if description.lstrip().startswith(('{', '[')):
            raise ValueError('Structured displacement targets are retired')
        completion = tokenizer.encode(description.strip(), add_special_tokens=False)
        if any(i in tokenizer.all_special_ids or i >= OFFSET for i in completion):
            raise ValueError('Description contains image/control tokens')
        completion += [tokenizer.eos_token_id]
        ids += completion; labels += completion
    if len(ids) > max_length:
        raise ValueError('Sequence exceeds budget; truncation is forbidden')
    return dict(input_ids=torch.tensor(ids), labels=torch.tensor(labels), prompt_length=at)


class PlainTextOnly(LogitsProcessor):
    """Open text vocabulary; exclude image/control tokens, allow EOS. No class grammar."""
    def __init__(self, tokenizer):
        self.blocked = [i for i in tokenizer.all_special_ids if i != tokenizer.eos_token_id]

    def __call__(self, input_ids, scores):
        scores[:, OFFSET:] = -float('inf')
        scores[:, self.blocked] = -float('inf')
        return scores


def select_pairs(rows, seed=42, counts=(4, 2)):
    """Scene-disjoint train/val pairs, selected by hash, without opening dev/test assets."""
    selected, memberships = [], {}
    for row in rows:
        scene, split = row['scene_id'], row['split']
        if scene in memberships and memberships[scene] != split:
            raise ValueError('Scene crosses split boundaries')
        memberships[scene] = split
    def key(value):
        return hashlib.sha256(f'{seed}:natural-idm:{value}'.encode()).hexdigest()
    for split, count in zip(('train', 'val'), counts):
        pool = [r for r in rows if r['split'] == split]
        scenes = sorted({r['scene_id'] for r in pool}, key=key)[:count]
        if len(scenes) != count:
            raise ValueError('Insufficient independent scenes')
        selected.extend(min((r for r in pool if r['scene_id'] == scene),
                            key=lambda r: key(r['sample_id'])) for scene in scenes)
    return selected
