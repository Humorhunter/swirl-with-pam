"""Fixed-input generation and separate structured/physical evaluation."""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed, LogitsProcessor, LogitsProcessorList
from peft import PeftModel

from .compat import load_vae, check_compatibility
from .data import DominoDataset, SOURCE, REVISION, collate, sha256, valid_label, write_json


def idm_metrics(pairs):
    invalid = exact = 0
    counts = {k: [0, 0] for k in ('transition_mechanism', 'external_intervention', 'direction', 'target_object')}
    tp = fp = fn = known_external = 0
    for target, text in pairs:
        try:
            pred = json.loads(text)
        except (ValueError, TypeError):
            pred = None
        ok = valid_label(pred)
        invalid += not ok
        exact += ok and pred == target
        for k, count in counts.items():
            if target[k] != 'unknown':
                count[1] += 1
                count[0] += bool(ok and pred[k] == target[k])
        if target['external_intervention'] != 'unknown':
            known_external += 1
            positive = target['external_intervention'] == 'initial_push'
            guess = ok and pred['external_intervention'] == 'initial_push'
            tp += positive and guess; fp += not positive and guess; fn += positive and not guess
    n = len(pairs)
    return {'samples': n, 'exact_match': exact/n if n else None, 'invalid_format_rate': invalid/n if n else None,
            'mechanism_classification_accuracy': counts['transition_mechanism'][0]/counts['transition_mechanism'][1] if counts['transition_mechanism'][1] else None,
            'direction_accuracy': counts['direction'][0]/counts['direction'][1] if counts['direction'][1] else None,
            'target_object_accuracy': counts['target_object'][0]/counts['target_object'][1] if counts['target_object'][1] else None,
            'external_intervention_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'external_known_support': known_external,
            'known_label_support': {k:v[1] for k,v in counts.items()},
            'note': 'Unknown ground truth is excluded from field metrics; exact match includes unknown values. No positive support => F1 null.'}


PHYSICAL_KEYS = ['object_count_consistency', 'object_identity_persistence', 'fall_direction_accuracy',
                 'contact_order_accuracy', 'final_fallen_object_coverage', 'first_physical_error_time',
                 'position_error', 'angle_error']


def physical_metrics(annotations):
    """Score externally measured/reviewed aligned state tracks; never infer truth from target pixels automatically.

    Each row: transition_id, frames: [{time, predicted: {objects: [{id,position:[x,y,z],
    angle,fallen,fall_direction}], contact_order:[id,...]}, reference: same}]. Angles radians.
    """
    values = {k: [] for k in PHYSICAL_KEYS}
    for row in annotations:
        first_error = None
        frames = sorted(row['frames'], key=lambda x:x['time'])
        previous_ids = None
        for frame in frames:
            p, r = frame['predicted'], frame['reference']
            po, ro = {x['id']: x for x in p['objects']}, {x['id']:x for x in r['objects']}
            count_ok = len(po) == len(ro)
            values['object_count_consistency'].append(count_ok)
            identity = len(set(po) & set(ro))/len(ro) if ro else float(not po)
            if previous_ids is not None:
                identity *= len(set(po) & previous_ids)/len(previous_ids) if previous_ids else 1
            previous_ids = set(po)
            values['object_identity_persistence'].append(identity)
            error = not count_ok or identity < 1
            for oid in set(po) & set(ro):
                a,b = po[oid], ro[oid]
                if 'position' in a and 'position' in b:
                    dist = math.dist(a['position'], b['position']); values['position_error'].append(dist)
                    error |= dist > 0.02
                if 'angle' in a and 'angle' in b:
                    angle = abs((a['angle']-b['angle']+math.pi)%(2*math.pi)-math.pi)
                    values['angle_error'].append(angle); error |= angle > math.radians(15)
                if b.get('fallen') and b.get('fall_direction') not in (None,'unknown'):
                    correct = a.get('fall_direction') == b['fall_direction']
                    values['fall_direction_accuracy'].append(correct); error |= not correct
            if 'contact_order' in p and 'contact_order' in r:
                correct = p['contact_order'] == r['contact_order']
                values['contact_order_accuracy'].append(correct); error |= not correct
            if error and first_error is None:
                first_error = frame['time']
        if frames:
            final = frames[-1]
            fallen = {x['id'] for x in final['reference']['objects'] if x.get('fallen')}
            predicted = {x['id'] for x in final['predicted']['objects'] if x.get('fallen')}
            if fallen:
                values['final_fallen_object_coverage'].append(len(fallen & predicted)/len(fallen))
        if first_error is not None:
            values['first_physical_error_time'].append(first_error)
    return {k: sum(v)/len(v) if v else None for k,v in values.items()} | {
        'metric_support': {k:len(v) for k,v in values.items()},
        'error_thresholds': {'position_m': 0.02, 'angle_deg': 15},
        'no_error_trajectories_are_censored': True}


class ImageOnly(LogitsProcessor):
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def __call__(self, input_ids, scores):
        scores[:, :self.lo] = -float('inf'); scores[:, self.hi:] = -float('inf')
        return scores


def evaluate(mode):
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--adapter_path')
    p.add_argument('--revision')
    p.add_argument('--data_root', required=True)
    p.add_argument('--data_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--vae_path')
    p.add_argument('--split', choices=['train','val','test'], default='test')
    p.add_argument('--limit', type=int, default=8)
    p.add_argument('--history', type=int, default=1)
    p.add_argument('--horizon', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--subset_file', required=True, help='Same immutable inputs shared by zero-shot and continued-SFT')
    p.add_argument('--state_annotations', help='Measured/reviewed object tracks JSONL for physical metrics')
    p.add_argument('--max_new_tokens', type=int, default=192)
    p.add_argument('--loss_only', action='store_true', help='Matched teacher-forced loss on the entire small overfit set')
    p.add_argument('--greedy', action='store_true', help='FDM diagnostic; default matches SWIRL sampled decoding')
    p.add_argument('--temperature', type=float, default=0.75)
    p.add_argument('--top_p', type=float, default=0.96)
    p.add_argument('--top_k', type=int, default=4096)
    p.add_argument('--sample_stride', type=int, default=1, help='For train reconstruction spot checks across the overfit subset')
    a = p.parse_args()
    if a.model_path == SOURCE:
        a.revision = a.revision or REVISION
    set_seed(a.seed)
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model_path, revision=a.revision)
    ds = DominoDataset(a.data_root, a.data_path, tok, mode, a.split, a.history, a.horizon,
                       limit=a.limit if a.split == 'train' else None)
    if a.split == 'train':
        if a.sample_stride < 1:
            raise ValueError('sample_stride must be positive')
        indices = list(range(0, len(ds), a.sample_stride))
    else:
        import random
        from collections import defaultdict
        by_run = defaultdict(list)
        for i, w in enumerate(ds.windows):
            by_run[w[0]['run_id']].append(i)
        rng = random.Random(a.seed)
        runs = sorted(by_run)
        rng.shuffle(runs)
        indices = [rng.choice(by_run[run]) for run in runs[:a.limit]]
    samples = [ds[i] for i in indices]
    import hashlib
    subset = {'manifest_sha256':sha256(a.data_path), 'seed':a.seed, 'split':a.split, 'history':a.history, 'horizon':a.horizon,
              'samples':[{'transition_id': x['transition_id'], 'input_sha256':hashlib.sha256(json.dumps(x['input_ids'][:x['prompt_length']]).encode()).hexdigest()} for x in samples]}
    if mode == 'fdm':
        subset['generation'] = {'do_sample': not a.greedy, 'temperature': a.temperature,
                                'top_p': a.top_p, 'top_k': a.top_k, 'image_tokens': ds.frame_tokens,
                                'seed_protocol': 'seed_plus_transition_sha256_u32_v1'}
    sf = Path(a.subset_file)
    if sf.exists() and json.loads(sf.read_text()) != subset:
        raise ValueError('Evaluation inputs differ from fixed subset')
    write_json(sf, subset)
    adapter_hash = sha256(Path(a.adapter_path) / 'adapter_model.safetensors') if a.adapter_path else None
    write_json(out / 'config.json', vars(a) | {'subset': subset, 'adapter_sha256': adapter_hash})
    model = AutoModelForCausalLM.from_pretrained(a.model_path, revision=a.revision, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    if a.vae_path:
        write_json(out / 'compatibility.json', check_compatibility(tok, model.config, ds, a.vae_path, model))
    if a.adapter_path:
        model = PeftModel.from_pretrained(model, a.adapter_path).eval()
    vae = load_vae(a.vae_path, 'cuda') if mode == 'fdm' and not a.loss_only else None
    records, losses, weights, predictions = [], [], [], []
    for x in samples:
        generation_seed = (a.seed + int(hashlib.sha256(x['transition_id'].encode()).hexdigest()[:8], 16)) % 2**32
        # Model/adapter/VAE construction consumes RNG differently. Reset after all loads.
        set_seed(generation_seed)
        inputs = torch.tensor([x['input_ids'][:x['prompt_length']]], device='cuda')
        with torch.no_grad():
            batch = {k:v.to('cuda') for k,v in collate([x], tok.pad_token_id).items()}
            loss = model(**batch).loss.item()
            n = sum(t != -100 for t in x['labels'][1:]); losses.append(loss*n); weights.append(n)
            if a.loss_only:
                completion = None
            elif mode == 'idm':
                output = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=a.max_new_tokens,
                                        do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
                completion = tok.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()
                predictions.append((x['label'], completion))
            else:
                paths = []
                for frame in range(a.horizon):
                    sampling = {} if a.greedy else dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
                    output = model.generate(inputs, attention_mask=torch.ones_like(inputs), min_new_tokens=ds.frame_tokens,
                        max_new_tokens=ds.frame_tokens, do_sample=not a.greedy, eos_token_id=None, **sampling,
                        forced_eos_token_id=None, pad_token_id=tok.pad_token_id, use_cache=True,
                        logits_processor=LogitsProcessorList([ImageOnly(ds.offset, ds.end)]))
                    codes = output[:, -ds.frame_tokens:]
                    decoded = vae.decode(codes - ds.offset)[0]
                    path = out / f'{x["transition_id"]}_future{frame}.png'; decoded.save(path); paths.append(path.name)
                    ref = torch.tensor([ds.frame(x['run_id'], x['target_frames'][frame])], device='cuda')
                    vae.decode(ref-ds.offset)[0].save(out / f'{x["transition_id"]}_target{frame}.png')
                    inputs = torch.cat([output, torch.tensor([[ds.eoi, ds.boi]], device='cuda')], dim=1)
                completion = paths
        records.append({'transition_id': x['transition_id'], 'run_id':x['run_id'], 'target':x['label'] if mode=='idm' else x['target_frames'],
                        'prediction': completion, 'token_loss':loss, 'generation_seed': generation_seed})
        write_json(out / 'predictions.json', records)
        print(f'{mode} evaluated {len(records)}/{len(samples)}: {x["transition_id"]}, loss={loss:.4f}', flush=True)
    metrics = ({'samples': len(samples), 'generation_skipped': True} if a.loss_only else
               idm_metrics(predictions) if mode == 'idm' else {k:None for k in PHYSICAL_KEYS})
    if mode == 'fdm' and not a.loss_only:
        metrics['physical_metrics_status'] = 'unavailable: require measured or reviewed predicted object tracks'
        if a.state_annotations:
            from .data import read_jsonl
            annotations = read_jsonl(a.state_annotations)
            if {x['transition_id'] for x in annotations} != {x['transition_id'] for x in samples}:
                raise ValueError('State annotation sample IDs mismatch')
            metrics.update(physical_metrics(annotations)); metrics['physical_metrics_status'] = 'scored external state annotations'
    metrics['token_loss'] = sum(losses)/sum(weights)
    metrics['split'] = a.split
    write_json(out / 'metrics.json', metrics)
    print(json.dumps(metrics, indent=2))
