"""One-scene inference-only prefix ablation; never changes trained checkpoints."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from scipy.optimize import linear_sum_assignment

from .data import SequenceDataset
from .model import StateDynamics, insert_prefix, chunked_ce
from .train import decode, write
from domino_action_free.train import limit_gpu_memory


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    root, out = Path(a.run), Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((root/'P-BASE/config.json').read_text())
    limit_gpu_memory()
    set_seed(cfg['seed'])
    tok = AutoTokenizer.from_pretrained(cfg['base'])
    ds = SequenceDataset(cfg['data'], 'val', tok)
    sample = ds[0]
    if sample['scene_id'] != json.loads((root/'P-BASE/decode.json').read_text())['scene_id']:
        raise ValueError('Diagnostic sample differs from original decode')
    model = AutoModelForCausalLM.from_pretrained(cfg['base'], torch_dtype=torch.bfloat16,
             attn_implementation='sdpa', low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, root/'P-BASE/checkpoint-8', is_trainable=False).cuda().eval()
    method = StateDynamics(model.config.hidden_size).cuda().eval()
    method.load_state_dict(torch.load(root/'P-BASE/checkpoint-8/state_dynamics.pt', map_location='cpu', weights_only=True))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        result = method(sample['rgb'][None].cuda(), sample['times'][None].cuda())
    prefix = result['prefix']
    ids, labels = sample['input_ids'][None].cuda(), sample['labels'][None].cuda()
    embeddings = model.get_input_embeddings()(ids)
    historical_visual = embeddings[0][(ids[0] >= 256000) & (torch.arange(ids.shape[1], device='cuda') < sample['prompt_length'])]
    stats = dict(scene_id=sample['scene_id'], prefix_l2_mean=float(prefix.float().norm(dim=-1).mean()),
                 historical_visual_embedding_l2_mean=float(historical_visual.float().norm(dim=-1).mean()),
                 prefix_pairwise_l2_mean=float(torch.pdist(prefix[0].float()).mean()),
                 prefix_shape=list(prefix.shape), methods={})
    for group in ('P-BASE', 'P-PHYS'):
        state = torch.load(root/group/'predicted_states.pt', map_location='cpu', weights_only=True)
        history = state['history'][0].float()
        future = state['future'][0].float()
        targets = sample['supervision']['states'][sample['supervision']['history_visible']].float()
        cost = (history[:, None, :, :3]-targets[None, :, :3, :3]).square().mean((2, 3))
        left, right = linear_sum_assignment(cost.numpy())
        stats['methods'][group] = dict(
            matched_history_position_rmse_m=float((history[left, :, :3]-targets[right, :3, :3]).square().mean().sqrt()),
            matched_future_position_rmse_m=float((future[left, :, :3]-targets[right, 3:, :3]).square().mean().sqrt()),
            predicted_cutoff_slot_pairwise_distance_m=float(torch.pdist(history[:, -1, :3]).mean()),
            gt_cutoff_pairwise_distance_m=float(torch.pdist(targets[:, 2, :3]).mean()),
            existence_probability_range=[float(state['existence'].sigmoid().min()), float(state['existence'].sigmoid().max())])
    stats['gt_freeflight_intervals_in_this_val_window'] = int(sample['supervision']['freeflight'].sum())
    nll = []
    for adapter in ('P-BASE', 'B-SEQ'):
        set_peft_model_state_dict(model, load_file(str(root/adapter/'checkpoint-8/adapter_model.safetensors')))
        for condition in ('none', 'predicted', 'zero_20'):
            emb, lab = embeddings, labels
            if condition != 'none':
                emb, lab = insert_prefix(emb, lab, prefix if condition == 'predicted' else torch.zeros_like(prefix), sample['prefix_at'])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hidden = model.get_base_model().model(inputs_embeds=emb, attention_mask=torch.ones_like(lab), use_cache=False).last_hidden_state
                value = float(chunked_ce(hidden, lab, model.get_output_embeddings()))
            record = dict(adapter=adapter, condition=condition, teacher_forced_global_ce=value)
            nll.append(record)
            print(json.dumps(record), flush=True)
            del hidden
    stats['teacher_forced_checks'] = nll
    stats['interpretation_limit'] = 'Single tuning-val scene; no method efficacy, statistical significance, or physics claim. Zero prefix is not no prefix.'
    write(out/'diagnostics.json', stats)
    # The two crossed conditions isolate conditioning from the short LoRA updates.
    for adapter, use_method, name in [('P-BASE', False, 'P-BASE_without_prefix'), ('B-SEQ', True, 'B-SEQ_with_P-BASE_prefix')]:
        destination = out/name
        destination.mkdir()
        set_peft_model_state_dict(model, load_file(str(root/adapter/'checkpoint-8/adapter_model.safetensors')))
        set_seed(cfg['seed'])
        start = time.monotonic()
        decode(model, method if use_method else None, ds, cfg['vae'], destination)
        print(json.dumps(dict(event='ablation_complete', condition=name, seconds=time.monotonic()-start)), flush=True)
    write(out/'STATUS.json', dict(status='complete', trained=False, diagnostic_scenes=1, extra_images=4,
                                 generation_protocol=cfg['decode'], checkpoint_files_modified=False))


if __name__ == '__main__':
    main()
