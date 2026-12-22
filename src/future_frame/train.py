"""One detached, bounded continuation run. Existing B1 artifacts are read-only."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file

from domino.data import sha256
from domino.compat import load_vae
from domino.evaluate import ImageOnly
from domino_action_free.train import limit_gpu_memory, tensor_hash
from .data import SequenceDataset, OFFSET, END
from .model import StateDynamics, insert_prefix, chunked_ce, supervised_loss


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def forward(model, method, sample, weight):
    ids, labels = sample['input_ids'][None].cuda(), sample['labels'][None].cuda()
    embeddings = model.get_input_embeddings()(ids)
    state = kin = grav = embeddings.new_zeros((), dtype=torch.float32)
    if method is not None:
        times = sample['times'][None].cuda()
        output = method(sample['rgb'][None].cuda(), times)
        embeddings, labels = insert_prefix(embeddings, labels, output['prefix'], sample['prefix_at'])
        supervision = {k: v.cuda() for k, v in sample['supervision'].items()}
        state, kin, grav = supervised_loss(output, supervision, times)
    base = model.get_base_model()
    if base.config.model_type != 'gemma':
        raise ValueError('The exact chunked head path is tested for Gemma only')
    hidden = base.model(inputs_embeds=embeddings, attention_mask=torch.ones_like(labels), use_cache=False).last_hidden_state
    ce = chunked_ce(hidden, labels, model.get_output_embeddings())
    loss = ce + state + weight*(kin+grav)
    return loss, dict(global_ce=ce, state_loss=state, kinematic_loss=kin, gravity_loss=grav)


@torch.no_grad()
def decode(model, method, ds, vae_path, out):
    """Single val scene, two free-running images; second frame uses predicted first."""
    model.eval()
    model.gradient_checkpointing_disable()
    if method is not None:
        method.eval()
    sample = ds.inputs(0)
    ids = sample['input_ids'][None].cuda()
    embeddings = model.get_input_embeddings()(ids)
    if method is not None:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = method(sample['rgb'][None].cuda(), sample['times'][None].cuda())
        embeddings, _ = insert_prefix(embeddings, ids.new_full(ids.shape, -100), prediction['prefix'], sample['prefix_at'])
        torch.save({k: v.cpu() for k, v in prediction.items() if k != 'prefix'}, out/'predicted_states.pt')
    boi = ds.tokenizer.encode('<boi>', add_special_tokens=False)[0]
    eoi = ds.tokenizer.encode('<eoi>', add_special_tokens=False)[0]
    codes, timings = [], []
    for frame in range(2):
        start = time.monotonic()
        result = model.generate(inputs_embeds=embeddings, attention_mask=torch.ones(embeddings.shape[:2], dtype=torch.long, device='cuda'),
            min_new_tokens=1024, max_new_tokens=1024, do_sample=False, use_cache=True,
            pad_token_id=ds.tokenizer.pad_token_id, eos_token_id=None,
            logits_processor=LogitsProcessorList([ImageOnly(OFFSET, END)]))
        tokens = result[:, -1024:]
        if tokens.shape != (1, 1024) or tokens.min() < OFFSET or tokens.max() >= END:
            raise ValueError('Invalid generated visual tokens')
        codes.append(tokens.cpu()-OFFSET)
        timings.append(time.monotonic()-start)
        if frame == 0:
            tail = torch.cat((tokens, torch.tensor([[eoi, boi]], device='cuda')), 1)
            embeddings = torch.cat((embeddings, model.get_input_embeddings()(tail)), 1)
    # CPU VQ keeps the single GPU memory budget explicit.
    vae = load_vae(vae_path, 'cpu')
    for i, tokens in enumerate(codes):
        torch.save(tokens, out/f'future_{i+1}_tokens.pt')
        vae.decode(tokens)[0].save(out/f'future_{i+1}.png')
    write(out/'decode.json', dict(scene_id=sample['scene_id'], frames=2, tokens_per_frame=1024,
        generation_seconds=timings, greedy=True, use_cache=True, teacher_forcing=False,
        input_permissions='history RGB/VQ + timestamps only', test_data_used=False))


def run(cfg, out):
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one visible GPU required')
    cap = limit_gpu_memory()
    set_seed(cfg['seed'])
    tok = AutoTokenizer.from_pretrained(cfg['base'])
    train = SequenceDataset(cfg['data'], 'train', tok)
    val = SequenceDataset(cfg['data'], 'val', tok)
    if not json.loads((Path(cfg['data'])/'vq_review.json').read_text())['passed']:
        raise ValueError('VQ reconstruction review must pass before GPU training')
    source = Path(cfg['b1'])
    input_hashes = dict(manifest=sha256(Path(cfg['data'])/'manifest.jsonl'),
                        b1_adapter=sha256(source/'adapter_model.safetensors'),
                        b1_config=sha256(source/'adapter_config.json'),
                        base_index=sha256(Path(cfg['base'])/'model.safetensors.index.json'),
                        vq_audit=sha256(Path(cfg['data'])/'vq_audit.json'))
    write(out/'input_hashes.json', input_hashes)
    print(json.dumps(dict(event='loading_B1', at=now(), group=cfg['group'], memory_policy=cap)), flush=True)
    base = AutoModelForCausalLM.from_pretrained(cfg['base'], torch_dtype=torch.bfloat16,
             attn_implementation='sdpa', low_cpu_mem_usage=True, use_cache=False)
    model = PeftModel.from_pretrained(base, cfg['b1'], is_trainable=True).cuda()
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    # Reset independently of model-loading RNG so both P arms share exact new module weights.
    set_seed(cfg['seed'])
    method = StateDynamics(base.config.hidden_size).cuda() if cfg['group'] != 'B-SEQ' else None
    initialization = dict(b1_adapter_tensor_sha256=tensor_hash(get_peft_model_state_dict(model)),
        state_module_tensor_sha256=tensor_hash(method.state_dict()) if method is not None else None,
        optimizer_reset=True, memory_policy=cap)
    write(out/'initialization.json', initialization)
    params = [p for p in model.parameters() if p.requires_grad]
    if any('lora_' not in n for n, p in model.named_parameters() if p.requires_grad):
        raise ValueError('Base model parameters unexpectedly trainable')
    if method is not None:
        params += list(method.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg['learning_rate'], weight_decay=.01)
    # Identical sample order independent of architecture RNG use.
    order = np.random.default_rng(cfg['seed']).permutation(len(train)).tolist()
    set_seed(cfg['seed'])
    start = time.monotonic()
    for step in range(1, cfg['steps']+1):
        model.train()
        if method is not None:
            method.train()
        optimizer.zero_grad(set_to_none=True)
        sample = train[order[(step-1) % len(order)]]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, metrics = forward(model, method, sample, cfg['physics_weight'])
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid gradient')
        if step == 1 and method is not None:
            gradient = {name: sum(float(p.grad.detach().float().square().sum()) for p in module.parameters() if p.grad is not None)**.5
                        for name, module in [('encoder', method.encoder), ('dynamics', method.dynamics), ('prefix', method.prefix)]}
            if any(not np.isfinite(v) or v <= 0 for v in gradient.values()):
                raise ValueError('Method gradient path failed')
            write(out/'method_gradient_check.json', gradient)
        optimizer.step()
        event = dict(group=cfg['group'], step=step, loss=float(loss), learning_rate=cfg['learning_rate'],
            **{k: float(v) for k, v in metrics.items()}, grad_norm=float(norm),
            target_tokens=step*2048, peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
            elapsed_seconds=time.monotonic()-start, at=now())
        with (out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
        write(out/'STATUS.json', dict(status='training', pid=os.getpid(), latest=event))
    checkpoint_path = out/f"checkpoint-{cfg['steps']}"
    model.save_pretrained(checkpoint_path, safe_serialization=True)
    if method is not None:
        torch.save(method.state_dict(), checkpoint_path/'state_dynamics.pt')
    torch.save(dict(optimizer=optimizer.state_dict(), step=cfg['steps'], python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
               checkpoint_path/'training_state.pt')
    model.eval()
    if method is not None:
        method.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        before = float(forward(model, method, val[0], cfg['physics_weight'])[0])
        set_peft_model_state_dict(model, load_file(str(checkpoint_path/'adapter_model.safetensors')))
        if method is not None:
            method.load_state_dict(torch.load(checkpoint_path/'state_dynamics.pt', weights_only=True))
        after = float(forward(model, method, val[0], cfg['physics_weight'])[0])
    if abs(before-after) > 1e-5:
        raise ValueError('Checkpoint reload changed output')
    write(out/'reload_check.json', dict(before=before, after=after, passed=True))
    write(out/'STATUS.json', dict(status='decoding_smoke', pid=os.getpid(), checkpoint=str(checkpoint_path)))
    decode(model, method, val, cfg['vae'], out)
    write(out/'STATUS.json', dict(status='smoke_complete_await_learning_review', pid=os.getpid(),
         checkpoint=str(checkpoint_path), finished=now(), formal_pilot_started=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    cfg, out = json.loads(Path(a.config).read_text()), Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        raise ValueError('Output already initialized; use a fresh directory')
    write(out/'config.json', cfg)
    try:
        run(cfg, out)
    except BaseException as e:
        write(out/'STATUS.json', dict(status='failed', pid=os.getpid(), at=now(), error=repr(e)))
        raise


if __name__ == '__main__':
    main()
