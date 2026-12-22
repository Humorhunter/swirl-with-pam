"""Shared Trainer backend for the independent FDM and IDM SFT modes."""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from peft import LoraConfig, PeftModel, get_peft_model

from .compat import check_compatibility, verify_encoding
from .data import DominoDataset, SOURCE, REVISION, collate, sha256, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['fdm', 'idm'])
    p.add_argument('--config')
    p.add_argument('--model_path')
    p.add_argument('--data_root', default=os.getenv('DATA_ROOT'))
    p.add_argument('--data_path', required=True, help='Prepared transitions.jsonl')
    p.add_argument('--vae_path', default=os.getenv('VAE_PATH'))
    p.add_argument('--output_dir', required=True)
    p.add_argument('--revision')
    p.add_argument('--history', type=int)
    p.add_argument('--horizon', type=int)
    p.add_argument('--max_length', type=int)
    p.add_argument('--max_steps', type=int)
    p.add_argument('--num_epochs', type=float)
    p.add_argument('--batch_size', type=int)
    p.add_argument('--gradient_accumulation', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--lora_rank', type=int)
    p.add_argument('--lora_alpha', type=int)
    p.add_argument('--full_finetune', action='store_true')
    p.add_argument('--trust_remote_code', action='store_true')
    p.add_argument('--resume', help='Trainer checkpoint including optimizer/scheduler/RNG')
    p.add_argument('--adapter_path', help='Start next curriculum stage from adapter, with a new optimizer')
    p.add_argument('--phase', choices=['smoke', 'batch', 'overfit', 'pilot', 'train'], default='smoke')
    p.add_argument('--limit', type=int)
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--readiness_report', help='Evidence from preflight tests and reviewed decoded predictions')
    p.add_argument('--deepspeed_config')
    p.add_argument('--local_rank', type=int, default=-1)
    a = p.parse_args()
    lr_was_explicit = a.lr is not None
    cfg = yaml.safe_load(Path(a.config).read_text()) if a.config else {}
    defaults = dict(history=1, horizon=1, max_length=8192, max_steps=-1, num_epochs=1,
                    batch_size=1, gradient_accumulation=8, lr=1e-5 if a.mode == 'fdm' else 1e-4,
                    seed=42, lora_rank=16, lora_alpha=32)
    for key, value in defaults.items():
        if getattr(a, key) is None:
            setattr(a, key, cfg.get(key, value))
    a.model_path = a.model_path or os.getenv(a.mode.upper() + '_MODEL_PATH') or (SOURCE if a.mode == 'fdm' else None)
    a.revision = a.revision or cfg.get('revision')
    if a.mode == 'fdm' and a.model_path == SOURCE:
        a.revision = a.revision or REVISION
    if not a.model_path or not a.data_root or not a.vae_path:
        p.error('model_path/IDM_MODEL_PATH, DATA_ROOT and VAE_PATH are required')
    if a.trust_remote_code and not a.revision:
        p.error('trust_remote_code requires a pinned revision; remote Python will execute')
    if a.full_finetune and a.mode == 'idm' and not lr_was_explicit:
        a.lr = cfg.get('full_lr', 2e-5)
    return a


def load_base(a):
    return AutoModelForCausalLM.from_pretrained(a.model_path, revision=a.revision,
        trust_remote_code=a.trust_remote_code, torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', low_cpu_mem_usage=True, use_cache=False)


def attach_adapter(model, a):
    if a.full_finetune:
        if a.adapter_path:
            raise ValueError('Merge adapter explicitly before full fine tuning')
        return model, []
    # Discover actual linear layers in this architecture. Exclude output/embedding modules.
    output_layer = model.get_output_embeddings()
    targets = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and module is not output_layer and '.layers.' in name]
    if not targets:
        raise ValueError('No transformer Linear layers detected; inspect architecture before choosing LoRA targets')
    if a.adapter_path:
        model = PeftModel.from_pretrained(model, a.adapter_path, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha,
            lora_dropout=0.05, target_modules=targets, task_type='CAUSAL_LM', bias='none'))
    model.enable_input_require_grads()
    return model, targets


def smoke(ds, out):
    records = []
    for i in range(min(8, len(ds))):
        x = ds[i]
        assert all(v == -100 for v in x['labels'][:x['prompt_length']])
        active = [v for v in x['labels'] if v != -100]
        assert active
        if ds.mode == 'fdm':
            assert len(active) == ds.horizon * ds.frame_tokens
            assert all(ds.offset <= v < ds.end for v in active)
        else:
            assert all(v < ds.offset for v in active)
        record = {k: x[k] for k in ('prompt_length', 'target_length', 'run_id', 'transition_id', 'label')}
        record.update(shape=[len(x['input_ids'])], valid_labels=len(active), boi=ds.boi, eoi=ds.eoi)
        records.append(record)
        print(json.dumps(record), flush=True)
    write_json(out / 'data_smoke.json', records)
    return records


class Monitor(TrainerCallback):
    def __init__(self, out):
        self.out, self.losses, self.grad_norms = out, [], []
        self.start = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and state.is_world_process_zero:
            if 'loss' in logs:
                self.losses.append(logs['loss'])
            if 'grad_norm' in logs:
                self.grad_norms.append(logs['grad_norm'])
            with open(self.out / 'metrics.jsonl', 'a') as f:
                f.write(json.dumps(dict(logs, step=state.global_step, elapsed=time.monotonic()-self.start)) + '\n')
            if any(not torch.isfinite(torch.tensor(logs[k])) for k in ('loss', 'grad_norm') if k in logs):
                raise RuntimeError('Non-finite loss/gradient; stop')


def main():
    a = parse_args()
    set_seed(a.seed)
    rank = int(os.getenv('RANK', '0'))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(mode=a.mode, source=a.model_path, revision=a.revision, data_sha256=sha256(a.data_path),
                       history=a.history, horizon=a.horizon)
    marker = out / 'experiment.json'
    if a.resume:
        resume_marker = Path(a.resume).parent / 'experiment.json'
        if not resume_marker.exists() or json.loads(resume_marker.read_text()) != fingerprint:
            raise ValueError('Resume checkpoint belongs to another model, dataset, or curriculum stage')
        old_config = json.loads((Path(a.resume).parent / 'config.json').read_text())
        for key in ('full_finetune', 'lora_rank', 'lora_alpha', 'lr', 'limit', 'seed', 'batch_size', 'gradient_accumulation'):
            if old_config.get(key) != getattr(a, key):
                raise ValueError(f'Resume config mismatch: {key}; start a new stage via --adapter_path')
    if marker.exists() and json.loads(marker.read_text()) != fingerprint:
        raise ValueError('Output belongs to a different experiment; choose another directory')
    if a.phase != 'smoke' and not a.resume and any(out.glob('checkpoint-*')):
        raise ValueError('Existing training state: use --resume or a new output directory')
    if a.mode == 'fdm' and a.model_path != SOURCE:
        provenance = Path(a.model_path) / 'source_provenance.json'
        if not provenance.exists():
            raise ValueError('Local FDM must have source_provenance.json identifying the requested SWIRL SFT+GRPO checkpoint')
        source = json.loads(provenance.read_text())
        if source.get('repository') != SOURCE or source.get('revision') != (a.revision or REVISION):
            raise ValueError('Wrong FDM initialization provenance')
    if a.phase in ('pilot', 'train') and not a.dry_run:
        if not a.readiness_report:
            raise ValueError('Pilot/full training requires --readiness_report; batch, overfit and baseline first')
        gate = json.loads(Path(a.readiness_report).read_text())
        required = ['batch_reload_passed', 'overfit_passed', 'labels_reviewed']
        if a.mode == 'fdm':
            required += ['decoded_scene_review_passed', 'zero_shot_saved']
        if gate.get('fingerprint') != fingerprint or not all(gate.get(k) is True for k in required):
            raise ValueError('Readiness evidence missing, failed or for a different experiment')
    tokenizer = AutoTokenizer.from_pretrained(a.model_path, revision=a.revision, trust_remote_code=a.trust_remote_code)
    config = AutoConfig.from_pretrained(a.model_path, revision=a.revision, trust_remote_code=a.trust_remote_code)
    limit = a.limit or (32 if a.phase == 'overfit' else 8 if a.phase in ('batch', 'smoke') or a.debug else None)
    ds = DominoDataset(a.data_root, a.data_path, tokenizer, a.mode, history=a.history,
                       horizon=a.horizon, max_length=a.max_length, limit=limit)
    compatibility = check_compatibility(tokenizer, config, ds, a.vae_path)
    if rank == 0:
        write_json(marker, fingerprint)
        write_json(out / 'config.json', vars(a) | {'fdm_training_origin': 'SWIRL SFT+GRPO FDM' if a.mode == 'fdm' else None,
                   'torch_version': torch.__version__, 'trust_remote_code_notice': 'Executes repository Python when enabled',
                   'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES'),
                   'wandb_project': os.getenv('WANDB_PROJECT'), 'wandb_run_name': os.getenv('WANDB_RUN_NAME'),
                   'lora_dropout': 0.05, 'bf16': True, 'attention_implementation': 'sdpa',
                   'gradient_checkpointing': True, 'max_grad_norm': 1.0, 'weight_decay': 0.01})
        write_json(out / 'compatibility.json', compatibility)
        smoke(ds, out)
        summary_file = Path(a.data_path).parent / 'summary.json'
        write_json(out / 'data_summary.json', json.loads(summary_file.read_text()))
    if a.dry_run:
        return
    device = 'cuda:' + os.getenv('LOCAL_RANK', '0')
    torch.cuda.set_device(device)
    if rank == 0:
        compatibility['reencoding'] = verify_encoding(ds, a.vae_path, device)
        write_json(out / 'compatibility.json', compatibility)
    if a.phase == 'smoke':
        return
    # TrainingArguments initializes the distributed context before model preparation.
    steps = 1 if a.phase == 'batch' else (100 if a.phase == 'overfit' and a.max_steps < 0 else a.max_steps)
    if a.phase == 'pilot' and not 200 <= steps <= 500:
        raise ValueError('Pilot requires 200–500 optimizer steps')
    accum = 1 if a.phase in ('batch', 'overfit') else a.gradient_accumulation
    train_args = TrainingArguments(output_dir=str(out), per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=1, gradient_accumulation_steps=accum, learning_rate=a.lr,
        num_train_epochs=a.num_epochs, max_steps=steps, warmup_ratio=0 if a.phase in ('batch','overfit') else 0.03,
        lr_scheduler_type='constant' if a.phase in ('batch','overfit') else 'cosine',
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=1, save_steps=1 if a.phase == 'batch' else 100, save_total_limit=2,
        eval_strategy='no', report_to=['wandb'] if os.getenv('WANDB_PROJECT') and os.getenv('WANDB_MODE') != 'disabled' else [],
        run_name=os.getenv('WANDB_RUN_NAME', out.name), seed=a.seed, data_seed=a.seed,
        remove_unused_columns=False, ddp_find_unused_parameters=False, deepspeed=a.deepspeed_config,
        dataloader_num_workers=0, max_grad_norm=1.0, weight_decay=0.01)
    if rank == 0:
        write_json(out / 'training_arguments.json', train_args.to_dict())
    model = load_base(a)
    compatibility = check_compatibility(tokenizer, config, ds, a.vae_path, model) | compatibility
    model, targets = attach_adapter(model, a)
    params = {'total': sum(p.numel() for p in model.parameters()), 'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad), 'lora_targets': targets}
    if rank == 0:
        write_json(out / 'parameters.json', params)
        # Retain embedding rows checked after loading, and reencoding evidence.
        compatibility['embedding_rows'] = [model.get_input_embeddings().weight.shape[0], model.get_output_embeddings().weight.shape[0]]
        write_json(out / 'compatibility.json', compatibility)
        print(json.dumps(params), flush=True)
    val = DominoDataset(a.data_root, a.data_path, tokenizer, a.mode, split='val', history=a.history,
                        horizon=a.horizon, max_length=a.max_length, limit=32 if steps > 0 else None)
    callback = Monitor(out)
    trainer = Trainer(model=model, args=train_args, train_dataset=ds, eval_dataset=val,
                      data_collator=functools.partial(collate, pad_id=tokenizer.pad_token_id),
                      processing_class=tokenizer, callbacks=[callback])
    initial_step = json.loads((Path(a.resume) / 'trainer_state.json').read_text())['global_step'] if a.resume else 0
    start = time.monotonic()
    result = trainer.train(resume_from_checkpoint=a.resume)
    validation = trainer.evaluate()
    trainer.save_model(str(out / 'final'))
    trainer.save_state()
    if rank == 0:
        tokenizer.save_pretrained(out / 'final')
        elapsed = time.monotonic() - start
        completed_steps = trainer.state.global_step - initial_step
        measured_sps = completed_steps * a.batch_size * accum * train_args.world_size / result.metrics['train_runtime']
        report = dict(result.metrics, **validation, initial_loss=callback.losses[0] if callback.losses else None,
                      recent_loss=callback.losses[-1] if callback.losses else None,
                      nonzero_gradient=any(x > 0 for x in callback.grad_norms),
                      elapsed_seconds=elapsed, peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                      initial_step=initial_step, completed_optimizer_steps=completed_steps,
                      steps_per_second=completed_steps/result.metrics['train_runtime'],
                      full_train_samples=ds.full_window_count,
                      estimated_full_epoch_seconds=ds.full_window_count / max(1e-9, measured_sps),
                      fingerprint=fingerprint, batch_reload_passed=None)
        report['train_samples_per_second'] = measured_sps
        report['train_steps_per_second'] = report['steps_per_second']
        report['train_loss'] = sum(callback.losses)/len(callback.losses) if callback.losses else None
        if a.phase == 'batch' and not report['nonzero_gradient']:
            raise RuntimeError('Batch test failed: no nonzero gradient was observed')
        write_json(out / 'result.json', report)
    # Batch test checks saved weights by actually loading into a fresh base and comparing losses.
    if a.phase == 'batch':
        import gc
        saved_model = trainer.accelerator.unwrap_model(trainer.model)
        batch = collate([ds[0]], tokenizer.pad_token_id)
        batch = {k:v.to(device) for k,v in batch.items()}
        saved_model.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            expected_loss = saved_model(**batch).loss.item()
        del saved_model, trainer, model
        gc.collect(); torch.cuda.empty_cache()
        if a.full_finetune:
            reloaded = AutoModelForCausalLM.from_pretrained(out / 'final', torch_dtype=torch.bfloat16, attn_implementation='sdpa')
        else:
            reloaded = PeftModel.from_pretrained(load_base(a), out / 'final')
        reloaded.to(device).eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            actual_loss = reloaded(**batch).loss.item()
        if not abs(actual_loss - expected_loss) < 0.02:
            raise ValueError(f'Reload mismatch: {actual_loss} vs {expected_loss}')
        if rank == 0:
            report.update(batch_reload_passed=report['nonzero_gradient'], saved_loss=expected_loss, reloaded_loss=actual_loss)
            write_json(out / 'result.json', report)
