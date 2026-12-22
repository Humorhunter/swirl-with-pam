"""Finite, detached caption audit. No training, pseudolabel acceptance, or GRPO resume."""
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from .protocol import select_pairs

BAD_GPU = 'GPU-aa132e2c-447d-956e-bb3e-9264bccbbdc1'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def update(out, **fields):
    path = out / 'RUN_STATUS.json'
    status = json.loads(path.read_text())
    status.update(updated_at=now(), **fields)
    write(path, status)
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def gallery(out, records):
    body = ['<!doctype html><meta charset="utf-8"><title>Natural language IDM audit</title>',
            '<h1>自然语言 IDM：未审核的模型输出</h1>',
            '<p>外部 SFT 权重的 IDM 训练来源未知；这些文字尚不能作为训练标签或物理正确性证据。</p>']
    for record in records:
        body.append('<h2>' + html.escape(record['sample_id'] + ' / ' + record['variant']) + '</h2>')
        for name in record['images']:
            body.append(f'<img width="384" src="{html.escape(name, quote=True)}">')
        body.append('<p>' + html.escape(record['text']) + '</p>')
    (out / 'review.html').write_text('\n'.join(body))


def worker(out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed
    from .protocol import posterior_sequence, PlainTextOnly, END
    cfg = json.loads((out / 'config.json').read_text())
    try:
        for name, expected in cfg['input_hashes'].items():
            if digest(Path(name)) != expected:
                raise ValueError('Input changed: ' + name)
        torch.set_num_threads(4); set_seed(cfg['seed'])
        if torch.cuda.device_count() != 1:
            raise ValueError('Exactly one visible GPU required')
        torch.cuda.set_per_process_memory_fraction(
            30000 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
        update(out, status='running', stage='loading_model')
        tokenizer = AutoTokenizer.from_pretrained(cfg['model'], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(cfg['model'], torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', low_cpu_mem_usage=True, local_files_only=True).cuda().eval()
        model.requires_grad_(False); model.config.use_cache = True
        if model.config.vocab_size != END:
            raise ValueError('Unexpected VQ vocabulary')
        records = []
        for index, item in enumerate(cfg['items']):
            start = time.monotonic()
            frames = [torch.load(out / path, weights_only=True, map_location='cpu') for path in item['vq']]
            sample = posterior_sequence(tokenizer, *frames)
            prompt = sample['input_ids'][None].cuda()
            with torch.inference_mode():
                result = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                    do_sample=False, max_new_tokens=128, use_cache=True, logits_to_keep=1,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                    logits_processor=LogitsProcessorList([PlainTextOnly(tokenizer)]))
            tokens = result[0, prompt.shape[1]:].tolist()
            record = item | dict(text=tokenizer.decode(tokens, skip_special_tokens=True),
                token_ids=tokens, generated_tokens=len(tokens), prompt_tokens=prompt.shape[1],
                ended_with_eos=bool(tokens and tokens[-1] == tokenizer.eos_token_id),
                seconds=time.monotonic()-start, review_status='unreviewed', approved_for_sft=False)
            records.append(record)
            with (out / 'descriptions.jsonl').open('a') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            gallery(out, records)
            update(out, stage='caption_audit', completed_items=index+1, total_items=len(cfg['items']),
                last_text=record['text'], peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        write(out / 'RESULTS.json', dict(completed=True, items=len(records),
            independently_reviewed=0, verified_idm_checkpoint=False, approved_training_labels=0,
            physics_verified=False, grpo_allowed=False, unique_texts=len({r['text'] for r in records})))
        update(out, status='completed', stage='awaiting_semantic_review', finished_at=now(),
            next_step='Review forward/copy/reverse captions against images before any natural-language SFT.')
    except BaseException as exc:
        update(out, status='failed', error=repr(exc)); traceback.print_exc(); raise


def launch(out, model, data):
    # One resource snapshot; no polling queue, no process interference.
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    resources = [line.split(', ') for line in raw.strip().splitlines()]
    eligible = [r for r in resources if r[1] != BAD_GPU and int(r[2]) >= 34096]
    if not eligible:
        raise RuntimeError('No GPU with 34096 MiB free; nothing launched')
    gpu = min(eligible, key=lambda r: (int(r[3]), -int(r[2])))
    rows = [json.loads(line) for line in (data / 'manifest.jsonl').read_text().splitlines() if line.strip()]
    pairs = select_pairs(rows)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'inputs').mkdir(); (out / 'code').mkdir()
    shutil.copytree(Path(__file__).parent, out / 'code/natural_language_idm',
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(Path(__file__).parents[1] / 'utils.py', out / 'code/utils.py')
    items = []
    for index, row in enumerate(pairs):
        images, vq = [], []
        for side, rgb, codes in [('source', row['history_rgb'][-1], row['history_vq'][-1]),
                                  ('target', row['target_rgb'][0], row['target_vq'][0])]:
            image_path, vq_path = f'inputs/{index}_{side}.png', f'inputs/{index}_{side}.pt'
            shutil.copyfile(data / rgb, out / image_path); shutil.copyfile(data / codes, out / vq_path)
            images.append(image_path); vq.append(vq_path)
        item = dict(sample_id=row['sample_id'], scene_id=row['scene_id'], split=row['split'],
            images=images, vq=vq, variant='forward', source_frame=row['frames'][2],
            target_frame=row['frames'][3], dt=row['timestamps'][3]-row['timestamps'][2])
        items.append(item)
        if index == 0:
            items.append(item | dict(variant='copy', images=images[:1]*2, vq=vq[:1]*2,
                                     target_frame=item['source_frame'], dt=0))
            items.append(item | dict(variant='reverse', images=images[::-1], vq=vq[::-1],
                                     source_frame=item['target_frame'], target_frame=item['source_frame'], dt=-item['dt']))
    cfg = dict(model=str(model), data=str(data), seed=42, items=items,
        model_provenance='User-supplied Liquid_7B-sft archive; native IDM training and overlap unknown',
        verified_idm_checkpoint=False, decode=dict(greedy=True, max_new_tokens=128, use_cache=True,
            text_only_mask=True), training=False, grpo_allowed=False, gpu=int(gpu[0]), gpu_uuid=gpu[1],
        launch_free_mib=int(gpu[2]), allocator_cap_mib=30000,
        input_hashes={str(p): digest(p) for p in [data / 'manifest.jsonl', model / 'config.json',
            model / 'tokenizer.json', *sorted((out / 'inputs').glob('*'))]})
    write(out / 'config.json', cfg)
    write(out / 'code_hashes.json', {str(p.relative_to(out/'code')): digest(p) for p in (out/'code').rglob('*.py')})
    write(out / 'RUN_STATUS.json', dict(status='prepared', created_at=now(), output=str(out),
        config=str(out/'config.json'), log=str(out/'run.log'), gpu=int(gpu[0]), gpu_uuid=gpu[1],
        training_started=False, grpo_started=False, total_items=len(items)))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu[1], PYTHONPATH=str(out/'code'), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')
    with (out/'run.log').open('ab', buffering=0) as log:
        child = subprocess.Popen([sys.executable, '-m', 'natural_language_idm.audit', '--out', str(out), '--worker'],
            env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    # Worker owns RUN_STATUS after launch; separate launcher record avoids write races.
    write(out/'LAUNCH.json', dict(pid=child.pid, session=child.pid, gpu=int(gpu[0]), started_at=now(),
                                log=str(out/'run.log'), output=str(out)))
    print((out/'LAUNCH.json').read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model', type=Path, default=Path('/villa/huangyt24-srt/swirl/rlwm-checkpoints/Liquid_7B-sft-domino/final'))
    parser.add_argument('--data', type=Path, default=Path('outputs/domino_temporal_v3/20260920T145152Z/data'))
    args = parser.parse_args()
    if args.worker:
        update(args.out, pid=os.getpid(), session=os.getsid(0)); worker(args.out)
    else:
        launch(args.out.resolve(), args.model.resolve(), args.data.resolve())


if __name__ == '__main__':
    main()
