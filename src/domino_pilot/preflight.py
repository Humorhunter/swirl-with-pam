"""Verify staged hashes, causal labels and exact CUDA VQ cache agreement."""
import argparse
import gc
import json
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoTokenizer
from domino.data import sha256,write_json
from domino.compat import load_vae
from .data import DominoSequence


def verify_vq(ds,vae_path,count=2):
    vae=load_vae(vae_path,'cuda');evidence=[]
    with torch.inference_mode():
        for i in range(count):
            row=ds.rows[i*5]
            with Image.open(ds.root/row['history_rgb'][0]) as im:
                image=im.convert('RGB')
            if image.size!=(512,512):raise ValueError('Unexpected image size')
            actual=vae.encode([image])[0].cpu().flatten()+256000
            cached=ds.tokens([row['history_vq'][0]])[0]
            record=dict(scene=row['scene_id'],exact_match=torch.equal(actual,cached),agreement=float((actual==cached).float().mean()))
            evidence.append(record)
            if not record['exact_match']:raise ValueError('CUDA VQ cache mismatch: '+str(record))
    del vae;gc.collect();torch.cuda.empty_cache()
    return evidence


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);a=p.parse_args();root=Path(a.data)
    torch.cuda.set_per_process_memory_fraction(8000*1024**2/torch.cuda.get_device_properties(0).total_memory)
    tokenizer=AutoTokenizer.from_pretrained('/villa/wanghao26/models/domino_swirl_fdm')
    hashes=json.loads((root/'file_hashes.json').read_text())
    for name,expected in hashes.items():
        if sha256(root/name)!=expected:raise ValueError('Changed staged file: '+name)
    lengths=[]
    for split in ('train','val','dev'):
        ds=DominoSequence(root,split,tokenizer)
        for i in range(len(ds)):
            sample=ds[i]
            if int((sample['labels']!=-100).sum())!=2048 or not bool((sample['labels'][:sample['prompt_length']]==-100).all()):raise ValueError('Label leakage')
            if [int(sample['input_ids'][p]) for p in sample['boi_positions']]!=[tokenizer.encode('<boi>',add_special_tokens=False)[0]]*2:raise ValueError('Wrong target BOI positions')
            lengths.append(len(sample['input_ids']))
    ds=DominoSequence(root,'train',tokenizer)
    evidence=verify_vq(ds,'/villa/huangyt24-srt/swirl/vision_tokenizers/chameleon')
    write_json(root/'preflight.json',dict(passed=True,checked_files=len(hashes),checked_windows=len(lengths),
        max_length=max(lengths),min_length=min(lengths),target_labels=2048,vq_encoding=evidence,
        note='CUDA exact agreement required; CPU quantization may differ, as documented in the existing Stage1 VQ audit.'))
    print('PREFLIGHT PASSED',flush=True)


if __name__=='__main__':main()
