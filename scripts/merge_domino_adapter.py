#!/usr/bin/env python3
"""Optional explicit merge. Default training only saves adapters."""
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--adapter_path', required=True)
    p.add_argument('--output_dir', required=True)
    a = p.parse_args()
    if Path(a.output_dir).exists():
        raise ValueError('Merge destination must be new')
    model = AutoModelForCausalLM.from_pretrained(a.model_path, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter_path).merge_and_unload()
    model.save_pretrained(a.output_dir)
    AutoTokenizer.from_pretrained(a.adapter_path).save_pretrained(a.output_dir)
