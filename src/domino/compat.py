"""Fail before training; never resize pretrained visual embeddings."""
import json
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps

from .data import sha256


def check_compatibility(tokenizer, config, dataset, vae_path, model=None):
    v = dataset.vq
    params = yaml.safe_load((Path(vae_path) / 'vqgan.yaml').read_text())['model']['params']
    ckpt = Path(vae_path) / 'vqgan.ckpt'
    if not ckpt.is_file():
        raise FileNotFoundError(f'Missing VQ checkpoint: {ckpt}')
    if len(tokenizer) != v['vocab_offset'] or config.vocab_size != v['expected_range'][1]:
        raise ValueError('Text vocabulary / visual offset / model vocabulary mismatch; no automatic resize')
    if params['n_embed'] != dataset.end - dataset.offset or params['ddconfig']['resolution'] != 512:
        raise ValueError('VQ codebook or image resolution mismatch')
    grid = 512 // 2 ** (len(params['ddconfig']['ch_mult']) - 1)
    if grid * grid != dataset.frame_tokens:
        raise ValueError('VQ spatial token count mismatch')
    special = {'boi': dataset.boi, 'eoi': dataset.eoi, 'bos': tokenizer.bos_token_id,
               'eos': tokenizer.eos_token_id, 'pad': tokenizer.pad_token_id}
    if any(x is None or not 0 <= x < dataset.offset for x in special.values()):
        raise ValueError('Invalid special token IDs')
    if len(set(special.values())) != len(special):
        raise ValueError('Special token IDs overlap')
    for k in ('bos', 'eos', 'pad'):
        if getattr(config, k + '_token_id') != special[k]:
            raise ValueError('Model/tokenizer special token mismatch: ' + k)
    embeddings = None
    if model is not None:
        embeddings = [model.get_input_embeddings().weight.shape[0], model.get_output_embeddings().weight.shape[0]]
        if embeddings != [config.vocab_size] * 2:
            raise ValueError(f'Input/output embedding mismatch: {embeddings}')
    if dataset.max_length > config.max_position_embeddings:
        raise ValueError('Configured sequence length exceeds model position limit')
    return {'text_vocabulary': len(tokenizer), 'model_vocabulary': config.vocab_size,
            'embedding_rows': embeddings, 'special_tokens': special,
            'vq_range_exclusive': [dataset.offset, dataset.end], 'tokens_per_frame': dataset.frame_tokens,
            'resolution': [512, 512], 'vq_checkpoint_sha256': sha256(ckpt),
            'vq_config_sha256': sha256(Path(vae_path) / 'vqgan.yaml')}


def load_vae(path, device):
    from image_tokenizer import ChameleonImageTokenizer
    return ChameleonImageTokenizer(str(Path(path) / 'vqgan.yaml'), str(Path(path) / 'vqgan.ckpt'), device)


def verify_encoding(dataset, vae_path, device, count=2):
    vae = load_vae(vae_path, device)
    evidence = []
    with torch.no_grad():
        for w in dataset.windows[:count]:
            row = w[0]
            p = dataset.root / row['image_from']
            with Image.open(p) as im:
                im = im.convert('RGB')
                side = max(im.size)
                # Same centered square pad and LANCZOS resize as original SWIRL.
                image = Image.new('RGB', (side, side), (122, 116, 104))
                image.paste(im, ((side-im.width)//2, (side-im.height)//2))
                image = image.resize((512, 512), Image.Resampling.LANCZOS)
            expected = torch.tensor(dataset.frame(row['run_id'], row['frame_from']))
            actual = vae.encode([image])[0].cpu() + dataset.offset
            equal = torch.equal(expected, actual)
            evidence.append({'image': row['image_from'], 'exact_token_match': equal,
                             'agreement': (expected == actual).float().mean().item()})
            if not equal:
                raise ValueError(f'Cached Dominoes encoding differs from provided VQGAN: {evidence[-1]}')
    return evidence
