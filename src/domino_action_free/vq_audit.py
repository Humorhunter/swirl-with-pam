"""Real encoder spatial audit; can run on CPU before reserving a training GPU."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from domino.compat import load_vae
from domino.data import read_jsonl,write_json,sha256
from .data import difference,pool_mask


def prepare_image(image):
    image=image.convert('RGB');side=max(image.size);square=Image.new('RGB',(side,side),(122,116,104))
    square.paste(image,((side-image.width)//2,(side-image.height)//2))
    return square.resize((512,512),Image.Resampling.LANCZOS)


def audit(vae_path,data_root,data_dir,out,device='cpu'):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    vae=load_vae(vae_path,device);model=vae.tokenizer._vq_model;captured=[]
    hook=model.quantize.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().cpu()))
    base=Image.new('RGB',(1920,1080),(128,128,128));changed=base.copy()
    ImageDraw.Draw(changed).rectangle((256,192,511,383),fill=(240,32,32))
    images=[prepare_image(base),prepare_image(changed)];tokens=[];checks=[]
    with torch.no_grad():
        for image in images:
            captured.clear();encoded=vae.encode([image])[0].reshape(-1).cpu();z=captured[-1]
            if z.shape[-2:]!=(32,32) or encoded.shape!=(1024,):raise ValueError('Unexpected actual VQ grid')
            embeddings=model.quantize.embedding.weight.detach().cpu()
            for y,x in [(0,1),(5,9),(9,5),(12,6),(20,23),(31,30)]:
                nearest=int(((embeddings-z[0,:,y,x])**2).sum(1).argmin())
                if int(encoded[y*32+x])!=nearest:raise ValueError('Actual quantizer indices are not verified row-major')
                checks.append({'y':y,'x':x,'flat_index':y*32+x,'nearest_code':nearest})
            tokens.append(encoded)
        row=read_jsonl(Path(data_dir)/'smoke8.jsonl')[0]
        with Image.open(Path(data_root)/row['image_from']) as real:prepared=prepare_image(real)
        cached=torch.load(Path(data_root)/row['vq_from'],map_location='cpu',weights_only=True)
        actual=vae.encode([prepared])[0].reshape(-1).cpu()+256000
        exact=torch.equal(cached,actual);agreement=float((cached==actual).float().mean())
        if device.startswith('cuda') and not exact:raise ValueError('Real preprocessed RGB/cache mismatch on CUDA')
    hook.remove()
    changed_codes=(tokens[0]!=tokens[1]).numpy().reshape(32,32)
    mask=difference(*images)>8/255;pooled=pool_mask(mask).reshape(32,32).astype(bool)
    local=int((changed_codes & pooled).sum())
    if not local:raise ValueError('Known local patch produced no local code changes')
    for name,image in zip(('source','target'),images):image.save(out/f'{name}.png')
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'pixel_mask.png')
    Image.fromarray(pooled.astype(np.uint8)*255).save(out/'token_mask.png')
    Image.fromarray(changed_codes.astype(np.uint8)*255).save(out/'changed_codes.png')
    report={'passed':True,'device':device,'grid':[32,32],'index_order':'row-major verified by spatial latent/codebook nearest-neighbor checks',
        'coordinate_checks':checks,'synthetic_changed_tokens':int(changed_codes.sum()),'changed_tokens_in_patch':local,
        'encoder_receptive_field_note':'Changes outside the local patch are permitted by convolution/attention receptive fields; RGB mask is a spatial loss weight, not exact code-change segmentation.',
        'real_cache_exact_match':exact,'real_cache_token_agreement':agreement,'cuda_cache_gate_required':not device.startswith('cuda'),
        'cache_note':'CPU and CUDA encoder arithmetic may select different nearest codes; every GPU worker must independently pass exact CUDA cache verification before training.',
        'real_sample':row['transition_id'],'preprocessing':'RGB -> centered square pad (122,116,104) -> 512 LANCZOS; cached 512 frames unchanged',
        'vq_sha256':sha256(Path(vae_path)/'vqgan.ckpt')}
    write_json(out/'mapping_validation.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--vae',required=True);p.add_argument('--data-root',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    audit(a.vae,a.data_root,a.data_dir,a.output,a.device)
