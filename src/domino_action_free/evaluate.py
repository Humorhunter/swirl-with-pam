"""Fixed-seed generations, source-copy controls, and paired held-out statistics."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import LogitsProcessorList,set_seed
try:
    from skimage.metrics import structural_similarity
except ImportError:
    from ssim_compat import structural_similarity
from domino.compat import load_vae
from domino.evaluate import ImageOnly
from domino.data import write_json
from .data import collate,losses


def generation_seed(seed,transition_id):
    return (seed+int(hashlib.sha256(transition_id.encode()).hexdigest()[:8],16))%2**32


def image_metrics(source,target,prediction,mask,cfg,lpips_model=None):
    keys=['global_psnr','global_ssim','global_lpips','motion_psnr','motion_ssim','motion_lpips','background_lpips','source_copy_similarity','source_copy_rate','scene_integrity_proxy','ball_presence_proxy']
    if prediction is None:return {k:None for k in keys}|{'valid_image_rate':0,'blank_corrupt_rate':1,'failure':'decode_failed'}
    s,t,p=[np.asarray(x,dtype=np.float32)/255 for x in (source,target,prediction)]
    if p.shape!=t.shape or not np.isfinite(p).all():return image_metrics(source,target,None,mask,cfg,lpips_model)
    valid=np.zeros(mask.shape,bool);valid[112:400]=True;mask=mask.astype(bool)&valid;bg=valid & ~mask
    err=((p-t)**2).mean(-1)
    def psnr(region):
        if not region.any():return None
        mse=float(err[region].mean());return float(-10*np.log10(max(mse,1e-10)))
    _,ssim_map=structural_similarity(t,p,data_range=1.,channel_axis=2,full=True);ssim_map=ssim_map.mean(-1)
    mae=float(np.abs(p-s)[valid].mean());blank=float(p[valid].std())<cfg['blank_std_threshold']
    result={'global_psnr':psnr(valid),'global_ssim':float(ssim_map[valid].mean()),'motion_psnr':psnr(mask),
            'motion_ssim':float(ssim_map[mask].mean()) if mask.any() else None,
            'global_lpips':None,'motion_lpips':None,'background_lpips':None,
            'source_copy_similarity':1-mae,'source_copy_rate':int(mae<cfg['copy_mae_threshold']),
            'valid_image_rate':1,'blank_corrupt_rate':int(blank),'scene_integrity_proxy':None,'ball_presence_proxy':None,
            'proxy_unavailable_reason':'No validated object-presence detector; not inferred from low image loss',
            'lpips_unavailable_reason':'lpips package/weights not locally available' if lpips_model is None else None,
            'empty_motion_mask':not bool(mask.any()),'psnr_cap_db':100}
    if lpips_model is not None:
        device=next(lpips_model.parameters()).device
        with torch.no_grad():
            a=torch.from_numpy(p).permute(2,0,1).unsqueeze(0).to(device)*2-1
            b=torch.from_numpy(t).permute(2,0,1).unsqueeze(0).to(device)*2-1
            perceptual=lpips_model(a,b)
            for name,region in [('global',valid),('motion',mask),('background',bg)]:
                weights=torch.nn.functional.interpolate(torch.tensor(region,dtype=torch.float32,device=device)[None,None],size=perceptual.shape[-2:],mode='area')
                result[name+'_lpips']=float((perceptual*weights).sum()/weights.sum()) if weights.sum()>0 else None
    return result


def paired_bootstrap(left,right,key,seed=42,repetitions=2000):
    # One record per trajectory after averaging all predeclared generation seeds.
    if len({r['run_id'] for r in left})!=len(left) or len({r['run_id'] for r in right})!=len(right):
        raise ValueError('Aggregate seeds within trajectory before paired bootstrap')
    l={r['run_id']:r for r in left};r={x['run_id']:x for x in right}
    if set(l)!=set(r):raise ValueError('Paired bootstrap requires identical trajectory IDs')
    delta=[r[k][key]-l[k][key] for k in sorted(l) if l[k].get(key) is not None and r[k].get(key) is not None]
    if not delta:return {'n':0,'failed_pairs':len(l),'mean':None,'median':None,'std':None,'ci95':None}
    d=np.array(delta);rng=np.random.default_rng(seed);samples=rng.choice(d,size=(repetitions,len(d)),replace=True).mean(1)
    return {'n':len(d),'failed_pairs':len(l)-len(d),'mean':float(d.mean()),'median':float(np.median(d)),
            'std':float(d.std(ddof=1)) if len(d)>1 else None,'ci95':np.quantile(samples,[.025,.975]).tolist(),'difference':'M1-B1','resampling_unit':'trajectory'}


def load_local_lpips():
    try:
        import lpips
        # Do not download auxiliary weights during an unattended job.
        path=Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'
        if not path.exists():return None
        return lpips.LPIPS(net='alex',spatial=True).eval().to('cpu')
    except ImportError:return None


@torch.no_grad()
def generate_evaluate(model,tok,ds,cfg,out,vae_path,limit):
    out.mkdir(parents=True,exist_ok=False);model.eval();model.gradient_checkpointing_disable()
    vae=load_vae(vae_path,'cpu');lpips_model=load_local_lpips();records=[];ec=cfg['evaluation']
    selected=list(range(min(limit,len(ds))))
    write_json(out/'protocol.json',{'passive_instruction_only':True,'sample_ids':[ds.rows[i]['transition_id'] for i in selected],
        'greedy':True,'sampling_seeds':ec['generation_seeds'],'temperature':ec['temperature'],'top_p':ec['top_p'],'top_k':ec['top_k'],
        'manifest_split':ds.rows[0]['split'],'scope':'bounded engineering diagnostic; not paper test','lpips_metric':'spatial LPIPS map weighted by area-pooled region'})
    for i in selected:
        row=ds.rows[i];sample=ds[i];packed={k:v.to('cuda') for k,v in collate([sample],tok.pad_token_id).items()}
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(input_ids=packed['input_ids'],attention_mask=packed['attention_mask'],use_cache=False).logits
            _,nll,_=losses(logits,packed['labels'],packed['motion_mask'],0)
        with Image.open(ds.root/row['image_from']) as im:source=im.convert('RGB')
        with Image.open(ds.root/row['image_to']) as im:target=im.convert('RGB')
        with Image.open(ds.manifest.parent/row['motion_pixel_mask']) as im:mask=np.array(im)>0
        control=image_metrics(source,target,source,mask,ec,lpips_model)
        records.append({'transition_id':row['transition_id'],'run_id':row['run_id'],'method':'source_copy','decode':'control','seed':None,**control})
        for seed in [None]+ec['generation_seeds']:
            actual_seed=generation_seed(cfg['seed'] if seed is None else seed,row['transition_id']);set_seed(actual_seed)
            prompt=torch.tensor([sample['input_ids'][:sample['prompt_length']]],device='cuda')
            sampling={} if seed is None else {'temperature':ec['temperature'],'top_p':ec['top_p'],'top_k':ec['top_k']}
            generated=model.generate(prompt,attention_mask=torch.ones_like(prompt),min_new_tokens=1024,max_new_tokens=1024,
                do_sample=seed is not None,eos_token_id=None,forced_eos_token_id=None,pad_token_id=tok.pad_token_id,use_cache=True,
                logits_processor=LogitsProcessorList([ImageOnly(ds.offset,ds.end)]),**sampling)
            codes=generated[:,-1024:].cpu();stem=f'{row["transition_id"]}_{"greedy" if seed is None else seed}'
            torch.save(codes,out/f'{stem}.pt');prediction=None;failure=None
            try:prediction=vae.decode(codes-ds.offset)[0];prediction.save(out/f'{stem}.png')
            except (ValueError,RuntimeError) as exc:failure=str(exc)
            measured=image_metrics(source,target,prediction,mask,ec,lpips_model)
            record={'transition_id':row['transition_id'],'run_id':row['run_id'],'method':'B0' if out.name=='B0' else cfg['experiment'],'decode':'greedy' if seed is None else 'sampling',
                'seed':seed,'generation_seed':actual_seed,'target_token_nll':float(nll),'domino_count':row['domino_count'],
                'frame_from':row['frame_from'],'mask_density':row['motion']['density'],'failure':failure,'image_path':str(out/f'{stem}.png'),**measured}
            records.append(record)
            with open(out/'per_sample_metrics.jsonl','a') as f:f.write(json.dumps(record)+'\n')
    write_json(out/'source_copy_metrics.json',[r for r in records if r['method']=='source_copy'])
    numeric=[k for k,v in records[-1].items() if isinstance(v,(float,int)) and k not in ('seed','generation_seed','frame_from','domino_count')]
    aggregate={}
    for mode in ('greedy','sampling','control'):
        group=[r for r in records if r['decode']==mode]
        aggregate[mode]={}
        for key in numeric:
            values=[r[key] for r in group if isinstance(r.get(key),(float,int))]
            aggregate[mode][key]={'mean':float(np.mean(values)) if values else None,'median':float(np.median(values)) if values else None,'n':len(values),'failed':len(group)-len(values)}
    write_json(out/'aggregate_metrics.json',aggregate)
    del vae,lpips_model
    model.train()
