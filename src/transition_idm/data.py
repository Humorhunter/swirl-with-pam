"""Separate causal and posterior interfaces for Liquid text IDM continued-SFT."""
from pathlib import Path
import json
import torch
from .contract import canonical,completion,history_view
from .extract import extract


def prompt_text(view):
    return ('\nDescribe visual patch displacements at the requested times. Image ROI coordinates: x right, y down, '
        'positions and displacements in ROI fractions. Patch IDs are not object identities. '
        'Return JSON {"version":1,"dt":[...],"tracks":[{"id":"p0","delta":[[dx,dy],null]}]}. '
        'Delta is measured from the last history frame; null means correspondence unknown. No force/contact claims. '
        +'Context: '+canonical({k:view[k] for k in ('coordinates','camera','timestamps','anchors','requested_dt')})+'\nAnswer:')


def sequence(tok,history_codes,view,future_codes=None,target=None,max_length=6144):
    boi,eoi=(tok.encode(t,add_special_tokens=False)[0] for t in ('<boi>','<eoi>'))
    ids=[tok.bos_token_id]
    frames=list(history_codes)+([] if future_codes is None else list(future_codes))
    for frame in frames:
        v=torch.as_tensor(frame).flatten().tolist()
        if len(v)!=1024 or min(v)<256000 or max(v)>=264192:raise ValueError('Invalid VQ frame')
        ids+=[boi]+v+[eoi]
    mode='Infer the observed transition from history and target images.' if future_codes is not None else 'Predict the transition using history only.'
    ids+=tok.encode('\n'+mode+prompt_text(view),add_special_tokens=False);at=len(ids);labels=[-100]*at
    if target is not None:
        z=tok.encode(canonical(target),add_special_tokens=False)+[tok.eos_token_id]
        ids+=z;labels+=z
    if len(ids)>max_length:raise ValueError(f'No truncation allowed: {len(ids)} > {max_length}')
    return {'input_ids':torch.tensor(ids),'labels':torch.tensor(labels),'prompt_length':at}


class TransitionDataset:
    def __init__(self,manifest,source_root,tok,split,role='posterior',allow_weak=False):
        if role not in ('posterior','causal'):raise ValueError('Explicit role required')
        self.rows=[json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
        scenes={}
        for r in self.rows:
            sid=(r['record']['dataset'],r['record']['scene_id']);s=r['record']['split']
            if sid in scenes and scenes[sid]!=s:raise ValueError('Scene leakage')
            scenes[sid]=s
        self.rows=[r for r in self.rows if r['record']['split']==split]
        if not self.rows:raise ValueError('Empty split')
        if not allow_weak and any(not r['record']['provenance']['independent_human_review'] for r in self.rows):
            raise ValueError('Unreviewed weak labels require explicit allow_weak=True; not verified physical supervision')
        self.root,self.tok,self.role=Path(source_root),tok,role
    def __len__(self):return len(self.rows)
    def codes(self,paths):return [torch.load(self.root/p,weights_only=True,map_location='cpu') for p in paths]
    def inputs(self,i):
        row=self.rows[i]['source'];stored=self.rows[i]['record'];roi=stored['frames'][0]['roi_xyxy']
        # Re-extract history rather than trusting target-bearing cached measurements.
        record=extract(row,self.root,roi,history_only=True,settings=stored['provenance']['extractor'],camera=stored['camera']['assumption'])
        view=history_view(record);view['requested_dt']=[round(t-row['timestamps'][len(row['history_rgb'])-1],6) for t in row['timestamps'][len(row['history_rgb']):]]
        return sequence(self.tok,self.codes(row['history_vq']),view)
    def __getitem__(self,i):
        entry=self.rows[i];row=entry['source'];record=entry['record'];view=history_view(record)
        return sequence(self.tok,self.codes(row['history_vq']),view,
            self.codes(row['target_vq']) if self.role=='posterior' else None,completion(record))
