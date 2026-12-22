"""Fixed passive interface. Target-derived masks are loss-only tensors."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from domino.data import DominoDataset, collate as legacy_collate, read_jsonl

PASSIVE = 'Continue the scene according to its existing physical dynamics, without introducing external actions, camera changes, or new objects.'


def difference(source, target):
    a,b=np.asarray(source,dtype=np.float32),np.asarray(target,dtype=np.float32)
    if a.shape!=b.shape or a.shape!=(512,512,3):raise ValueError('Expected aligned RGB 512 square frames')
    return np.abs(a-b).mean(axis=-1)/255


def motion_mask(source,target,cfg):
    if cfg['threshold'] is None:raise ValueError('Freeze train-only threshold before using masks')
    diff=difference(source,target);valid=np.zeros(diff.shape,bool)
    x0,y0,x1,y1=cfg['valid_image_region_xyxy'];valid[y0:y1,x0:x1]=True
    mask=(diff>cfg['threshold']) & valid
    labels,n=ndimage.label(mask)
    if n:
        sizes=np.bincount(labels.ravel());keep=sizes>=cfg['minimum_component_size'];keep[0]=False
        mask=keep[labels]
    radius=cfg['dilation_radius']
    if radius:
        yy,xx=np.ogrid[-radius:radius+1,-radius:radius+1]
        mask=ndimage.binary_dilation(mask,structure=xx*xx+yy*yy<=radius*radius) & valid
    density=float(mask.sum()/valid.sum());lo,hi=cfg['density_bounds']
    reason='empty' if not mask.any() else 'below_density_bound' if density<lo else 'above_density_bound' if density>hi else None
    return mask,{'density':density,'anomaly':reason,'valid_pixels':int(valid.sum())}


def pool_mask(mask,grid=32):
    h,w=mask.shape
    if h%grid or w%grid:raise ValueError('Mask shape must divide into the VQ grid')
    return mask.reshape(grid,h//grid,grid,w//grid).max(axis=(1,3)).reshape(-1).astype(np.float32)


class ActionFreeDataset(DominoDataset):
    def __init__(self,root,manifest,tokenizer,max_length=4096,limit=None):
        self.root=Path(root);self.manifest=Path(manifest);self.tokenizer=tokenizer;self.max_length=max_length
        self.rows=read_jsonl(manifest)
        if limit:self.rows=self.rows[:limit]
        self.vq=json.loads((self.root/'vq_tokens/vq_tokens.done.json').read_text())['vq_model']
        self.offset=self.vq['vocab_offset'];self.end=self.vq['expected_range'][1];self.frame_tokens=self.vq['tokens_per_image']
        self.boi,self.eoi=[self.special(x) for x in ('<boi>','<eoi>')]
        if self.frame_tokens!=1024:raise ValueError('Stage 1 requires 1024 VQ tokens')

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index];prompt=[self.tokenizer.bos_token_id]
        prompt += [self.boi]+self.frame(row['run_id'],row['frame_from'])+[self.eoi]
        prompt += self.tokenizer.encode('\n'+PASSIVE+'\n',add_special_tokens=False)+[self.boi]
        future=self.frame(row['run_id'],row['frame_to']);ids=prompt+future+[self.eoi]
        if len(ids)>self.max_length:raise ValueError('No silent truncation')
        mask=np.load(self.manifest.parent/row['motion_token_mask'],allow_pickle=False)
        if mask.shape!=(1024,) or not np.isin(mask,[0,1]).all():raise ValueError('Invalid motion token mask')
        return {'input_ids':ids,'labels':[-100]*len(prompt)+future+[-100],
                'motion_mask':[0.0]*len(prompt)+mask.tolist()+[0.0],
                'prompt_length':len(prompt),'transition_id':row['transition_id'],'run_id':row['run_id']}


def collate(batch,pad_id):
    result=legacy_collate(batch,pad_id)
    result['motion_mask']=torch.nn.utils.rnn.pad_sequence([torch.tensor(x['motion_mask']) for x in batch],batch_first=True,padding_value=0)
    return result


def paired_config(baseline,motion):
    ignored={'experiment','lambda_motion'}
    if {k:v for k,v in baseline.items() if k not in ignored}!={k:v for k,v in motion.items() if k not in ignored}:
        raise ValueError('Paired configurations differ beyond loss')
    if baseline['lambda_motion']!=0 or motion['lambda_motion'] not in (.5,1.,2.):raise ValueError('Invalid paired lambda')
    if baseline['lambda_selection_split']!='val':raise ValueError('Test must not select lambda')


def losses(logits,labels,motion_mask,lambda_motion):
    """Next-token alignment; only target VQ positions enter either loss."""
    targets=labels[:,1:];valid=targets!=-100;mask=motion_mask[:,1:][valid]
    if not valid.any():raise ValueError('No supervised target tokens')
    ce=torch.nn.functional.cross_entropy(logits[:,:-1][valid].float(),targets[valid],reduction='none')
    global_loss=ce.mean();motion_loss=(ce*mask).sum()/mask.sum().clamp_min(1)
    return global_loss+lambda_motion*motion_loss,global_loss,motion_loss
