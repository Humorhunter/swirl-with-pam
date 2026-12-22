"""CPU reference adapter: forward/backward checked image feature tracks.

This extracts visual-patch evidence, not semantic objects, pose or contact.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np
from .contract import VERSION,validate

DEFAULTS=dict(max_corners=256,quality_level=.01,min_distance_px=7,
              fb_max_px=1.,patch_error_max=20.,min_history_motion_px=.75,
              max_entities=4,anchor_separation_px=24)


def track_arrays(images,history_count,settings=None):
    cfg=DEFAULTS|dict(settings or {});cv2.setNumThreads(1);cv2.setRNGSeed(42)
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) if im.ndim==3 else im for im in images]
    shape=gray[0].shape
    if any(g.shape!=shape for g in gray):raise ValueError('Image dimensions changed')
    mask=np.zeros(shape,np.uint8);margin=min(12,min(shape)//4);mask[margin:-margin,margin:-margin]=255
    initial=cv2.goodFeaturesToTrack(gray[0],mask=mask,maxCorners=cfg['max_corners'],qualityLevel=cfg['quality_level'],minDistance=cfg['min_distance_px'])
    if initial is None:return []
    n=len(initial);xy=np.full((len(gray),n,2),np.nan);xy[0]=initial[:,0];quality=np.zeros((len(gray),n));quality[0]=1.
    alive=np.ones(n,dtype=bool)
    def advance(i):
        idx=np.flatnonzero(alive)
        if not len(idx):return
        prev=xy[i-1,idx].astype(np.float32).reshape(-1,1,2)
        kw=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
        nxt,ok,err=cv2.calcOpticalFlowPyrLK(gray[i-1],gray[i],prev,None,**kw)
        if nxt is None:alive[idx]=False;return
        back,bok,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[i-1],nxt,None,**kw)
        if back is None:alive[idx]=False;return
        fb=np.linalg.norm(back[:,0]-prev[:,0],axis=1);p=nxt[:,0]
        good=(ok[:,0]>0)&(bok[:,0]>0)&np.isfinite(fb)&(fb<=cfg['fb_max_px'])&(err[:,0]<=cfg['patch_error_max'])
        good&=(p[:,0]>=0)&(p[:,0]<shape[1])&(p[:,1]>=0)&(p[:,1]<shape[0])
        xy[i,idx[good]]=p[good];quality[i,idx[good]]=np.clip(1-fb[good]/cfg['fb_max_px'],0,1)
        alive[idx[~good]]=False
    for i in range(1,history_count):advance(i)
    # All identity/anchor choices are frozen BEFORE any future image is tracked.
    candidates=np.flatnonzero(alive)
    motion=np.linalg.norm(xy[history_count-1]-xy[0],axis=1)
    order=sorted(candidates,key=lambda j:(-float(motion[j]) if motion[j]>=cfg['min_history_motion_px'] else 0,int(j)))
    selected=[]
    for j in order:
        if all(np.linalg.norm(xy[history_count-1,j]-xy[history_count-1,k])>=cfg['anchor_separation_px'] for k in selected):selected.append(j)
        if len(selected)==cfg['max_entities']:break
    for i in range(history_count,len(gray)):advance(i)
    result=[]
    for num,j in enumerate(selected):
        states=[]
        for i in range(len(gray)):
            known=np.isfinite(xy[i,j]).all()
            p=(xy[i,j]/[shape[1],shape[0]]).tolist() if known else None
            states.append({'frame_index':i,'position':p,'status':'tracked' if known else 'unknown',
                'quality':float(quality[i,j]),'evidence':{'method':'shi_tomasi' if i==0 else 'lk_forward_backward',
                    'frame_indices':[0] if i==0 else [i-1,i],
                    'thresholds':{'fb_max_px':cfg['fb_max_px'],'patch_error_max':cfg['patch_error_max']}}})
        result.append({'id':f'p{num}','kind':'visual_patch','identity_scope':'clip','states':states,
                       'orientation':None,'history_motion_pixels':float(motion[j])})
    return result


def extract(row,root,roi,history_only=False,settings=None,camera='static'):
    """Dataset adapter only needs RGB paths/times; inference never opens target files."""
    root=Path(root);cut=len(row['history_rgb']);paths=list(row['history_rgb'])
    if not history_only:paths+=list(row['target_rgb'])
    times=row['timestamps'][:len(paths)];images=[];frames=[]
    x0,y0,x1,y1=roi
    for i,path in enumerate(paths):
        full=root/path;raw=full.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None or not (0<=x0<x1<=im.shape[1] and 0<=y0<y1<=im.shape[0]):raise ValueError('Invalid image/ROI')
        images.append(cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2RGB))
        frames.append({'path':str(full.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'roi_xyxy':list(roi)})
    result={'schema_version':VERSION,'dataset':row.get('dataset','unspecified'),'sample_id':row['sample_id'],
        'scene_id':row['scene_id'],'split':row['split'],'history_count':cut,'timestamps':times,'frames':frames,
        'coordinates':{'system':'image_roi','axes':'x_right_y_down','position_unit':'roi_fraction','time_unit':'seconds'},
        'camera':{'assumption':camera,'source':'explicit dataset adapter setting; no world-coordinate claim'},
        'entities':track_arrays(images,cut,settings),
        'unobserved':{'mass':None,'force':None,'contact':None,'world_velocity':None},
        'provenance':{'anchors_selected_from':'history_only','target_evidence':'none' if history_only else 'observed_future_rgb',
                      'label_status':'automatic_weak_evidence','quality_is_calibrated_probability':False,
                      'independent_human_review':False,'extractor':DEFAULTS|dict(settings or {})}}
    return validate(result)
