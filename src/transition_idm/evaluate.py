"""Candidate sensitivity and field-level weak-reference metrics, not physics scores."""
import copy
import numpy as np
from .contract import completion,history_view,validate_completion


def compare(record,pred):
    ref=completion(record);view=history_view(record)
    try:validate_completion(pred,view)
    except (ValueError,KeyError,TypeError):return {'valid':False,'displacement_mae':None,'supported_pairs':0}
    errors=[];missing=0;unverified=0;stationary=[];moving=[]
    for a,b in zip(ref['tracks'],pred['tracks']):
        for truth,guess in zip(a['delta'],b['delta']):
            if truth is None:
                unverified+=int(guess is not None);continue
            if guess is None:missing+=1;continue
            err=float(np.abs(np.asarray(truth)-guess).mean());errors.append(err)
            (moving if np.linalg.norm(truth)>.003 else stationary).append(err)
    return {'valid':True,'displacement_mae':float(np.mean(errors)) if errors else None,
        'moving_mae':float(np.mean(moving)) if moving else None,'stationary_mae':float(np.mean(stationary)) if stationary else None,
        'supported_pairs':len(errors),'missing_predictions':missing,'predictions_without_reference_support':unverified,
        'reference_kind':'automatic_weak_track; not independent accuracy or physical consistency'}


def negatives(record,threshold=.006):
    """Semantically distinct counter-descriptions only where measured evidence supports a difference."""
    ref=completion(record);out=[]
    active=[(i,j) for i,t in enumerate(ref['tracks']) for j,d in enumerate(t['delta']) if d is not None and np.linalg.norm(d)>threshold]
    if active:
        c=copy.deepcopy(ref)
        for i,j in active:c['tracks'][i]['delta'][j]=[0.,0.]
        out.append({'kind':'copy_last','completion':c})
        i,j=max(active,key=lambda ij:np.linalg.norm(ref['tracks'][ij[0]]['delta'][ij[1]]))
        c=copy.deepcopy(ref);c['tracks'][i]['delta'][j]=[-v for v in c['tracks'][i]['delta'][j]]
        out.append({'kind':'wrong_direction','completion':c})
    for i,t in enumerate(ref['tracks']):
        if len(t['delta'])==2 and all(d is not None for d in t['delta']) and np.linalg.norm(np.subtract(*t['delta']))>threshold:
            c=copy.deepcopy(ref);c['tracks'][i]['delta'].reverse();out.append({'kind':'wrong_horizon_assignment','completion':c});break
    for i in range(len(ref['tracks'])):
        for j in range(i+1,len(ref['tracks'])):
            a,b=ref['tracks'][i]['delta'],ref['tracks'][j]['delta']
            if all(d is not None for d in a+b) and np.max(np.abs(np.asarray(a)-b))>threshold:
                c=copy.deepcopy(ref);c['tracks'][i]['delta'],c['tracks'][j]['delta']=b,a
                out.append({'kind':'wrong_track_assignment','completion':c});return out
    return out
