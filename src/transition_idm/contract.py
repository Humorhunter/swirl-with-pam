"""Normalized 2D tracks are observations, never inferred physical ground truth."""
import copy
import json
import math

VERSION='visual-transition-1.0'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def validate(record):
    if record['schema_version']!=VERSION:raise ValueError('Unknown schema')
    if record['coordinates']!={'system':'image_roi','axes':'x_right_y_down','position_unit':'roi_fraction','time_unit':'seconds'}:
        raise ValueError('Unspecified/unsupported coordinate convention')
    times=record['timestamps'];cut=record['history_count']
    if not 2<=cut<=len(times) or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('Invalid observation times')
    if len(record['frames'])!=len(times):raise ValueError('Image/time mismatch')
    if record['camera']['assumption'] not in ('static','unknown'):raise ValueError('Camera assumption required')
    ids=set()
    for e in record['entities']:
        if e['id'] in ids:raise ValueError('Duplicate track identity')
        ids.add(e['id'])
        if e['kind'] not in ('visual_patch','object'):raise ValueError('Unknown entity kind')
        if e['identity_scope']!='clip':raise ValueError('Only clip-local identities supported')
        if e['kind']=='object' and not e.get('object_identity_evidence'):raise ValueError('Object identity needs evidence')
        if len(e['states'])!=len(times):raise ValueError('Missing time step')
        for i,s in enumerate(e['states']):
            if s['frame_index']!=i:raise ValueError('Misordered states')
            if s['status'] not in ('tracked','unknown'):raise ValueError('Tracking loss does not imply disappearance')
            pos=s['position']
            if s['status']=='unknown' and pos is not None:raise ValueError('Unknown state has coordinates')
            if s['status']=='tracked':
                if pos is None or len(pos)!=2 or any(not math.isfinite(v) or not 0<=v<=1 for v in pos):raise ValueError('Invalid normalized position')
                if not s['evidence']:raise ValueError('Missing observation evidence')
            if not math.isfinite(s['quality']) or not 0<=s['quality']<=1:raise ValueError('Invalid tracker quality')
        if e['orientation'] is not None and not e.get('orientation_evidence'):raise ValueError('Orientation needs evidence')
    if any(record['unobserved'].get(k) is not None for k in ('mass','force','contact','world_velocity')):
        raise ValueError('RGB track adapter cannot invent physical properties')
    if record['provenance']['anchors_selected_from']!='history_only':raise ValueError('Future-selected identities leak')
    return record


def completion(record):
    """Compact compositional target; numeric displacement rather than three canned labels."""
    validate(record);cut=record['history_count'];anchor=cut-1
    tracks=[]
    for e in record['entities']:
        p=e['states'][anchor]['position'];ds=[]
        for state in e['states'][cut:]:
            q=state['position']
            ds.append(None if p is None or q is None else [round(q[i]-p[i],3) for i in range(2)])
        tracks.append({'id':e['id'],'delta':ds})
    return {'version':1,'dt':[round(t-record['timestamps'][anchor],6) for t in record['timestamps'][cut:]],'tracks':tracks}


def history_view(record):
    """Allow-list projection: target paths/states/statistics never enter inference."""
    cut=record['history_count']
    return {'coordinates':copy.deepcopy(record['coordinates']),
            'camera':copy.deepcopy(record['camera']),
            'timestamps':record['timestamps'][:cut],
            'frames':record['frames'][:cut],
            'anchors':[{'id':e['id'],'kind':e['kind'],'position':e['states'][cut-1]['position']} for e in record['entities']],
            'requested_dt':[round(t-record['timestamps'][cut-1],6) for t in record['timestamps'][cut:]]}


def validate_completion(pred,view):
    if set(pred)!={'version','dt','tracks'} or pred['version']!=1 or pred['dt']!=view['requested_dt']:raise ValueError('Wrong schema/time protocol')
    if [t['id'] for t in pred['tracks']]!=[a['id'] for a in view['anchors']]:raise ValueError('Track identities changed')
    for t in pred['tracks']:
        if set(t)!={'id','delta'} or len(t['delta'])!=len(pred['dt']):raise ValueError('Wrong horizons')
        for d in t['delta']:
            if d is not None and (len(d)!=2 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or abs(x)>1 for x in d)):
                raise ValueError('Invalid displacement')
    return pred


def verbalize(record):
    c=completion(record);lines=[]
    for e,t in zip(record['entities'],c['tracks']):
        p=e['states'][record['history_count']-1]['position']
        line=f"Visual patch {e['id']} at normalized image position {p}: "
        parts=[]
        for dt,d in zip(c['dt'],t['delta']):
            if d is None:parts.append(f'at +{dt:g}s, correspondence is unknown')
            else:parts.append(f'at +{dt:g}s, displacement is ({d[0]:+.3f}, {d[1]:+.3f}) ROI units')
        lines.append(line+'; '.join(parts)+'.')
    return '\n'.join(lines)+'\nImage coordinates: right/down positive. Patch identity is not object identity. Contact, force and object orientation are unknown.'
