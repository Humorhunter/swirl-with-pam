"""Evidence joins and kinematic labels. Geometry gives candidates, never contact GT."""
import io
import json
import re
import numpy as np
from scipy.spatial.transform import Rotation
from .physics_contract import canonical, tag_availability


def npz(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return dict(z)


def prim_blocks(usda):
    # Deliberately narrow reader for captured flat Mesh prims, not a general USD parser.
    return {m.group(1): m.group(2) for m in re.finditer(r'\n    def (?:Mesh|Sphere|Xform) "([^"]+)"[^\{]*\{(.*?)\n    }', usda, re.S)}


def vector(block, attr):
    m = re.search(re.escape(attr) + r'\s*=\s*\(([^)]+)\)', block)
    return np.array([float(x.strip()) for x in m.group(1).split(',')]) if m else None


def identity(path):
    match = re.fullmatch(r'/World/Domino_(\d+)_[A-Za-z_]+', path)
    if match:
        return f'domino_{int(match.group(1)):03d}', 'domino'
    if path == '/World/TriggerBall':
        return 'trigger_ball', 'ball'
    if path == '/World/Floor':
        return 'ground', 'ground'
    return path, 'other'


def object_mapping(run, colors, static):
    by_color = {}
    for obj in static.get('objects', []):
        by_color.setdefault(tuple(obj['segmentation_color']), []).append(obj)
    result = []
    for i, color in enumerate(colors):
        matches = by_color.get(tuple(color), [])
        unique = len(matches) == 1 and sum(np.array_equal(color, c) for c in colors) == 1
        path = matches[0]['prim_path'] if unique else None
        sid, kind = identity(path) if path else (None, 'unknown')
        result.append({'run_id': run, 'array_index': i, 'semantic_object_id': sid,
                       'object_type': kind, 'prim_path': path, 'segmentation_color': color.tolist(),
                       'evidence_source': f'{run}/ThreeQuarter_static.json:objects[].segmentation_color -> prim_path',
                       'confidence': 1.0 if unique else 0.0,
                       'validation_status': 'known_color_join' if unique else 'unknown_no_unique_color_join'})
    ids = [m['semantic_object_id'] for m in result if m['semantic_object_id']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate semantic identities')
    return result


def quaternion_tilt(q_xyzw):
    matrix = Rotation.from_quat(np.asarray(q_xyzw).reshape(-1,4)).as_matrix()
    return np.degrees(np.arccos(np.clip(matrix[:,2,2], -1, 1)))


def state(tilt, speed, angular_speed, cfg):
    if tilt <= cfg['upright_tilt']:
        return 'upright'
    if speed <= cfg['static_speed'] and angular_speed <= cfg['settling_angular_speed']:
        return 'fallen' if tilt >= cfg['fallen_tilt'] else 'settling'
    return 'toppling'


def scene_state(run, payload, cfg):
    required = ['com','rot','velocity','static','camera','usda','source','metadata']
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError('Missing physical fields: ' + ','.join(missing))
    c, q, v = [npz(payload[k]) for k in ('com','rot','velocity')]
    static, camera = [json.loads(payload[k]) for k in ('static','camera')]
    metadata = json.loads(payload['metadata'])
    if static['camera_name'] != 'ThreeQuarter' or camera['camera_name'] != 'ThreeQuarter':
        raise ValueError('Camera mismatch')
    if any(not np.array_equal(c['segmentation_colors'], x['segmentation_colors']) for x in (q,v)):
        raise ValueError('COM/rotation/velocity color ordering differs')
    p, rawq, vel = c['data'].astype(float), q['data'].astype(float), v['velocities'].astype(float)
    if p.shape != vel.shape or rawq.shape != p.shape[:2]+(4,) or not all(np.isfinite(x).all() for x in (p,rawq,vel)):
        raise ValueError('Invalid or nonfinite state shapes')
    if np.max(np.abs(np.linalg.norm(rawq,axis=-1)-1)) > cfg['quaternion_norm_error']:
        raise ValueError('Quaternion norm failed')
    matrices = np.array(camera['usd_transform']).reshape(-1,4,4)
    if len(matrices) != p.shape[1]:
        raise ValueError('Camera/state frame counts differ')
    # USD uses row vectors: camera-space position @ camera_to_world.
    world = np.einsum('nti,tij->ntj',p,matrices[:,:3,:3])+matrices[None,:,3,:3]
    velocity = np.einsum('nti,tij->ntj',vel,matrices[:,:3,:3])
    camrot = Rotation.from_matrix(matrices[:,:3,:3].transpose(0,2,1))
    worldq = np.stack([(camrot*Rotation.from_quat(x[:,[1,2,3,0]])).as_quat() for x in rawq])
    tilt = quaternion_tilt(worldq).reshape(p.shape[:2])
    fps = float(metadata['config']['capture_fps'])
    mapping = object_mapping(run,c['segmentation_colors'],static)
    blocks = prim_blocks(payload['usda'].decode())
    residuals, angle_errors, geometry = [], [], {}
    for item in mapping:
        block = blocks.get((item['prim_path'] or '').split('/')[-1], '')
        if item['object_type'] == 'domino':
            pos, orient = vector(block,'xformOp:translate'), vector(block,'xformOp:orient')
            if pos is None or orient is None:
                raise ValueError('Missing USD domino pose')
            i = item['array_index']
            residuals.append(float(np.linalg.norm(world[i,0]-pos)))
            angle_errors.append(float((Rotation.from_quat(orient[[1,2,3,0]]).inv()*Rotation.from_quat(worldq[i,0])).magnitude()*180/np.pi))
            points = re.search(r'point3f\[\] points = \[(.*?)\]',block,re.S)
            if not points:
                raise ValueError('Missing domino mesh geometry')
            xyz = np.array([[float(x) for x in s.split(',')] for s in re.findall(r'\(([^)]+)\)',points.group(1))])
            scale = vector(block,'xformOp:scale')
            geometry[item['semantic_object_id']] = ((xyz.max(0)-xyz.min(0))*scale).tolist()
    if not residuals or max(residuals)>cfg['mapping_position'] or max(angle_errors)>cfg['mapping_angle']:
        raise ValueError(f'World transform/quaternion validation failed: position={max(residuals,default=None)}, angle={max(angle_errors,default=None)}')
    # Static metadata omits Floor. Recover only a unique origin pose match, with separate inferred status.
    floor = vector(blocks.get('Floor',''),'xformOp:translate')
    candidates = [x for x in mapping if x['semantic_object_id'] is None and floor is not None
                  and np.max(np.linalg.norm(world[x['array_index']]-floor,axis=-1))<cfg['mapping_position']
                  and np.max(tilt[x['array_index']])<cfg['mapping_angle']]
    if len(candidates)==1:
        candidates[0].update(semantic_object_id='ground',object_type='ground',prim_path='/World/Floor',
                             evidence_source=f'{run}.usda:/World/Floor + unique constant world COM/rotation match',
                             confidence=cfg['ground_confidence'],validation_status='inferred_unique_static_geometry')
    source = payload['source'].decode()
    radius = re.search(r'^BALL_RADIUS\s*=\s*([\d.]+)',source,re.M)
    initial_velocity = vector(blocks.get('TriggerBall',''),'physics:velocity')
    if not radius or initial_velocity is None:
        raise ValueError('Missing ball geometry or initial velocity evidence')
    geometry['trigger_ball'] = {'radius_m': float(radius.group(1))}
    props = {identity(x['prim_path'])[0]: x['properties'] for x in static['objects']}
    context = {'gravity_m_s2': static['gravity']['world_gravity'],
               'friction': {k:{f:v.get(f) if isinstance(v.get(f),(float,int)) else None for f in ('static_friction','dynamic_friction')} for k,v in props.items()},
               'restitution': {k:v.get('restitution') if isinstance(v.get('restitution'),(float,int)) else None for k,v in props.items()},
               'mass_kg': {k:v.get('mass') for k,v in props.items()}, 'geometry_m': geometry,
               'domino_count': len(residuals), 'initial_condition': {'trigger_ball_velocity_m_s':initial_velocity.tolist()},
               'fps': fps, 'coordinate_system':'world Z-up; metres; direction in world XY',
               'provenance': {'static':f'{run}/ThreeQuarter_static.json','geometry':f'{run}.usda and dominoes.py',
                              'initial_condition':'USD physics:velocity; scene set_prim_velocity during initialization'}}
    return dict(run=run,p=p,world=world,q=worldq,velocity=velocity,tilt=tilt,mapping=mapping,context=context,camera=camera,
                validation={'max_initial_domino_position_error_m':max(residuals),'max_initial_domino_rotation_error_deg':max(angle_errors),
                            'quaternion_order':'wxyz camera-space, verified against USD prim poses',
                            'frame_zero_is_post_initialization':True},fps=fps)


def direction(delta, cfg):
    if np.linalg.norm(delta[:2]) <= cfg['static_displacement']:
        return None
    axis = int(np.argmax(np.abs(delta[:2])))
    return ('+x','+y')[axis] if delta[axis]>0 else ('-x','-y')[axis]


def contact_candidates(s, a, b, cfg):
    """Sphere/OBB exact gap and domino OBB face-axis separation (conservative SAT subset).

    Missing edge-cross axes can cause false candidates; candidate confidence is capped.
    Candidate order uses observed onset; simultaneous onset has no directed source.
    """
    maps = s['mapping']; ds=[m for m in maps if m['object_type']=='domino']
    ball = next((m for m in maps if m['object_type']=='ball'),None)
    candidates=[]; frames=np.arange(a,b+1)
    mats = Rotation.from_quat(s['q'][:,a:b+1].reshape(-1,4)).as_matrix().reshape(len(maps),len(frames),3,3)
    positions=s['world'][:,a:b+1]
    if ball:
        bi=ball['array_index'];radius=s['context']['geometry_m']['trigger_ball']['radius_m']
        for d in ds:
            di=d['array_index']; half=np.array(s['context']['geometry_m'][d['semantic_object_id']])/2
            local=np.einsum('ti,tij->tj',positions[bi]-positions[di],mats[di])
            gaps=np.linalg.norm(np.maximum(np.abs(local)-half,0),axis=-1)-radius
            hit=np.flatnonzero(gaps<=cfg['contact_margin'])
            if len(hit):
                candidates.append({'kind':'candidate_contact','pair':[ball['semantic_object_id'],d['semantic_object_id']],
                    'frame':int(frames[hit[0]]),'time_s':float(frames[hit[0]]/s['fps']),
                    'surface_gap_m':float(gaps[hit[0]]),'rule':'sphere_OBB_surface_gap',
                    'margin_m':cfg['contact_margin'],'confidence':cfg['contact_confidence'],'ground_truth':False})
    for j, left in enumerate(ds):
        li=left['array_index'];lh=np.array(s['context']['geometry_m'][left['semantic_object_id']])/2
        for right in ds[j+1:]:
            ri=right['array_index'];rh=np.array(s['context']['geometry_m'][right['semantic_object_id']])/2
            delta=positions[ri]-positions[li]
            if np.min(np.linalg.norm(delta,axis=-1))>np.linalg.norm(lh)+np.linalg.norm(rh)+cfg['contact_margin']:
                continue
            axes=np.concatenate([mats[li],mats[ri]],axis=2)
            distance=np.abs(np.einsum('ti,tik->tk',delta,axes))
            lr=np.einsum('tji,tjk->tik',mats[li],axes)
            rr=np.einsum('tji,tjk->tik',mats[ri],axes)
            gap=distance-np.einsum('tik,i->tk',np.abs(lr),lh)-np.einsum('tik,i->tk',np.abs(rr),rh)
            hit=np.flatnonzero(np.max(gap,axis=1)<=cfg['contact_margin'])
            if len(hit):
                candidates.append({'kind':'candidate_contact','pair':[left['semantic_object_id'],right['semantic_object_id']],
                    'frame':int(frames[hit[0]]),'time_s':float(frames[hit[0]]/s['fps']),
                    'surface_gap_m':float(np.max(gap[hit[0]])),'rule':'OBB_six_face_axes_conservative_candidate',
                    'margin_m':cfg['contact_margin'],'confidence':cfg['contact_confidence'],'ground_truth':False})
    return sorted(candidates,key=lambda x:(x['frame'],x['pair']))


def extract(row, s, cfg, error=None):
    event={'mechanism':'uncertain','stage':'uncertain','source_object':None,'target_object':None,
           'direction':None,'confidence':0.0,'evidence':[{'kind':'missing_data','reason':error or 'insufficient evidence'}]}
    measurements={};text='The transition cannot be reliably described from available measurements.'
    missing=['contact_impulses','external_force_time_log','human_event_ground_truth']
    context={} if s is None else s['context']
    if s is not None:
        a,b=row['frame_from'],row['frame_to']; objs=[]; toppling=[]; moving=[]; onsets={}
        for m in s['mapping']:
            if m['object_type'] not in ('ball','domino'):
                continue
            i=m['array_index'];sid=m['semantic_object_id'];points=s['world'][i,a:b+1];qs=s['q'][i,a:b+1]
            speeds=np.linalg.norm(s['velocity'][i,a:b+1],axis=-1)
            angle=np.degrees((Rotation.from_quat(qs[0]).inv()*Rotation.from_quat(qs)).magnitude())
            omega=np.degrees((Rotation.from_quat(qs[:-1]).inv()*Rotation.from_quat(qs[1:])).magnitude())*s['fps']
            excursion=np.linalg.norm(points-points[0],axis=-1)
            ismoving=bool(excursion.max()>cfg['static_displacement'] or angle.max()>cfg['static_angle'])
            onset=np.flatnonzero((excursion>cfg['static_displacement']) | (angle>cfg['static_angle']))
            onsets[sid]=int(a+onset[0]) if len(onset) else None
            obj={'id':sid,'displacement_m':(points[-1]-points[0]).tolist(),'max_excursion_m':float(excursion.max()),
                 'max_speed_m_s':float(speeds.max()),'end_speed_m_s':float(speeds[-1]),
                 'angular_change_deg':float(angle[-1]),'max_angular_excursion_deg':float(angle.max()),
                 'max_angular_speed_deg_s':float(omega.max()),'end_angular_speed_deg_s':float(omega[-1]),
                 'tilt_from_deg':float(s['tilt'][i,a]),'tilt_to_deg':float(s['tilt'][i,b]),
                 'state_from':state(s['tilt'][i,a],speeds[0],omega[0],cfg) if m['object_type']=='domino' else None,
                 'state_to':state(s['tilt'][i,b],speeds[-1],omega[-1],cfg) if m['object_type']=='domino' else None,
                 'motion_onset_frame':onsets[sid]}
            objs.append(obj)
            if ismoving:moving.append(obj)
            if m['object_type']=='domino' and s['tilt'][i,b]-s['tilt'][i,a]>cfg['topple_change']:
                toppling.append(obj)
        candidates=contact_candidates(s,a,b,cfg)
        active={x['id'] for x in moving};dynamic_candidates=[c for c in candidates if all(x in active for x in c['pair'])]
        directed=[]
        for c in dynamic_candidates:
            x,y=c['pair'];ox,oy=onsets[x],onsets[y]
            if ox is not None and oy is not None and ox!=oy and min(ox,oy)<=c['frame']<=max(ox,oy):
                directed.append({'source':x if ox<oy else y,'target':y if ox<oy else x,'frame':c['frame'],
                                 'status':'inferred_temporal_order_not_causality'})
        first=min((v for v in onsets.values() if v is not None),default=None)
        first_ids=[k for k,v in onsets.items() if v is not None and v==first]
        measurements={'objects':objs,'candidate_contacts':candidates,'inferred_propagation_edges':directed,
                      'first_motion_objects':first_ids,'propagation_front':[x['id'] for x in toppling],
                      'direction_world_xy':direction(np.sum([x['displacement_m'] for x in moving],axis=0),cfg) if moving else None,
                      'candidate_mechanism':None,'contact_ground_truth_available':False}
        mechanism='uncertain';stage='uncertain';confidence=0.0;source=None;target=None
        ball=next((x for x in objs if x['id']=='trigger_ball'),None)
        domino_motion=[x for x in moving if x['id'].startswith('domino_')]
        if not moving and all(x['max_speed_m_s']<=cfg['static_speed'] for x in objs):
            mechanism,stage,confidence='static','static',cfg['state_confidence'];text='The ball and dominoes remain approximately stationary.'
        elif toppling:
            mechanism,stage,confidence='domino_toppling','toppling',cfg['state_confidence']
            source=toppling[0]['id'] if len(toppling)==1 else None
            text=f'{len(toppling)} domino(es) tilt farther from upright.'
            if dynamic_candidates:
                measurements['candidate_mechanism']='multi_contact_propagation' if len(dynamic_candidates)>1 else ('ball_domino_contact' if 'trigger_ball' in dynamic_candidates[0]['pair'] else 'domino_domino_propagation')
        elif moving and all(x['end_speed_m_s']<=cfg['static_speed'] and x['end_angular_speed_deg_s']<=cfg['settling_angular_speed'] for x in moving) and any(x['state_to'] in ('fallen','settling') for x in objs):
            mechanism,stage,confidence='settling','settling',cfg['state_confidence'];text='Motion subsides and tilted dominoes approach rest.'
        elif ball and ball['max_excursion_m']>cfg['static_displacement'] and not domino_motion and not any('trigger_ball' in c['pair'] for c in candidates):
            mechanism,stage,confidence='ball_free_motion','free_motion',cfg['state_confidence'];source='trigger_ball'
            text='The ball moves while the dominoes remain approximately stationary.'
            bi=next(m['array_index'] for m in s['mapping'] if m['object_type']=='ball')
            near=[]
            for d in s['mapping']:
                if d['object_type']!='domino':continue
                i=d['array_index'];half=np.array(context['geometry_m'][d['semantic_object_id']])/2
                gaps=[]
                for f in (a,b):
                    local=Rotation.from_quat(s['q'][i,f]).inv().apply(s['world'][bi,f]-s['world'][i,f])
                    gaps.append(np.linalg.norm(np.maximum(np.abs(local)-half,0))-context['geometry_m']['trigger_ball']['radius_m'])
                if gaps[0]-gaps[1]>cfg['approach_change'] and cfg['contact_margin']<gaps[1]<cfg['approach_distance']:
                    near.append(d['semantic_object_id'])
            if len(near)==1:
                mechanism,stage,target='ball_approaches_domino','approaching',near[0];text='The ball moves closer to a nearby domino.'
        event.update(mechanism=mechanism,stage=stage,confidence=confidence,source_object=source,target_object=target,
                     direction=direction(next(x['displacement_m'] for x in objs if x['id']==source),cfg) if source else None,
                     evidence=[{'kind':'kinematic_measurement','source':f'{row["run_id"]}/ThreeQuarter_[com,rot,velocity].npz',
                                'frames':[a,b],'rule':mechanism,'threshold_config':'thresholds_v1.json',
                                'confidence_type':'uncalibrated_rule_score'},
                               {'kind':'contact_limit','detail':'Geometric candidates do not establish ground-truth contact or causality.'}])
        if mechanism=='uncertain':text='Several motions are visible, but a specific transition label is uncertain.'
    else:
        missing.append(error or 'missing_physics')
    # No runtime external-force log: do not turn absence of evidence into certainty of none.
    external={'type':'unknown','object':None,'direction':None,'magnitude':None,'confidence':0.0}
    structured=f'Law: unspecified; event: {event["mechanism"]}; stage: {event["stage"]}; source: {event["source_object"]}; target: {event["target_object"]}; direction: {event["direction"]}; external: unknown.'
    result={k:row[k] for k in ('run_id','transition_id','frame_from','frame_to','split')}
    result.update(schema_version='1.0.0',physical_context=context,event=event,external_intervention=external,
                  baseline_action_text=text,structured_action_text=structured,measurements=measurements,
                  high_confidence=event['confidence']>=cfg['high_confidence'] and event['mechanism']!='uncertain',
                  missing_fields=missing,input={'baseline_images':[row['image_from'],row['image_to']],
                    'history_images':[row['image_from']], 'next_image':row['image_to'],
                    'physics_context_protocol':'simulator-privileged-static-context',
                    'fdm_protocol':'history-only'})
    result['availability']=tag_availability(result)
    return result
