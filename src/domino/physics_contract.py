"""Physics schema v1, provenance-aware conditions and honest evaluation.

Separate from the existing training label contract. No model loading or training.
"""
import json
from collections import Counter, defaultdict

EVENTS = ['static', 'ball_free_motion', 'ball_approaches_domino', 'ball_domino_contact',
          'domino_toppling', 'domino_domino_propagation', 'multi_contact_propagation',
          'settling', 'uncertain']
STAGES = ['static', 'free_motion', 'approaching', 'candidate_contact', 'toppling',
          'propagating', 'settling', 'uncertain']
EXTERNAL = ['none', 'release', 'external_impulse', 'external_force', 'unknown']
ORIGINS = ['observed_before_t', 'derived_from_current_state', 'derived_from_target_state',
           'static_metadata', 'simulator_privileged']


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def schema():
    nullable = {'type': ['string', 'null']}
    score = {'type': 'number', 'minimum': 0, 'maximum': 1}
    def obj(props):
        return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
    event = obj({'mechanism': {'enum': EVENTS}, 'stage': {'enum': STAGES},
                 'source_object': nullable, 'target_object': nullable, 'direction': nullable,
                 'confidence': score, 'evidence': {'type': 'array', 'items': {'type': 'object'}, 'minItems': 1}})
    external = obj({'type': {'enum': EXTERNAL}, 'object': nullable, 'direction': nullable,
                    'magnitude': {'type': ['number', 'null'], 'minimum': 0}, 'confidence': score})
    availability = obj({'origin': {'enum': ORIGINS}, 'allowed_as_idm_target': {'type': 'boolean'},
                        'allowed_as_fdm_condition': {'type': 'boolean'},
                        'allowed_only_for_evaluation': {'type': 'boolean'}})
    props = {'schema_version': {'const': '1.0.0'}, 'run_id': {'type': 'string'},
             'transition_id': {'type': 'string'}, 'frame_from': {'type': 'integer', 'minimum': 0},
             'frame_to': {'type': 'integer', 'minimum': 1}, 'split': {'enum': ['train','val','id_test','ood_test']},
             'physical_context': {'type': 'object'}, 'event': event, 'external_intervention': external,
             'baseline_action_text': {'type': 'string'}, 'structured_action_text': {'type': 'string'},
             'availability': {'type': 'object', 'additionalProperties': availability},
             'measurements': {'type': 'object'}, 'high_confidence': {'type': 'boolean'},
             'missing_fields': {'type': 'array', 'items': {'type': 'string'}},
             'input': {'type': 'object'}}
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', '$id': 'urn:domino:physics:1', **obj(props)}


def leaves(value, prefix=''):
    if isinstance(value, dict) and value:
        for k, v in value.items():
            yield from leaves(v, f'{prefix}.{k}' if prefix else k)
    else:
        yield prefix, value


def tag_availability(sample):
    tags = {}
    for key, _ in leaves({k:v for k,v in sample.items() if k != 'availability'}):
        root = key.split('.')[0]
        if root == 'physical_context':
            origin = 'static_metadata' if key.endswith('domino_count') else 'simulator_privileged'
        elif root in ('event', 'measurements', 'baseline_action_text', 'structured_action_text', 'high_confidence', 'missing_fields'):
            origin = 'derived_from_target_state'
        elif root == 'external_intervention':
            origin = 'simulator_privileged'
        else:
            origin = 'static_metadata'
        # Image pair paths and identifiers are routing data, never an FDM action condition.
        tags[key] = {'origin': origin, 'allowed_as_idm_target': root in ('event','external_intervention','baseline_action_text','structured_action_text','physical_context'),
                     'allowed_as_fdm_condition': key == 'physical_context.domino_count',
                     'allowed_only_for_evaluation': root == 'measurements'}
    return tags


def fdm_condition(sample, fields=None, protocol='history-only'):
    if protocol not in ('history-only', 'posterior-conditioned'):
        raise ValueError('Explicit supported protocol required')
    vals = dict(leaves({k:v for k,v in sample.items() if k != 'availability'}))
    fields = fields if fields is not None else [k for k,v in sample['availability'].items() if v['allowed_as_fdm_condition']]
    result = {}
    for key in fields:
        tag = sample['availability'].get(key)
        if not tag or key not in vals:
            raise ValueError(f'Missing provenance: {key}')
        if protocol == 'history-only' and (not tag['allowed_as_fdm_condition'] or tag['origin'] == 'derived_from_target_state'):
            raise ValueError(f'History-only leakage: {key}')
        if tag['allowed_only_for_evaluation']:
            raise ValueError(f'Evaluation-only: {key}')
        result[key] = vals[key]
    return {'protocol': protocol, 'fields': result}


def validate(sample):
    import jsonschema
    jsonschema.Draft202012Validator(schema()).validate(sample)
    expected = dict(leaves({k:v for k,v in sample.items() if k != 'availability'}))
    if set(expected) != set(sample['availability']):
        raise ValueError('Every leaf field requires availability')
    if sample['frame_to'] <= sample['frame_from']:
        raise ValueError('Invalid frame order')
    if sample['event']['mechanism'] == 'uncertain' and any(sample['event'][k] is not None for k in ('source_object','target_object','direction')):
        raise ValueError('Uncertain event cannot invent participants')
    if sample['external_intervention']['type'] not in ('none','unknown'):
        if not any(e.get('kind') == 'external_log' and e.get('source') for e in sample['event']['evidence']):
            raise ValueError('External intervention requires direct evidence')
    fdm_condition(sample)


def check_splits(rows):
    splits = {}
    ids = set()
    for r in rows:
        if r['transition_id'] in ids:
            raise ValueError('Duplicate transition')
        ids.add(r['transition_id'])
        if r['run_id'] in splits and splits[r['run_id']] != r['split']:
            raise ValueError('Trajectory split leakage')
        splits[r['run_id']] = r['split']
    return splits


def metrics(records):
    """Records: {run_id, prediction: sample|None, reference: sample,
    trusted_fields: [event.mechanism,...]}. Extractor labels alone are NOT trusted GT.
    """
    paths = ['event.mechanism','event.stage','external_intervention.type','event.source_object','event.target_object','event.direction']
    bins = {k: [] for k in paths}; valid = []; per_run = defaultdict(list); calibration = []
    for row in records:
        pred = row.get('prediction'); ref = row['reference']
        try:
            validate(pred); ok = True
        except (ValueError, TypeError, KeyError, Exception):
            ok = False
        if pred is not None:
            valid.append(ok)
        r, p = dict(leaves(ref)), dict(leaves(pred)) if isinstance(pred,dict) else {}
        for key in paths:
            if key in row.get('trusted_fields', []) and r.get(key) not in (None,'unknown','uncertain') and pred is not None:
                bins[key].append((r[key], p.get(key) if ok else None))
                if key == 'event.mechanism':
                    per_run[row['run_id']].append(r[key] == p.get(key) and ok)
                    calibration.append((p.get('event.confidence', 0) if ok else 0, int(ok and r[key] == p.get(key))))
    result = {'valid_structured_format_rate': sum(valid)/len(valid) if valid else None,
              'format_support': len(valid), 'metric_support': {k:len(v) for k,v in bins.items()},
              'mechanism_support': dict(Counter(r['reference']['event']['mechanism'] for r in records)),
              'uncertain_coverage': sum(r['reference']['event']['mechanism']=='uncertain' for r in records)/len(records) if records else None}
    for key, values in bins.items():
        name = {'event.mechanism':'mechanism_macro_f1','event.stage':'event_stage_macro_f1',
                'external_intervention.type':'external_intervention_f1','event.source_object':'source_object_accuracy',
                'event.target_object':'target_object_accuracy','event.direction':'direction_accuracy'}[key]
        if not values:
            result[name] = None
        elif key in paths[:3]:
            scores = []
            for label in sorted({a for a,b in values}):
                tp = sum(a==label and b==label for a,b in values)
                fp = sum(a!=label and b==label for a,b in values)
                fn = sum(a==label and b!=label for a,b in values)
                scores.append(2*tp/(2*tp+fp+fn))
            result[name] = sum(scores)/len(scores)
        else:
            result[name] = sum(a==b for a,b in values)/len(values)
    result['confidence_brier_score'] = sum((a-b)**2 for a,b in calibration)/len(calibration) if calibration else None
    result['trajectory_macro_accuracy'] = sum(sum(v)/len(v) for v in per_run.values())/len(per_run) if per_run else None
    result['trajectory_support'] = len(per_run)
    result['null_reason'] = 'No predictions and/or independently trusted field ground truth; inferred contacts are not ground truth.'
    result['external_f1_definition'] = 'Macro F1 over supported trusted external classes, including none; no positive-intervention claim.'
    return result
