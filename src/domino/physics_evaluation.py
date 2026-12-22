"""Evaluate model completions against separately supplied trusted annotations."""
import copy
import jsonschema
from .physics_contract import metrics, schema, tag_availability


def completion_schema():
    properties=schema()['properties']
    return {'type':'object','required':['event','external_intervention'],'additionalProperties':False,
            'properties':{k:properties[k] for k in ('event','external_intervention')}}


def evaluate_completions(samples, predictions, annotations):
    """Annotations must be independently reviewed; never trust labels from predictions.

    annotations: transition_id -> {reference: complete corrected sample,
      trusted_fields: [...], reviewer: str, evidence: str}.
    Unreviewed extractor samples contribute coverage only, not physical accuracy.
    """
    records=[]
    for sample in samples:
        tid=sample['transition_id'];annotation=annotations.get(tid)
        trusted=[];reference=sample
        if annotation:
            if not annotation.get('reviewer') or not annotation.get('evidence'):
                raise ValueError('Independent reference requires reviewer and evidence')
            reference=annotation['reference'];trusted=annotation['trusted_fields']
            if reference['transition_id']!=tid or reference['run_id']!=sample['run_id']:
                raise ValueError('Reference identity mismatch')
        prediction=predictions.get(tid);expanded=None
        if prediction is not None:
            try:
                jsonschema.validate(prediction,completion_schema())
                expanded=copy.deepcopy(sample)
                expanded.update(prediction)
                expanded['availability']=tag_availability(expanded)
            except jsonschema.ValidationError:expanded={}
        records.append({'run_id':sample['run_id'],'reference':reference,'prediction':expanded,'trusted_fields':trusted})
    return metrics(records)
