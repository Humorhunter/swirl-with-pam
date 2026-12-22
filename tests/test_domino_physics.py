"""Contract regressions use analytic trajectories, independent of model/GPU state."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from domino.physics_contract import canonical, check_splits, fdm_condition, metrics, schema, tag_availability, validate
from domino.physics_extract import contact_candidates, extract, object_mapping, quaternion_tilt, scene_state, state

CFG={k:v['value'] for k,v in json.loads((Path(__file__).parents[1]/'configs/domino_physics/thresholds_v1.json').read_text())['thresholds'].items()}


def fixture():
    maps=[{'array_index':i,'semantic_object_id':sid,'object_type':kind} for i,(sid,kind) in enumerate([('domino_000','domino'),('domino_001','domino'),('trigger_ball','ball')])]
    pos=np.zeros((3,16,3));pos[0,:,2]=.025;pos[1,:,0]=.04;pos[1,:,2]=.025;pos[2,:,0]=-.25;pos[2,:,2]=.04
    q=np.zeros((3,16,4));q[:,:,3]=1
    s={'mapping':maps,'world':pos,'q':q,'tilt':np.zeros((3,16)),'velocity':np.zeros((3,16,3)),
       'context':{'geometry_m':{'domino_000':[.0095,.025,.05],'domino_001':[.0095,.025,.05],'trigger_ball':{'radius_m':.04}},'domino_count':2},'fps':30}
    row={'run_id':'analytic','transition_id':'analytic__t0','frame_from':0,'frame_to':15,'split':'train','image_from':'0.png','image_to':'15.png'}
    return row,s


class PhysicsTests(unittest.TestCase):
    def test_trajectory_split_leakage(self):
        r,_=fixture()
        with self.assertRaisesRegex(ValueError,'split leakage'):check_splits([r,{**r,'transition_id':'b','split':'val'}])

    def test_mapping_stable_under_array_permutation(self):
        colors=np.array([[1,2,3,255],[5,6,7,255]])
        static={'objects':[{'prim_path':'/World/TriggerBall','segmentation_color':colors[1].tolist()},
                           {'prim_path':'/World/Domino_12_wood','segmentation_color':colors[0].tolist()}]}
        a=object_mapping('r',colors,static);b=object_mapping('r',colors[::-1],static)
        self.assertEqual([x['semantic_object_id'] for x in a],list(reversed([x['semantic_object_id'] for x in b])))
        self.assertEqual(a[0]['semantic_object_id'],'domino_012')

    def test_duplicate_color_not_guessed(self):
        c=np.array([[1,2,3,4],[1,2,3,4]])
        result=object_mapping('r',c,{'objects':[{'prim_path':'/World/TriggerBall','segmentation_color':c[0].tolist()}]})
        self.assertTrue(all(x['semantic_object_id'] is None for x in result))

    def test_quaternion_tilt_and_sign(self):
        q=Rotation.from_euler('y',[0,45,90],degrees=True).as_quat()
        np.testing.assert_allclose(quaternion_tilt(q),[0,45,90],atol=1e-10)
        np.testing.assert_allclose(quaternion_tilt(-q),quaternion_tilt(q))

    def test_states(self):
        self.assertEqual(state(0,0,0,CFG),'upright')
        self.assertEqual(state(40,.1,30,CFG),'toppling')
        self.assertEqual(state(90,0,0,CFG),'fallen')
        self.assertEqual(state(40,0,0,CFG),'settling')

    def test_stationary_and_toppling(self):
        r,s=fixture();self.assertEqual(extract(r,s,CFG)['event']['mechanism'],'static')
        s['q'][0]=Rotation.from_euler('y',np.linspace(0,80,16),degrees=True).as_quat();s['tilt'][0]=np.linspace(0,80,16)
        label=extract(r,s,CFG)
        self.assertEqual(label['event']['mechanism'],'domino_toppling')
        self.assertEqual(label['event']['source_object'],'domino_000')
        self.assertIsNone(label['event']['target_object'])

    def test_approach_source_target(self):
        r,s=fixture();s['world'][2,:,0]=np.linspace(-.15,-.07,16);s['velocity'][2,:,0]=.16
        e=extract(r,s,CFG)['event'];self.assertEqual(e['mechanism'],'ball_approaches_domino')
        self.assertEqual((e['source_object'],e['target_object']),('trigger_ball','domino_000'))

    def test_candidate_not_ground_truth(self):
        _,s=fixture();s['world'][2,:,0]=-.044
        c=contact_candidates(s,0,15,CFG)
        self.assertTrue(c);self.assertTrue(all(x['kind']=='candidate_contact' and not x['ground_truth'] for x in c))
        self.assertIn(['trigger_ball','domino_000'],[x['pair'] for x in c])

    def test_history_only_rejects_future_and_evaluation(self):
        r,s=fixture();sample=extract(r,s,CFG)
        for field in ['event.mechanism','baseline_action_text','measurements.objects']:
            with self.assertRaises(ValueError):fdm_condition(sample,[field])
        self.assertEqual(fdm_condition(sample,['event.mechanism'],'posterior-conditioned')['protocol'],'posterior-conditioned')
        with self.assertRaises(ValueError):fdm_condition(sample,['measurements.objects'],'posterior-conditioned')

    def test_forged_availability_does_not_bypass_target_guard(self):
        r,s=fixture();sample=extract(r,s,CFG);sample['availability']['event.mechanism']['allowed_as_fdm_condition']=True
        with self.assertRaises(ValueError):fdm_condition(sample)

    def test_no_unsupported_external_force(self):
        r,s=fixture();sample=extract(r,s,CFG)
        self.assertEqual(sample['external_intervention']['type'],'unknown')
        sample['external_intervention']['type']='external_force'
        with self.assertRaisesRegex(ValueError,'direct evidence'):validate(sample)

    def test_unknown_denominators(self):
        r,s=fixture();sample=extract(r,None,CFG,'missing')
        m=metrics([{'run_id':'r','reference':sample,'prediction':sample,'trusted_fields':['event.mechanism']}])
        self.assertIsNone(m['mechanism_macro_f1']);self.assertEqual(m['metric_support']['event.mechanism'],0)
        self.assertEqual(m['valid_structured_format_rate'],1)

    def test_trusted_metrics_and_invalid_prediction(self):
        r,s=fixture();ref=extract(r,s,CFG)
        m=metrics([{'run_id':'r','reference':ref,'prediction':ref,'trusted_fields':['event.mechanism']},
                   {'run_id':'s','reference':ref,'prediction':{},'trusted_fields':['event.mechanism']}])
        self.assertAlmostEqual(m['mechanism_macro_f1'],2/3)
        self.assertEqual(m['trajectory_macro_accuracy'],.5)

    def test_json_schema_deterministic_serialization(self):
        import jsonschema
        r,s=fixture();sample=extract(r,s,CFG);validate(sample)
        self.assertEqual(canonical(sample),canonical(json.loads(canonical(sample))))
        bad=copy.deepcopy(sample);bad['event']['confidence']=2
        with self.assertRaises(jsonschema.ValidationError):validate(bad)

    def test_reproducible_labels(self):
        r,s=fixture();self.assertEqual(canonical(extract(r,s,CFG)),canonical(extract(r,copy.deepcopy(s),CFG)))

    def test_missing_fields_explicit_degradation(self):
        r,_=fixture();sample=extract(r,None,CFG,'Missing quaternion')
        validate(sample);self.assertFalse(sample['high_confidence']);self.assertIsNone(sample['event']['source_object'])
        self.assertIn('Missing quaternion',sample['missing_fields'])
        with self.assertRaisesRegex(ValueError,'Missing physical fields'):scene_state('r',{},CFG)

    def test_every_field_has_provenance(self):
        r,s=fixture();sample=extract(r,s,CFG);sample['availability'].pop('event.stage')
        with self.assertRaisesRegex(ValueError,'Every leaf'):validate(sample)

    def test_projection_respects_recorded_letterbox(self):
        from domino.physics_pipeline import project_letterboxed
        np.testing.assert_allclose(project_letterboxed([0,0,-1],[1,1],[.5,.5],512,512),[256,256])
        np.testing.assert_allclose(project_letterboxed([0,.5,-1],[1,1],[.5,.5],512,512),[256,112])

    def test_render_projection_uses_square_pixels_after_padding(self):
        from domino.physics_visualization import project_render_square
        fx=12/20.955
        point=[.2,.2,-1]
        xy=project_render_square(point,fx,[.5,.5],512,512)
        self.assertAlmostEqual(xy[0]-256,256-xy[1])
        np.testing.assert_allclose(project_render_square([0,0,-1],fx,[.5,.5],512,512),[256,256])

    def test_completion_format_not_confused_with_full_sample(self):
        from domino.physics_evaluation import evaluate_completions
        r,s=fixture();sample=extract(r,s,CFG)
        target={k:sample[k] for k in ('event','external_intervention')}
        result=evaluate_completions([sample],{sample['transition_id']:target},{})
        self.assertEqual(result['valid_structured_format_rate'],1)
        self.assertIsNone(result['mechanism_macro_f1'])
        annotations={sample['transition_id']:{'reference':sample,'reviewer':'synthetic analytic fixture',
                    'evidence':'exact stationary state','trusted_fields':['event.mechanism']}}
        self.assertEqual(evaluate_completions([sample],{sample['transition_id']:target},annotations)['mechanism_macro_f1'],1)

    def test_idm_dataset_completion_mask_and_interfaces(self):
        import tempfile
        import torch
        from test_domino_sft import Tokenizer
        from domino.physics_dataset import PhysicsIDMDataset,load_run
        r,s=fixture();sample=extract(r,s,CFG)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'vq_tokens').mkdir();(root/'datasets').mkdir();(root/'runs').mkdir()
            (root/'vq_tokens/vq_tokens.done.json').write_text(json.dumps({'vq_model':{'vocab_offset':100,'expected_range':[100,110],'tokens_per_image':4}}))
            d=root/'vq_tokens/dominoes'/r['run_id'];d.mkdir(parents=True)
            for frame in (0,15):torch.save(torch.full((4,),101,dtype=torch.int64),d/f'{frame:04d}.pt')
            (root/'runs/analytic.json').write_text(json.dumps({'samples':[sample]}))
            record={'run_id':r['run_id'],'transition_id':r['transition_id'],'split':'train','sample_file':'../runs/analytic.json','sample_index':0,'protocol':'test'}
            manifest=root/'datasets/train.jsonl';manifest.write_text(json.dumps(record)+'\n')
            for interface in ('baseline','physics'):
                x=PhysicsIDMDataset(root,manifest,Tokenizer(),interface,max_length=20000,purpose='inspection')[0]
                self.assertTrue(all(v==-100 for v in x['labels'][:x['prompt_length']]))
                self.assertEqual(x['labels'][x['prompt_length']:],x['input_ids'][x['prompt_length']:])
                self.assertEqual(x['labels'][-1],Tokenizer.eos_token_id)
            with self.assertRaisesRegex(ValueError,'No truncation'):
                PhysicsIDMDataset(root,manifest,Tokenizer(),max_length=1,purpose='inspection')[0]
            with self.assertRaisesRegex(ValueError,'gate has not passed'):
                PhysicsIDMDataset(root,manifest,Tokenizer())
            load_run.cache_clear()


if __name__=='__main__':unittest.main()
