import copy
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from transition_idm.extract import track_arrays,extract
from transition_idm.contract import validate,completion,history_view,validate_completion
from transition_idm.evaluate import negatives,compare
from transition_idm.build import choose


def frames():
    rng=np.random.default_rng(12);base=rng.integers(0,255,(96,128),dtype=np.uint8)
    return [cv2.warpAffine(base,np.float32([[1,0,2*i],[0,1,i]]),(128,96)) for i in range(5)]


class Tests(unittest.TestCase):
    def fixture(self,path):
        for i,f in enumerate(frames()):cv2.imwrite(str(path/f'{i}.png'),f)
        row=dict(sample_id='a',scene_id='a',split='train',history_rgb=['0.png','1.png','2.png'],target_rgb=['3.png','4.png'],timestamps=[0,.1,.2,.5,1.])
        return row,extract(row,path,[0,0,128,96],camera='unknown')
    def test_known_translation_is_measured_with_units_and_unknown_physics(self):
        with tempfile.TemporaryDirectory() as d:
            row,r=self.fixture(Path(d));validate(r);c=completion(r)
            self.assertEqual(c['dt'],[.3,.8]);self.assertTrue(c['tracks'])
            observed=[t['delta'][0] for t in c['tracks'] if t['delta'][0] is not None]
            self.assertTrue(observed)
            for delta in observed:np.testing.assert_allclose(delta,[2/128,1/96],atol=.002)
            self.assertTrue(all(v is None for v in r['unobserved'].values()))
            r['unobserved']['force']=1
            with self.assertRaises(ValueError):validate(r)
    def test_future_changes_do_not_change_history_anchors(self):
        ims=frames();a=track_arrays(ims,3);ims[3:]=[np.zeros_like(ims[0])]*2;b=track_arrays(ims,3)
        self.assertEqual([e['id'] for e in a],[e['id'] for e in b])
        self.assertEqual([e['states'][:3] for e in a],[e['states'][:3] for e in b])
    def test_history_extractor_does_not_open_future(self):
        with tempfile.TemporaryDirectory() as d:
            row,r=self.fixture(Path(d));row['target_rgb']=['DOES_NOT_EXIST']*2
            h=extract(row,d,[0,0,128,96],history_only=True)
            self.assertEqual(len(h['frames']),3)
            self.assertEqual(history_view(h)['anchors'],history_view(r)['anchors'])
    def test_tracking_failure_is_unknown_not_stationary_or_disappearance(self):
        ims=frames();ims[3:]=[np.zeros_like(ims[0])]*2
        tracks=track_arrays(ims,3)
        self.assertTrue(tracks)
        self.assertTrue(all(e['states'][4]['status']=='unknown' and e['states'][4]['position'] is None for e in tracks))
    def test_compositional_counter_descriptions_and_missing_denominators(self):
        with tempfile.TemporaryDirectory() as d:
            _,r=self.fixture(Path(d));c=completion(r);ns=negatives(r)
            self.assertTrue({'wrong_direction','copy_last','wrong_horizon_assignment'}<={n['kind'] for n in ns})
            self.assertEqual(compare(r,c)['displacement_mae'],0)
            self.assertTrue(all(compare(r,n['completion'])['displacement_mae']>0 for n in ns))
            for t in c['tracks']:t['delta']=[None,None]
            m=compare(r,c);self.assertIsNone(m['displacement_mae']);self.assertGreater(m['missing_predictions'],0)
    def test_coordinate_identity_time_guards(self):
        with tempfile.TemporaryDirectory() as d:
            _,r=self.fixture(Path(d));c=completion(r);c['tracks'][0]['id']='invented'
            with self.assertRaises(ValueError):validate_completion(c,history_view(r))
            r['entities'][0]['kind']='object'
            with self.assertRaises(ValueError):validate(r)
    def test_trajectory_split_and_selection(self):
        rows=[dict(scene_id=str(i),sample_id=str(i),split='train' if i<4 else 'val') for i in range(6)]
        rows+=[dict(scene_id='secret',sample_id='secret',split='dev')]
        self.assertEqual(len(choose(rows,3,2)),5)
        rows.append(dict(scene_id='0',sample_id='other',split='val'))
        with self.assertRaises(ValueError):choose(rows,3,2)
    def test_sequence_masks_and_guarded_weak_labels(self):
        import torch,json
        from transition_idm.data import sequence,TransitionDataset
        class Tok:
            bos_token_id=2;eos_token_id=1
            def encode(self,text,add_special_tokens=False):
                return [7] if text=='<boi>' else [8] if text=='<eoi>' else [10+ord(c)%100 for c in text]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);row,r=self.fixture(p);view=history_view(r);tok=Tok()
            a=sequence(tok,torch.full((3,1024),256001),view,target=completion(r))
            self.assertTrue((a['labels'][:a['prompt_length']]==-100).all());self.assertEqual(a['labels'][-1],1)
            self.assertTrue((a['labels'][a['prompt_length']:]>=0).all())
            bad=copy.deepcopy(r);bad['entities'][0]['states'][4]['position']=None;bad['entities'][0]['states'][4]['status']='unknown'
            self.assertEqual(history_view(r),history_view(bad))
            manifest=p/'samples.jsonl';manifest.write_text(json.dumps({'source':row,'record':r})+'\n')
            with self.assertRaisesRegex(ValueError,'allow_weak'):TransitionDataset(manifest,p,tok,'train')
            with self.assertRaisesRegex(ValueError,'No truncation'):sequence(tok,torch.full((3,1024),256001),view,max_length=100)


if __name__=='__main__':unittest.main()
