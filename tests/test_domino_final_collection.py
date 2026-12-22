import copy
import json
from pathlib import Path
import tempfile
import unittest
from domino_action_free.final_collection import KEYS, comparison, gate


class CollectionTests(unittest.TestCase):
    def test_gate_requires_both_motion_endpoints_and_background_noninferiority(self):
        cfg={'evaluation':{'noninferiority_margins':{'background_lpips':.02,'source_copy_rate':.02,'valid_image_rate':.01,'blank_corrupt_rate':.01}}}
        intervals={key:{'ci95':[-.001,.001]} for key in KEYS}
        intervals['motion_lpips']['ci95']=[-.1,-.01]
        intervals['motion_ssim']['ci95']=[.01,.1]
        result=gate({'paired_bootstrap':intervals},cfg)
        self.assertTrue(result['statistical_gate_passed'])
        self.assertFalse(result['overall_gate_passed'])  # Scene review cannot be inferred.
        intervals['background_lpips']['ci95']=[0,.03]
        self.assertFalse(gate({'paired_bootstrap':intervals},cfg)['statistical_gate_passed'])
        intervals['background_lpips']['ci95']=[0,.01]
        intervals['motion_lpips']['ci95']=[-.1,.01]
        self.assertFalse(gate({'paired_bootstrap':intervals},cfg)['statistical_gate_passed'])

    def test_trajectory_pairing_keeps_empty_masks_and_failures(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); dirs={name:root/name for name in ['B0','B1','M1']}
            for name,d in dirs.items():
                d.mkdir(); rr=[]
                for run in range(3):
                    for seed in [None,42,43,44,45]:
                        r={'run_id':str(run),'transition_id':str(run),'decode':'greedy' if seed is None else 'sampling','seed':seed,'generation_seed':seed or 0}
                        r.update({key:1. for key in KEYS})
                        r['motion_lpips']=1. if name!='M1' else .5
                        r['valid_image_rate']=1.;r['blank_corrupt_rate']=0.
                        if run==1:
                            r['motion_lpips']=None;r['motion_ssim']=None;r['motion_psnr']=None;r['empty_motion_mask']=True
                        if run==2:
                            r.update({key:None for key in KEYS})
                            r['valid_image_rate']=0.;r['blank_corrupt_rate']=1.
                        rr.append(r)
                (d/'per_sample_metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rr))
                (d/'protocol.json').write_text('{}')
                (d/'source_copy_metrics.json').write_text('[]')
            result,_=comparison(dirs,root/'comparison',{'0','1','2'})
            lp=result['paired_bootstrap']['motion_lpips']
            self.assertEqual(lp['n'],1)
            self.assertEqual(lp['failed_pairs'],2)
            self.assertEqual(lp['mean'],-.5)
            self.assertEqual(result['paired_bootstrap']['valid_image_rate']['n'],3)
            self.assertEqual(result['failure_summary']['M1']['decode_failures'],5)
            self.assertEqual(result['failure_summary']['M1']['empty_motion_masks'],5)
            # Duplicate rows must fail, not inflate bootstrap sample count.
            with open(dirs['M1']/'per_sample_metrics.jsonl','a') as f:
                f.write('\n'+json.dumps(rr[-1]))
            with self.assertRaises(AssertionError):
                comparison(dirs,root/'bad',{'0','1','2'})


if __name__=='__main__':unittest.main()
