from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from domino_pilot.rebuild import select_runs, fit_motion_bins, motion_bin, schedule, controller, reserve_unseen


class RebuildTests(unittest.TestCase):
    def rows(self):
        return [dict(scene_id=f's{i}',sample_id=f's{i}_{j}',split='train',motion_bin=j,
                     motion_density=j*.1) for i in range(16) for j in range(3)]

    def test_paired_schedule_has_same_scene_exposures_and_seed_reproducibility(self):
        rows=self.rows();a=schedule(rows,256,'UNIFORM');b=schedule(rows,256,'STRATIFIED')
        self.assertEqual([rows[i]['scene_id'] for i in a],[rows[i]['scene_id'] for i in b])
        self.assertEqual(set(Counter(rows[i]['scene_id'] for i in a).values()),{32})
        self.assertEqual(b,schedule(rows,256,'STRATIFIED'))
        self.assertGreater(sum(rows[i]['motion_bin']==2 for i in b),sum(rows[i]['motion_bin']==2 for i in a))
        self.assertGreater(sum(rows[i]['motion_bin']==0 for i in b),0)

    def test_local_strata_renormalization_keeps_quiet_only_scenes(self):
        rows=[dict(scene_id=f's{i}',split='train',motion_bin=i%3) for i in range(6)]
        order=schedule(rows,12,'STRATIFIED')
        self.assertEqual(set(Counter(order).values()),{4})
        self.assertEqual(len(order),24)

    def test_dev_outcomes_do_not_change_training_thresholds(self):
        train=self.rows();bounds=fit_motion_bins(train)
        self.assertEqual(bounds,fit_motion_bins(train+[dict(split='dev',motion_density=99999)]))
        self.assertEqual(motion_bin(-1,bounds),0)
        self.assertEqual(motion_bin(99999,bounds),2)

    def test_sampler_rejects_heldout_rows(self):
        with self.assertRaises(ValueError):schedule(self.rows()+[dict(scene_id='test',split='dev')],4,'STRATIFIED')

    def test_reserve_removes_known_development_exposures_without_mutating_old_inventory(self):
        old={'id_test':['a','b'],'ood_test':['c','d']}
        result=reserve_unseen(old,{'a','c'},old)
        self.assertEqual(result,{'id_test':['b'],'ood_test':['d']})
        self.assertEqual(old['id_test'],['a','b'])
        with self.assertRaises(ValueError):reserve_unseen(old,{'a','b'},old)

    def test_metadata_selection_is_deterministic_and_covers_bins(self):
        metadata={f's{i}':dict(domino_count=i%4,mean_curvature=i//4) for i in range(64)}
        chosen=select_runs(list(metadata),metadata,count=16)
        self.assertEqual(chosen,select_runs(list(reversed(metadata)),metadata,count=16))
        self.assertEqual(len(set(chosen)),16)
        self.assertEqual({metadata[s]['domino_count'] for s in chosen},set(range(4)))

    def test_controller_finite_order_and_shared_gpu_limits(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);order=[];(root/'RUN_STATUS.json').write_text(json.dumps({'jobs':{}}))
            def spawn(command,**kw):
                stage=command[command.index('--worker')+1];order.append('start_'+stage)
                if stage in ('prepare','codec'):self.assertEqual(kw['env']['CUDA_VISIBLE_DEVICES'],'')
                else:self.assertEqual(kw['env']['DOMINO_GPU_MEMORY_LIMIT_MIB'],'30000')
                self.assertTrue(kw['start_new_session'])
                class Child:
                    pid=100
                    def wait(self):
                        order.append('finish_'+stage)
                        (root/stage/'RESULT.json').write_text(json.dumps({'completed':True}));return 0
                return Child()
            with patch('domino_pilot.rebuild.snapshot',return_value={4:dict(uuid='u',free_mib=38000,utilization=30)}), \
                 patch('domino_pilot.rebuild.subprocess.Popen',side_effect=spawn), \
                 patch('domino_pilot.rebuild.collect'):
                controller(root)
            self.assertEqual(order,['start_prepare','finish_prepare','start_codec','start_UNIFORM','finish_UNIFORM',
                'start_STRATIFIED','finish_STRATIFIED','start_REFERENCE','finish_REFERENCE','finish_codec'])
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'completed')

    def test_controller_no_gpu_retains_cpu_outputs_and_does_not_poll(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'RUN_STATUS.json').write_text(json.dumps({'jobs':{}}))
            def spawn(command,**kw):
                stage=command[command.index('--worker')+1]
                self.assertIn(stage,('prepare','codec'))
                class Child:
                    pid=100
                    def wait(self):
                        (root/stage/'RESULT.json').write_text(json.dumps({'completed':True}));return 0
                return Child()
            with patch('domino_pilot.rebuild.snapshot',return_value={}) as resources, \
                 patch('domino_pilot.rebuild.subprocess.Popen',side_effect=spawn), \
                 patch('domino_pilot.rebuild.collect'):
                controller(root)
            self.assertEqual(resources.call_count,1)
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'resource_unavailable')


if __name__=='__main__':unittest.main()
