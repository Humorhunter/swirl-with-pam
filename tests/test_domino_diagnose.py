import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from domino_pilot.diagnose import View, select_training, select_gpu, token_audit, event, controller


class Tokenizer:
    bos_token_id = 2
    def encode(self, text, add_special_tokens=False):
        return [7 if text == '<boi>' else 8] if text in ('<boi>', '<eoi>') else [9, 10]


class DiagnosticTests(unittest.TestCase):
    def test_history_interventions_leave_targets_times_and_causal_labels_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, code in [('a',10),('b',11),('c',12),('d',13),('e',14)]:
                torch.save(torch.full((1024,),256000+code),root/(name+'.pt'))
            row = dict(scene_id='s',sample_id='s0',split='val',timestamps=[0,.5,1,1.5,2],
                history_vq=['a.pt','b.pt','c.pt'],target_vq=['d.pt','e.pt'])
            normal = View(root,[row],Tokenizer())[0]
            for mode, order in [('reverse',[12,11,10]),('repeat_last',[12,12,12])]:
                ds = View(root,[row],Tokenizer(),mode)
                changed = ds[0]
                self.assertEqual((changed['history_codes'][:,0]-256000).tolist(),order)
                self.assertTrue(torch.equal(changed['labels'],normal['labels']))
                self.assertTrue(torch.equal(changed['target_codes'],normal['target_codes']))
                self.assertTrue(torch.equal(changed['times'],normal['times']))
                self.assertEqual(changed['boi_positions'],normal['boi_positions'])
                self.assertEqual(ds.rows[0]['history_vq'],row['history_vq'])
            missing = row | {'target_vq':['missing.pt']*2}
            self.assertEqual(View(root,[missing],Tokenizer(),'reverse').inputs(0)['history_codes'][0,0],256012)

    def test_selection_ignores_val_and_dev_and_keeps_eight_scenes(self):
        rows = [dict(scene_id=f's{i}',sample_id=f's{i}_{j}',split='train') for i in range(12) for j in range(5)]
        densities = {r['sample_id']:(int(r['sample_id'].split('_')[1])+1)/10 for r in rows}
        selected = select_training(rows,densities)
        poisoned = rows+[dict(scene_id='dev',sample_id='bad',split='dev'),dict(scene_id='val',sample_id='bad2',split='val')]
        self.assertEqual(selected,select_training(poisoned,densities))
        self.assertEqual(len(selected),10)
        self.assertEqual(len({r['scene_id'] for r in selected}),8)
        self.assertEqual(len({r['sample_id'] for r in selected}),10)
        self.assertTrue(all(r['sample_id'].endswith('_4') for r in selected[:8]))

    def test_resource_policy_avoids_saturated_and_low_memory_cards(self):
        r = {0:dict(free_mib=40000,utilization=99),1:dict(free_mib=34000,utilization=0),
             3:dict(free_mib=81000,utilization=100),4:dict(free_mib=38000,utilization=49)}
        self.assertEqual(select_gpu(r)[0],4)
        del r[4]
        self.assertIsNone(select_gpu(r))

    def test_copy_audit_handles_offset_and_detects_identical_horizons(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'out';(out/'sample').mkdir(parents=True)
            torch.save(torch.full((1024,),256010),root/'source.pt')
            torch.save(torch.full((1024,),256011),root/'target.pt')
            for h in (1,2):torch.save(torch.full((1,1024),10),out/'sample'/f'future_{h}.pt')
            ds=View(root,[dict(sample_id='sample',history_vq=['source.pt']*3,target_vq=['target.pt']*2)],Tokenizer())
            results=token_audit(ds,out)
            self.assertEqual(len(results),2)
            self.assertEqual(results[0]['source_agreement'],1.)
            self.assertEqual(results[0]['target_agreement'],0.)
            self.assertEqual(results[0]['predicted_horizon_changed_tokens'],0)

    def test_progress_accepts_timestamp_and_writes_atomically(self):
        with tempfile.TemporaryDirectory() as folder:
            event(folder,'overfit_training',at='fixed',step=1)
            self.assertEqual(json.loads((Path(folder)/'STATUS.json').read_text())['at'],'fixed')
            self.assertFalse((Path(folder)/'STATUS.json.tmp').exists())

    def test_controller_starts_independent_checks_then_one_finite_training_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);order=[]
            (root/'RUN_STATUS.json').write_text(json.dumps({'jobs':{}}))
            def spawn(command, **kwargs):
                stage=command[command.index('--worker')+1];order.append('start_'+stage)
                if stage=='codec':self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
                else:self.assertEqual(kwargs['env']['DOMINO_GPU_MEMORY_LIMIT_MIB'],'30000')
                self.assertTrue(kwargs['start_new_session'])
                class Child:
                    pid=12345
                    def wait(self):
                        order.append('finish_'+stage)
                        (root/stage/'RESULT.json').write_text(json.dumps({'completed':True}))
                        return 0
                return Child()
            with patch('domino_pilot.diagnose.snapshot',return_value={4:dict(uuid='test',free_mib=38000,utilization=49)}), \
                 patch('domino_pilot.diagnose.subprocess.Popen',side_effect=spawn), \
                 patch('domino_pilot.diagnose.collect'):
                controller(root)
            self.assertEqual(order,['start_codec','start_interventions','finish_codec','finish_interventions','start_overfit','finish_overfit'])
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'completed')

    def test_no_gpu_completes_cpu_work_without_waiting_or_launching_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'RUN_STATUS.json').write_text(json.dumps({'jobs':{}}))
            def spawn(command,**kwargs):
                self.assertEqual(command[command.index('--worker')+1],'codec')
                class Child:
                    pid=12345
                    def wait(self):
                        (root/'codec/RESULT.json').write_text(json.dumps({'completed':True}));return 0
                return Child()
            with patch('domino_pilot.diagnose.snapshot',return_value={}), \
                 patch('domino_pilot.diagnose.subprocess.Popen',side_effect=spawn) as process, \
                 patch('domino_pilot.diagnose.collect'):
                controller(root)
            self.assertEqual(process.call_count,1)
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'resource_unavailable')


if __name__ == '__main__':unittest.main()
