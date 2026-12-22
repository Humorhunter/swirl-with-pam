import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from domino_pilot.temporal import dense_row,verify_pair,AnchorView,prepare_image,controller


class Tokenizer:
    bos_token_id=2
    def encode(self,text,add_special_tokens=False):
        return [7 if text=='<boi>' else 8] if text in ('<boi>','<eoi>') else [9,10]


def row():
    return dict(scene_id='s',sample_id='s_start0',split='train',original_split='train',
        frames=[0,15,30,45,60],timestamps=[0,.5,1,1.5,2],
        history_rgb=['frames/dominoes/s/0000.png','frames/dominoes/s/0015.png','frames/dominoes/s/0030.png'],
        history_vq=['vq_tokens/dominoes/s/0000.pt','vq_tokens/dominoes/s/0015.pt','vq_tokens/dominoes/s/0030.pt'],
        target_rgb=['frames/dominoes/s/0045.png','frames/dominoes/s/0060.png'],
        target_vq=['vq_tokens/dominoes/s/0045.pt','vq_tokens/dominoes/s/0060.pt'],motion_bin=2,motion_density=.1)


class TemporalTests(unittest.TestCase):
    def test_dense_history_keeps_anchor_targets_and_split_and_does_not_mutate_original(self):
        a=row();before=copy.deepcopy(a);b=dense_row(a);verify_pair([a],[b])
        self.assertEqual(a,before)
        self.assertEqual(b['frames'],[20,25,30,45,60])
        self.assertAlmostEqual(b['timestamps'][1]-b['timestamps'][0],1/6)
        self.assertEqual(b['timestamps'][2:],a['timestamps'][2:])
        for key in ('target_rgb','target_vq','sample_id','motion_density','split'):
            self.assertEqual(b[key],a[key])

    def test_pairing_rejects_target_or_anchor_change(self):
        a=row();b=dense_row(a);b['frames'][3]=46
        with self.assertRaises(ValueError):verify_pair([a],[b])
        b=dense_row(a);b['target_vq'][0]='different'
        with self.assertRaises(ValueError):verify_pair([a],[b])

    def test_anchor_intervention_preserves_last_image_labels_times_and_future_is_not_read_for_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);r=dense_row(row())
            for path,code in zip(r['history_vq']+r['target_vq'],[10,11,12,13,14]):
                p=root/path;p.parent.mkdir(parents=True,exist_ok=True);torch.save(torch.full((1024,),256000+code),p)
            normal=AnchorView(root,[r],Tokenizer(),'normal')[0]
            for mode,order in [('swap_older',[11,10,12]),('repeat_last',[12,12,12])]:
                ds=AnchorView(root,[r],Tokenizer(),mode);sample=ds[0]
                self.assertEqual((sample['history_codes'][:,0]-256000).tolist(),order)
                self.assertTrue(torch.equal(sample['labels'],normal['labels']))
                self.assertTrue(torch.equal(sample['times'],normal['times']))
                self.assertTrue(torch.equal(sample['target_codes'],normal['target_codes']))
            missing=r|dict(target_vq=['does_not_exist']*2)
            self.assertEqual(len(AnchorView(root,[missing],Tokenizer(),'swap_older').inputs(0)['history_codes']),3)

    def test_preprocess_is_pad_then_resize_with_frozen_color(self):
        a=np.random.default_rng(42).integers(0,256,(108,192,3),dtype=np.uint8);im=Image.fromarray(a)
        expected=Image.new('RGB',(192,192),(122,116,104));expected.paste(im,(0,42))
        expected=expected.resize((512,512),Image.Resampling.LANCZOS)
        self.assertTrue(np.array_equal(np.asarray(prepare_image(im)),np.asarray(expected)))

    def test_controller_skips_completed_extraction_and_resumes_only_pending_stages(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'extract').mkdir();(root/'extract/RESULT.json').write_text('{"completed":true}')
            jobs={s:dict(status='completed' if s=='extract' else 'queued') for s in ('extract','encode','DENSE','interventions')}
            (root/'RUN_STATUS.json').write_text(json.dumps(dict(jobs=jobs)));started=[]
            def spawn(command,**kw):
                stage=command[command.index('--worker')+1];started.append(stage)
                self.assertEqual(kw['env']['DOMINO_GPU_MEMORY_LIMIT_MIB'],'30000')
                self.assertTrue(kw['start_new_session'])
                class Child:
                    pid=123
                    def wait(self):
                        (root/stage/'RESULT.json').write_text('{"completed":true}');return 0
                return Child()
            with patch('domino_pilot.temporal.snapshot',return_value={4:dict(uuid='u',free_mib=64000,utilization=0)}), \
                 patch('domino_pilot.temporal.subprocess.Popen',side_effect=spawn), \
                 patch('domino_pilot.temporal.collect',return_value={'complete':True}):controller(root)
            self.assertEqual(started,['encode','DENSE','interventions'])
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'completed')

    def test_controller_no_resource_returns_without_polling_or_partial_stage_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'extract').mkdir();(root/'extract/RESULT.json').write_text('{"completed":true}')
            (root/'RUN_STATUS.json').write_text(json.dumps({'jobs':{'extract':{'status':'completed'},'encode':{'status':'queued'}}}))
            with patch('domino_pilot.temporal.snapshot',return_value={}) as snap,patch('domino_pilot.temporal.subprocess.Popen') as process:
                controller(root)
            self.assertEqual(snap.call_count,1);process.assert_not_called();self.assertFalse((root/'encode').exists())
            self.assertEqual(json.loads((root/'RUN_STATUS.json').read_text())['status'],'resource_unavailable')


if __name__=='__main__':unittest.main()
