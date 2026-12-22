"""Behavioral regressions: causal inputs, frame alignment, padding and metrics."""
import json
import tempfile
import unittest
from pathlib import Path
import torch
from domino.data import DominoDataset, collate, label_for, prepare
from domino.evaluate import idm_metrics, physical_metrics


class Tokenizer:
    bos_token_id, eos_token_id, pad_token_id, unk_token_id = 2, 1, 0, 3
    def encode(self, x, add_special_tokens=False):
        if x in ('<boi>', '<eoi>'):
            return [7 if x == '<boi>' else 8]
        return [10 + ord(c) % 80 for c in x]


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root/'vq_tokens').mkdir()
        (self.root/'vq_tokens/vq_tokens.done.json').write_text(json.dumps({'vq_model':{'vocab_offset':100,'expected_range':[100,110],'tokens_per_image':4}}))
        self.rows = []
        for run,split in [('r0','train'),('r1','val'),('r2','test')]:
            d=self.root/'vq_tokens/dominoes'/run;d.mkdir(parents=True)
            for i in range(5):torch.save(torch.full((4,),100+i,dtype=torch.long),d/f'{i:04d}.pt')
            for i in range(4):
                self.rows.append(dict(run_id=run, split=split, transition_id=f'{run}__t{i}',step=i,frame_from=i,frame_to=i+1,
                    label=label_for({'action':{'n_moved':3}}),condition={'event':'unknown','external_intervention':'unknown'},physical_context={'domino_count':3}))
        self.manifest=self.root/'transitions.jsonl'
        self.manifest.write_text(''.join(json.dumps(x)+'\n' for x in self.rows))
    def tearDown(self):self.tmp.cleanup()
    def dataset(self,mode,**kw):return DominoDataset(self.root,self.manifest,Tokenizer(),mode,**kw)
    def test_fdm_future_alignment_and_only_visual_loss(self):
        ds=self.dataset('fdm',history=2,horizon=2)
        x=ds[0]
        self.assertEqual(x['target_frames'],[2,3])
        self.assertEqual([v for v in x['labels'] if v!=-100],[102]*4+[103]*4)
        self.assertTrue(all(v==-100 for v in x['labels'][:x['prompt_length']]))
        self.assertEqual(len(ds),2)
    def test_future_label_never_changes_fdm_condition(self):
        before=self.dataset('fdm')[0]
        self.rows[0]['label']['target_object']=999
        self.manifest.write_text(''.join(json.dumps(x)+'\n' for x in self.rows))
        after=self.dataset('fdm')[0]
        self.assertEqual(before['input_ids'],after['input_ids'])
    def test_idm_no_visual_target(self):
        x=self.dataset('idm')[0]
        self.assertTrue(all(v<100 for v in x['labels'] if v!=-100))
    def test_padding_by_length_even_if_eos_equals_pad(self):
        batch=collate([{'input_ids':[2,0,5],'labels':[-100,0,5]},{'input_ids':[2],'labels':[-100]}],0)
        self.assertEqual(batch['attention_mask'].tolist(),[[1,1,1],[1,0,0]])
        self.assertEqual(batch['labels'][1].tolist(),[-100,-100,-100])
    def test_truncation_and_invalid_vq_fail(self):
        with self.assertRaises(ValueError):self.dataset('fdm',max_length=4)[0]
        torch.save(torch.tensor([1,2,3,4]),self.root/'vq_tokens/dominoes/r0/0000.pt')
        with self.assertRaises(ValueError):self.dataset('fdm')[0]
    def test_no_false_initial_push_or_contact_labels(self):
        label=label_for({'step':0,'action':{'n_moved':5,'n_toppled':3}})
        self.assertEqual(label['external_intervention'],'unknown')
        self.assertEqual(label['transition_mechanism'],'unknown')
    def test_invalid_json_and_unknown_denominators(self):
        target=label_for({'action':{'n_moved':0,'n_toppled':0}})
        m=idm_metrics([(target,'[]'),(target,json.dumps(target))])
        self.assertEqual(m['invalid_format_rate'],0.5)
        self.assertEqual(m['mechanism_classification_accuracy'],0.5)
        self.assertIsNone(m['external_intervention_f1'])
    def test_physics_direction_and_error_time(self):
        r={'objects':[{'id':0,'fallen':True,'fall_direction':'left','position':[0,0,0]}]}
        p={'objects':[{'id':0,'fallen':True,'fall_direction':'right','position':[0,0,1]}]}
        m=physical_metrics([{'frames':[{'time':0.5,'reference':r,'predicted':p}]}])
        self.assertEqual(m['first_physical_error_time'],0.5)
        self.assertEqual(m['fall_direction_accuracy'],0)
        self.assertEqual(m['final_fallen_object_coverage'],1)

class SplitTests(unittest.TestCase):
    def test_conflicting_native_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'transitions/count').mkdir(parents=True)
            (root/'metadata').mkdir()
            (root/'metadata/run_feature.jsonl').write_text('')
            rows=[dict(run_id='same', transition_id=f't{i}', step=i, frame_from=i,frame_to=i+1,
                       image_from='a.png',image_to='b.png',split=split) for i,split in enumerate(['train','val'])]
            (root/'transitions/count/transitions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                prepare(root,root/'out')

    def test_native_test_never_enters_train(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'transitions/count').mkdir(parents=True)
            (root/'metadata').mkdir()
            (root/'metadata/run_feature.jsonl').write_text('')
            rows=[dict(run_id=f'r{i}', transition_id=f't{i}', step=0, frame_from=0,frame_to=1,
                       image_from='a.png',image_to='b.png',split=split) for i,split in enumerate(['train','val','id_test','ood_test'])]
            (root/'transitions/count/transitions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            prepare(root,root/'out')
            self.assertEqual(json.loads((root/'out/splits/train_runs.json').read_text()),['r0'])
            self.assertEqual(json.loads((root/'out/splits/test_runs.json').read_text()),['r2','r3'])

if __name__=='__main__':unittest.main()
