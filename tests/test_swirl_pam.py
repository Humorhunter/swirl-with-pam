import copy
import unittest
from unittest.mock import patch
import torch
from domino_pilot.swirl_pam import (advantages, grpo_loss, fwm_sequence, latent_prompt,
    select_gpu, BAD_GPU, text_sequence, select_rows, PlannedDataset)
from domino_pilot.swirl_pam import (allowed_next, TransitionGrammar, grammar_logps,
    select_grounded_rows, activity_class, valid_latent)

class Tok:
    bos_token_id=2
    def encode(self,text,add_special_tokens=False):
        if text=='<boi>':return [7]
        if text=='<eoi>':return [8]
        return [10+ord(c)%100 for c in text]

class Tests(unittest.TestCase):
    def test_pam_changes_relative_advantages_only_if_candidate_dependent(self):
        b=torch.tensor([-.1,-.2,-.3,-.4]);p=torch.tensor([-.4,-.1,-.2,-.3])
        torch.testing.assert_close(advantages(b),advantages(b+.2*torch.ones(4)),atol=1e-5,rtol=1e-5)
        self.assertGreater(float((advantages(b+.2*p)-advantages(b)).abs().max()),.1)
        torch.testing.assert_close(advantages([2.,2.,2.,2.]),torch.zeros(4))
    def test_grpo_pushes_good_candidate_up_bad_down_and_reference_kl_is_zero_at_identity(self):
        for advantage,sign in [(1.,-1),(-1.,1)]:
            lp=torch.tensor([-.5,-1.],requires_grad=True);old=lp.detach().clone()
            loss,kl=grpo_loss(lp,old,old,advantage);self.assertEqual(float(kl),0.)
            loss.backward();self.assertTrue(torch.all(lp.grad*sign>0))
        lp=torch.tensor([-.2],requires_grad=True)
        _,kl=grpo_loss(lp,lp.detach(),torch.tensor([-.7]),0.)
        self.assertGreater(float(kl),0.)
    def test_prompt_mask_and_second_frame_boundary(self):
        tok=Tok();x=torch.full((3,1024),256005);y=torch.full((2,1024),256006);times=[0,.166,.333,.833,1.333]
        s=fwm_sequence(tok,x,times,[55,56],y)
        self.assertEqual(int((s['labels']!=-100).sum()),2048)
        self.assertTrue((s['labels'][:s['prompt_length']]==-100).all())
        at=s['prompt_length'];self.assertEqual(s['input_ids'][at-1],7)
        self.assertEqual(s['input_ids'][at+1024],8);self.assertEqual(s['input_ids'][at+1025],7)
        self.assertEqual(s['labels'][at+1024],-100);self.assertEqual(s['labels'][at+1025],-100)
    def test_prior_only_has_three_images_posterior_has_five(self):
        tok=Tok();x=torch.full((3,1024),256005);y=torch.full((2,1024),256099);times=[0,1,2,3,4]
        prior=latent_prompt(tok,x,times);post=latent_prompt(tok,x,times,y)
        self.assertEqual(int((prior>=256000).sum()),3072)
        self.assertFalse((prior==256099).any());self.assertEqual(int((post==256099).sum()),2048)
    def test_generation_dataset_does_not_read_future_paths(self):
        tok=Tok();row=dict(sample_id='s',timestamps=[0,1,2,3,4],target_vq=['MISSING']*2,target_rgb=['MISSING']*2)
        ds=object.__new__(PlannedDataset);ds.tokenizer=tok;ds.rows=[row];ds.plans={'s':[51,52]}
        sample=dict(history_codes=torch.full((3,1024),256005),scene_id='s')
        with patch('domino_pilot.data.DominoSequence.inputs',return_value=sample):s=ds.inputs(0)
        self.assertTrue((s['labels']==-100).all());self.assertEqual(int((s['input_ids']>=256000).sum()),3072)
    def test_gpu_policy_excludes_failed_gpu_but_accepts_high_load(self):
        r={3:dict(uuid=BAD_GPU,free_mib=80000,utilization=0),4:dict(uuid='good',free_mib=34096,utilization=100)}
        self.assertEqual(select_gpu(r)[0],4);self.assertIsNone(select_gpu(r,('good',)))
        self.assertIsNone(select_gpu({0:dict(uuid='low',free_mib=34095,utilization=0)}))
    def test_train_selection_disjoint_and_does_not_use_dev(self):
        rows=[dict(sample_id=str(i),scene_id=str(i),split='train',motion_bin=1) for i in range(8)]
        rows+= [dict(sample_id='v',scene_id='v',split='val'),dict(sample_id='d',scene_id='d',split='dev',motion_bin=2)]
        original=copy.deepcopy(rows);t,v=select_rows(rows)
        self.assertEqual(len(t),8);self.assertEqual(v[0]['sample_id'],'v');self.assertEqual(rows,original)
    def test_text_mask_covers_only_generated_sequence(self):
        s=text_sequence(torch.tensor([2,15,16]),[42,43,1]);self.assertEqual(s['labels'].tolist(),[-100,-100,-100,42,43,1])
    def test_grammar_sampling_and_scoring_agree_and_have_gradients(self):
        choices=[[4,5,1],[4,6,1],[4,7,8,1]]
        head=torch.nn.Linear(3,12,bias=False);hidden=torch.randn(3,3,requires_grad=True)
        targets=torch.tensor(choices[0]);lp=grammar_logps(hidden,targets,head,.75,choices)
        scores=head(hidden).detach()/.75
        for j,target in enumerate(targets.tolist()):
            ids=torch.tensor([[2,3]+targets[:j].tolist()])
            masked=TransitionGrammar(2,choices)(ids,scores[j:j+1])
            expected=torch.log_softmax(masked,-1)[0,target]
            torch.testing.assert_close(lp[j],expected)
        self.assertEqual(float(lp[0]),0.);self.assertEqual(float(lp[2]),0.)
        (-lp.sum()).backward();self.assertGreater(float(hidden.grad.abs().sum()),0.)
        with self.assertRaises(ValueError):allowed_next([9],choices)
    def test_fwm_rejects_boundary_in_text_and_removes_terminating_eos(self):
        tok=Tok();tok.all_special_ids=[1,2,7,8];tok.eos_token_id=1
        x=torch.full((3,1024),256005);times=[0,1,2,3,4]
        with self.assertRaises(ValueError):fwm_sequence(tok,x,times,[55,7,56,1])
        s=fwm_sequence(tok,x,times,[55,56,1])
        self.assertFalse((s['input_ids']==1).any())
    def test_grounded_selection_only_train_and_balanced(self):
        rows=[dict(split='train',sample_id=str(i),scene_id=str(i),future_motion_density=d)
              for i,d in enumerate([0]*8+[.01]*8+[.05]*8)]
        rows.append(dict(split='dev',sample_id='secret',scene_id='secret',future_motion_density=999))
        train,threshold=select_grounded_rows(rows)
        self.assertEqual(len(train),8);self.assertEqual(len({r['scene_id'] for r in train}),8)
        self.assertEqual([sum(activity_class(r,threshold)==i for r in train) for i in range(3)],[2,3,3])
        self.assertLess(threshold,1)

if __name__=='__main__':unittest.main()
