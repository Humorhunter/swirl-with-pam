"""Action-free paired-loss contracts; all tests run on CPU."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
import yaml
from domino_action_free.data import PASSIVE,ActionFreeDataset,collate,losses,motion_mask,pool_mask,paired_config
from domino_action_free.prepare import select_rows,otsu
from domino_action_free.evaluate import generation_seed,image_metrics,paired_bootstrap
from domino.physics_contract import check_splits

ROOT=Path(__file__).parents[1]
CFG=yaml.safe_load((ROOT/'configs/domino_action_free/stage1_global_ce.yaml').read_text())
MASK=json.loads((ROOT/'configs/domino_action_free/motion_mask_v1.json').read_text())|{'threshold':.1}


class Tokenizer:
    bos_token_id=2;eos_token_id=1;pad_token_id=0;unk_token_id=3
    def encode(self,text,add_special_tokens=False):
        if text in ('<boi>','<eoi>'):return [7 if text=='<boi>' else 8]
        return [10]*len(text)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'vq_tokens/dominoes/r').mkdir(parents=True)
        (self.root/'vq_tokens/vq_tokens.done.json').write_text(json.dumps({'vq_model':{'vocab_offset':100,'expected_range':[100,110],'tokens_per_image':1024}}))
        for f in (0,15):torch.save(torch.full((1024,),101+f//15,dtype=torch.int64),self.root/f'vq_tokens/dominoes/r/{f:04d}.pt')
        np.save(self.root/'mask.npy',np.r_[np.ones(3),np.zeros(1021)].astype(np.float32))
        self.row={'run_id':'r','transition_id':'r0','split':'train','frame_from':0,'frame_to':15,'motion_token_mask':'mask.npy'}
        self.path=self.root/'manifest.jsonl';self.path.write_text(json.dumps(self.row)+'\n')
    def tearDown(self):self.tmp.cleanup()
    def dataset(self):return ActionFreeDataset(self.root,self.path,Tokenizer())

    def test_passive_prompt_fixed_no_target_fields(self):
        for forbidden in ('n_moved','n_toppled','max_disp','avg_speed','source_object','target_object','direction','mechanism'):
            self.assertNotIn(forbidden,PASSIVE)
        before=self.dataset()[0]
        self.row.update(action='push',n_moved=999,target_phase='fall')
        self.path.write_text(json.dumps(self.row)+'\n')
        self.assertEqual(before,self.dataset()[0])

    def test_pair_config_and_initialization_identical(self):
        other=yaml.safe_load((ROOT/'configs/domino_action_free/stage1_motion_ce.yaml').read_text())
        paired_config(CFG,other);self.assertEqual(CFG['source'],other['source']);self.assertEqual(CFG['revision'],other['revision'])
        other['seed']=43
        with self.assertRaises(ValueError):paired_config(CFG,other)

    def test_same_manifest_both_losses(self):
        self.assertEqual(self.dataset()[0]['input_ids'],self.dataset()[0]['input_ids'])
        self.assertEqual(self.dataset()[0]['labels'].count(102),1024)

    def test_target_alignment_and_prompt_boundary(self):
        x=self.dataset()[0];p=x['prompt_length']
        self.assertEqual(x['input_ids'][p:p+1024],[102]*1024)
        self.assertEqual(x['input_ids'][p-1],7)
        self.assertNotIn(102,x['input_ids'][:p])
        self.assertEqual(x['labels'][p:p+1024],[102]*1024)

    def test_special_tokens_and_padding_masked(self):
        x=self.dataset()[0];y=copy.deepcopy(x);y['input_ids']+= [0];y['labels']+=[-100];y['motion_mask']+=[0]
        batch=collate([x,y],0)
        self.assertEqual(batch['labels'][0,-1],-100);self.assertEqual(batch['motion_mask'][0,-1],0)
        self.assertTrue(all(t==-100 for t in x['labels'][:x['prompt_length']]));self.assertEqual(x['labels'][-1],-100)

    def test_pixel_to_token_spatial_mapping(self):
        mask=np.zeros((512,512),bool);mask[7*16+2,19*16+3]=True
        out=pool_mask(mask);self.assertEqual(np.flatnonzero(out).tolist(),[7*32+19])

    def test_small_motion_survives_pool(self):
        mask=np.zeros((512,512),bool);mask[200,255]=True
        self.assertEqual(pool_mask(mask).sum(),1)

    def test_padding_excluded_and_dilation_recorded(self):
        a=np.zeros((512,512,3),np.uint8);b=a.copy();b[:100]=255;b[200:203,200:203]=255
        mask,_=motion_mask(Image.fromarray(a),Image.fromarray(b),MASK)
        self.assertFalse(mask[:112].any());self.assertGreater(mask.sum(),9)

    def test_static_loss_no_nan(self):
        logits=torch.randn(1,5,8,requires_grad=True);labels=torch.tensor([[-100,-100,3,4,-100]])
        total,g,m=losses(logits,labels,torch.zeros(1,5),1)
        self.assertEqual(m.item(),0);self.assertEqual(total.item(),g.item());total.backward();self.assertTrue(torch.isfinite(logits.grad).all())

    def test_global_supervises_nonmotion_targets(self):
        logits=torch.zeros(1,5,8,requires_grad=True);labels=torch.tensor([[-100,-100,3,4,-100]])
        total,g,m=losses(logits,labels,torch.tensor([[0.,0.,1.,0.,0.]]),1);total.backward()
        self.assertGreater(logits.grad[0,2].abs().sum().item(),0)
        self.assertEqual(logits.grad[0,0].abs().sum().item(),0)

    def test_motion_gradient_only_motion_targets(self):
        logits=torch.randn(1,5,8,requires_grad=True);labels=torch.tensor([[-100,-100,3,4,-100]])
        _,_,m=losses(logits,labels,torch.tensor([[1.,1.,1.,0.,1.]]),1);m.backward()
        self.assertGreater(logits.grad[0,1].abs().sum().item(),0);self.assertEqual(logits.grad[0,2].abs().sum().item(),0)
        self.assertEqual(logits.grad[0,0].abs().sum().item(),0)

    def test_B1_motion_does_not_affect_total(self):
        logits=torch.randn(1,4,8);labels=torch.tensor([[-100,3,4,-100]])
        a=losses(logits,labels,torch.zeros(1,4),0)[0];b=losses(logits,labels,torch.ones(1,4),0)[0]
        self.assertEqual(a,b)

    def test_shifted_cross_entropy_exact(self):
        logits=torch.randn(1,4,8);labels=torch.tensor([[-100,3,4,-100]])
        total,_,_=losses(logits,labels,torch.zeros(1,4),0)
        self.assertAlmostEqual(total.item(),torch.nn.functional.cross_entropy(logits[0,:2],torch.tensor([3,4])).item())

    def test_split_leakage_rejected(self):
        with self.assertRaises(ValueError):check_splits([self.row,{**self.row,'transition_id':'x','split':'val'}])

    def test_test_cannot_select_lambda(self):
        b=copy.deepcopy(CFG);m=copy.deepcopy(CFG);m['lambda_motion']=1;b['lambda_selection_split']=m['lambda_selection_split']='id_test'
        with self.assertRaises(ValueError):paired_config(b,m)

    def test_paired_steps_tokens_identical(self):
        m=yaml.safe_load((ROOT/'configs/domino_action_free/stage1_motion_ce.yaml').read_text())
        self.assertEqual(CFG['overfit_steps']*CFG['gradient_accumulation']*1024,m['overfit_steps']*m['gradient_accumulation']*1024)

    def test_save_restore_optimizer_and_rng(self):
        torch.manual_seed(42);m=torch.nn.Linear(3,2);o=torch.optim.AdamW(m.parameters(),lr=.01)
        loss=m(torch.ones(1,3)).square().sum();loss.backward();o.step()
        state={'model':m.state_dict(),'optimizer':o.state_dict(),'rng':torch.get_rng_state()};torch.save(state,self.root/'state.pt')
        expected=m(torch.ones(1,3)).detach();random_expected=torch.rand(4)
        restored=torch.load(self.root/'state.pt',weights_only=True);m.weight.data.zero_();m.load_state_dict(restored['model']);o.load_state_dict(restored['optimizer']);torch.set_rng_state(restored['rng'])
        torch.testing.assert_close(m(torch.ones(1,3)),expected);torch.testing.assert_close(torch.rand(4),random_expected)

    def test_fixed_generation_seed(self):
        a=generation_seed(42,'r0');self.assertEqual(a,generation_seed(42,'r0'));self.assertNotEqual(a,generation_seed(43,'r0'))

    def test_empty_mask_and_decode_failure_metrics(self):
        image=Image.new('RGB',(512,512),(128,128,128));mask=np.zeros((512,512),bool)
        result=image_metrics(image,image,image,mask,CFG['evaluation'])
        self.assertIsNone(result['motion_psnr']);self.assertIsNone(result['motion_ssim']);self.assertEqual(result['source_copy_rate'],1)
        result=image_metrics(image,image,None,mask,CFG['evaluation']);self.assertEqual(result['valid_image_rate'],0);self.assertIsNone(result['global_psnr'])

    def test_bootstrap_matches_pairs_not_position(self):
        a=[{'run_id':'a','x':2},{'run_id':'b','x':3}];b=[{'run_id':'b','x':4},{'run_id':'a','x':3}]
        result=paired_bootstrap(a,b,'x');self.assertEqual(result['mean'],1);self.assertEqual(result['ci95'],[1,1])
        with self.assertRaises(ValueError):paired_bootstrap(a,b[:1],'x')

    def test_otsu_is_frozen_train_statistic(self):
        hist=np.zeros(256);hist[0]=100;hist[100]=100
        self.assertTrue(0<otsu(hist)<100/255)


if __name__=='__main__':unittest.main()
