import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import GemmaConfig,GemmaForCausalLM
from domino_pilot.model import GatedDynamics,condition_embeddings,consistency_loss
from domino_pilot.data import DominoSequence
from domino_pilot.collect import aggregate,paired
from domino_action_free.train import tensor_hash


class Tokenizer:
    bos_token_id=2
    def encode(self,text,add_special_tokens=False):
        return [7 if text=='<boi>' else 8] if text in ('<boi>','<eoi>') else [9,10]


class Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(42)

    def test_zero_gate_exact_embeddings_logits_and_greedy_tokens(self):
        cfg=GemmaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=2,head_dim=16,pad_token_id=0,eos_token_id=1)
        model=GemmaForCausalLM(cfg).eval();method=GatedDynamics(32,channels=8,width=16)
        ids=torch.tensor([[2,7,20,21,8,7]])
        embeddings=model.get_input_embeddings()(ids)
        plan=method(torch.rand(1,3,8,8,8),torch.tensor([[-1.,-.5,0,.5,1.]]))
        altered=condition_embeddings(embeddings,plan,[-1],[0])
        self.assertTrue(torch.equal(altered,embeddings))
        self.assertTrue(torch.equal(model(inputs_embeds=altered).logits,model(input_ids=ids).logits))
        args=dict(attention_mask=torch.ones_like(ids),max_new_tokens=5,min_new_tokens=5,do_sample=False,eos_token_id=None)
        self.assertTrue(torch.equal(model.generate(inputs_embeds=altered,**args),model.generate(inputs_embeds=embeddings,**args)))

    def test_gate_can_learn_from_ce_and_residual_is_bounded(self):
        method=GatedDynamics(32,channels=8,width=16)
        plan=method(torch.rand(1,3,8,8,8),torch.tensor([[-1.,-.5,0,.5,1.]]))
        emb=torch.rand(1,12,32);modified=condition_embeddings(emb,plan,[4,10])
        (modified*torch.randn_like(modified)).sum().backward()
        self.assertGreater(abs(float(method.gate.grad)),0)
        with torch.no_grad():method.gate.fill_(10)
        plan=method(torch.rand(1,3,8,8,8),torch.tensor([[-1.,-.5,0,.5,1.]]))
        modified=condition_embeddings(emb,plan,[4,10])
        self.assertTrue(torch.equal(emb[:,[0,1,2,3,5,6,7,8,9,11]],modified[:,[0,1,2,3,5,6,7,8,9,11]]))
        for pos in (4,10):self.assertLessEqual(float((modified[:,pos]-emb[:,pos]).norm()/emb[:,pos].norm()),.10001)

    def test_train_and_second_frame_generation_apply_same_condition(self):
        method=GatedDynamics(32,channels=8,width=16)
        with torch.no_grad():method.gate.fill_(.5)
        plan=method(torch.rand(1,3,8,8,8),torch.tensor([[-1.,-.5,0,.5,1.]]))
        emb=torch.rand(1,12,32)
        teacher=condition_embeddings(emb,plan,[4,10])
        first=condition_embeddings(emb[:,:5],plan,[-1],[0])
        second=condition_embeddings(emb[:,5:11],plan,[-1],[1])
        self.assertTrue(torch.equal(torch.cat((first,second,emb[:,11:]),1),teacher))

    def test_future_supervision_is_detached_and_spatial_features_do_not_collapse(self):
        method=GatedDynamics(32,channels=8,width=16)
        embedding=torch.nn.Embedding(64,32)
        codes=torch.randint(0,64,(1,3,1024))
        history=method.features(embedding,codes)
        self.assertFalse(history.requires_grad)
        self.assertGreater(float(history.std()),0)
        plan=method(history,torch.tensor([[-1.,-.5,0,.5,1.]]))
        target=torch.rand(1,2,8,8,8,requires_grad=True)
        loss,*_=consistency_loss(plan,history,target);loss.backward()
        self.assertIsNone(target.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in method.dynamics.parameters()))
        with torch.no_grad():
            zero,*_=consistency_loss({'future':target.detach()},history,target)
        self.assertEqual(float(zero),0.)

    def test_inference_never_reads_future_files_or_action_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);torch.save(torch.full((1024,),256100),root/'h.pt')
            row=dict(scene_id='scene',sample_id='sample',split='train',history_vq=['h.pt']*3,target_vq=['missing']*2,
                timestamps=[0,.5,1,1.5,2],action={'future_velocity':999})
            (root/'manifest.jsonl').write_text(json.dumps(row)+'\n')
            ds=DominoSequence(root,'train',Tokenizer());before=ds.inputs(0)
            row['action']={'future_velocity':-123}
            (root/'manifest.jsonl').write_text(json.dumps(row)+'\n')
            after=DominoSequence(root,'train',Tokenizer()).inputs(0)
            self.assertTrue(torch.equal(before['input_ids'],after['input_ids']))
            with self.assertRaises(FileNotFoundError):ds[0]

    def test_method_checkpoint_reload(self):
        first=GatedDynamics(32,channels=8,width=16);second=GatedDynamics(32,channels=8,width=16)
        second.load_state_dict(first.state_dict())
        h=torch.rand(1,3,8,8,8);t=torch.tensor([[-1.,-.5,0,.5,1.]])
        self.assertTrue(torch.equal(first(h,t)['future'],second(h,t)['future']))

    def test_scalar_gate_hashing_and_legacy_hash_compatibility(self):
        model=GatedDynamics(32,channels=8,width=16)
        before=tensor_hash(model.state_dict())
        self.assertEqual(len(before),64)
        with torch.no_grad():model.gate.fill_(1)
        self.assertNotEqual(before,tensor_hash(model.state_dict()))
        legacy={'weight':torch.arange(12,dtype=torch.bfloat16).reshape(3,4), 'bias':torch.arange(3.)}
        expected=hashlib.sha256()
        for name,tensor in sorted(legacy.items()):
            expected.update(name.encode());expected.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        self.assertEqual(expected.hexdigest(),tensor_hash(legacy))

    def test_paired_bootstrap_resamples_scenes_not_frames(self):
        rows=[dict(scene_id=s,native_split=split,motion_lpips=value+h*.1)
              for s,split,value in [('a','id_test',.2),('b','id_test',.3),('c','ood_test',.4),('d','ood_test',.5)] for h in (0,1)]
        left=aggregate(rows);right={s:r|{'motion_lpips':r['motion_lpips']-.05} for s,r in left.items()}
        result=paired(left,right,'motion_lpips')
        self.assertEqual(result['n'],4)
        self.assertAlmostEqual(result['mean'],-.05)
        self.assertAlmostEqual(result['ci95'][0],-.05)
        self.assertAlmostEqual(result['ci95'][1],-.05)
        with self.assertRaises(ValueError):paired(left,{k:v for k,v in right.items() if k!='d'},'motion_lpips')


if __name__=='__main__':unittest.main()
