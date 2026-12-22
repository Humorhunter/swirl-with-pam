import unittest
import os
import select
import subprocess
import sys
import torch
from test_natural_language_idm import Tokenizer
from natural_language_idm.paired_probe import frame_sequence, restricted_logits, process_fd
from natural_language_idm.protocol import PlainTextOnly


class ProbeTests(unittest.TestCase):
    def test_process_exit_event_without_polling(self):
        child=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read(1)'],stdin=subprocess.PIPE)
        fd=process_fd(child.pid)
        try:
            child.stdin.close()
            self.assertTrue(select.select([fd],[],[],5)[0])
        finally:
            os.close(fd);child.wait(timeout=5)

    def test_first_target_only_and_mask(self):
        tok=Tokenizer();history=torch.full((3,1024),256001)
        times=[0.,.1,.2,.7,1.2];z=tok.encode('The ball moves left.')+[1]
        prompt=frame_sequence(tok,history,times,z)
        full=frame_sequence(tok,history,times,z,torch.full((1024,),256003))
        at=full['prompt_length']
        self.assertEqual(at,len(prompt['input_ids']))
        self.assertTrue(torch.equal(prompt['input_ids'],full['input_ids'][:at]))
        self.assertEqual(int((full['labels']!=-100).sum()),1024)
        self.assertTrue((full['labels'][:at]==-100).all())
        self.assertTrue((full['labels'][at:]==256003).all())

    def test_text_normalization_matches_sampling_mask(self):
        tok=Tokenizer();torch.manual_seed(42);raw=torch.randn(1,264192)
        masked=PlainTextOnly(tok)(None,raw.clone())/.8
        policy,offset=restricted_logits(raw.clone(),'text',[0,2,7,8,9,10],.8)
        expected=torch.log_softmax(masked,-1)[:,:256000]
        self.assertEqual(offset,0)
        self.assertTrue(torch.allclose(torch.log_softmax(policy,-1),expected))
        self.assertTrue(torch.isfinite(policy[0,1]))

    def test_image_policy_and_full_reward_differ(self):
        raw=torch.zeros(264192);image,offset=restricted_logits(raw,'image',[],.8)
        full,_=restricted_logits(raw,'full',[],1.)
        self.assertEqual(offset,256000);self.assertEqual(len(image),8192)
        self.assertAlmostEqual(torch.log_softmax(image,-1)[0].item(),-9.010913,places=5)
        self.assertLess(torch.log_softmax(full,-1)[256000].item(),torch.log_softmax(image,-1)[0].item())


if __name__=='__main__':unittest.main()
