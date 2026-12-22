import tempfile
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from transformers import GemmaConfig, GemmaForCausalLM

from future_frame.data import make_sequence, SequenceDataset, OFFSET
from future_frame.model import StateDynamics, residuals, insert_prefix, chunked_ce, supervised_loss


class Tokenizer:
    bos_token_id = 2
    def encode(self, text, add_special_tokens=False):
        return [7 if text == '<boi>' else 8] if text in ('<boi>', '<eoi>') else [10, 11]


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_causal_prompt_and_target_only_labels(self):
        args = (Tokenizer(), [[20]*4, [21]*4, [22]*4])
        a = make_sequence(*args, [[23]*4, [24]*4], [0, 1, 2, 3, 4], frame_tokens=4)
        b = make_sequence(*args, [[25]*4, [26]*4], [0, 1, 2, 3, 4], frame_tokens=4)
        self.assertTrue(torch.equal(a['input_ids'][:a['prompt_length']], b['input_ids'][:b['prompt_length']]))
        self.assertEqual(a['labels'][a['labels'] != -100].tolist(), [23]*4+[24]*4)
        c = make_sequence(*args, [], [0, 1, 2, 3, 4], frame_tokens=4)
        self.assertTrue(torch.equal(c['input_ids'], a['input_ids'][:a['prompt_length']]))

    def test_inference_does_not_open_targets_or_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            Image.new('RGB', (128, 128)).save(root/'history.png')
            torch.save(torch.full((1024,), OFFSET), root/'history.pt')
            row = dict(scene_id='a', split='train', history_rgb=['history.png']*3,
                       history_vq=['history.pt']*3, target_rgb=['MISSING']*2,
                       target_vq=['MISSING']*2, supervision='MISSING', timestamps=[0, 1, 2, 3, 4])
            (root/'manifest.jsonl').write_text(json.dumps(row)+'\n')
            ds = SequenceDataset(root, 'train', Tokenizer())
            self.assertEqual(ds.inputs(0)['rgb'].shape, (3, 3, 128, 128))
            with self.assertRaises(FileNotFoundError):
                ds[0]
            (root/'manifest.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row | {'split': 'val'})+'\n')
            with self.assertRaisesRegex(ValueError, 'crosses'):
                SequenceDataset(root, 'train', Tokenizer())

    def test_exact_chunked_ce_matches_gemma_and_gradient(self):
        cfg = GemmaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                          num_attention_heads=2, num_key_value_heads=2, head_dim=16)
        model = GemmaForCausalLM(cfg).eval()
        ids = torch.tensor([[2, 7, 20, 8, 7, 23, 24, 8]])
        labels = torch.tensor([[-100]*5+[23, 24, -100]])
        ref = model(ids, labels=labels).loss
        hidden = model.model(ids).last_hidden_state
        loss = chunked_ce(hidden, labels, model.get_output_embeddings(), chunk=1)
        self.assertTrue(torch.allclose(loss, ref, atol=1e-6))
        expected = torch.autograd.grad(ref, model.model.embed_tokens.weight, retain_graph=True)[0]
        actual = torch.autograd.grad(loss, model.model.embed_tokens.weight)[0]
        self.assertTrue(torch.allclose(actual, expected, atol=2e-6))

    def test_ballistic_residual_and_contact_mask(self):
        times = torch.tensor([0., .1, .2])
        states = torch.zeros(1, 3, 6)
        states[0, :, 2] = 3-5.*times**2
        states[0, :, 5] = -10.*times
        kin, grav = residuals(states, times, torch.ones(1, 2), torch.ones(1, 2))
        self.assertLess(float(kin+grav), 1e-10)
        states[0, -1, 5] += 1
        kin, grav = residuals(states, times, torch.ones(1, 2), torch.ones(1, 2))
        self.assertGreater(float(kin+grav), .1)
        kin, grav = residuals(states, times, torch.zeros(1, 2), torch.zeros(1, 2))
        self.assertEqual(float(kin+grav), 0)

    def test_state_module_gradient_and_save_reload(self):
        model = StateDynamics(32, width=32)
        rgb = torch.rand(1, 3, 3, 32, 32)
        times = torch.tensor([[-2., -1., 0., 1., 2.]])/12
        out = model(rgb, times)
        labels = dict(states=torch.rand(3, 5, 6), history_visible=torch.tensor([True, True, False]),
                      no_contact=torch.ones(3, 2), freeflight=torch.ones(3, 2))
        state, kin, grav = supervised_loss(out, labels, times)
        # Image conditioning must connect back to RGB encoder and dynamics as well.
        (out['prefix'].square().sum()+state+kin+grav).backward()
        for part in (model.encoder, model.dynamics, model.prefix):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters()))
        other = StateDynamics(32, width=32)
        other.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(other(rgb, times)['prefix'], out['prefix']))
        emb, lab = insert_prefix(torch.rand(1, 6, 32), torch.tensor([[-100]*4+[20, 21]]), out['prefix'], 3)
        self.assertEqual(emb.shape[1], 26)
        self.assertEqual(lab[lab != -100].tolist(), [20, 21])


if __name__ == '__main__':
    unittest.main()
