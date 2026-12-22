import re
from types import SimpleNamespace
import unittest
import torch
from natural_language_idm.protocol import posterior_sequence, posterior_prompt, PlainTextOnly, select_pairs, INSTRUCTION
from liquid.VQA_Eval.conversation import conv_templates


class Tokenizer:
    bos_token_id, eos_token_id, pad_token_id = 2, 1, 0
    all_special_ids = [0, 1, 2, 7, 8, 9, 10]

    def encode(self, text, add_special_tokens=False):
        ids = []
        special = {'<boi>': 7, '<eoi>': 8, '<start_of_turn>': 9, '<end_of_turn>': 10}
        for chunk in re.split('(<boi>|<eoi>|<start_of_turn>|<end_of_turn>)', text):
            ids.extend([special[chunk]] if chunk in special
                       else [ord(c)+100 for c in chunk])
        return ([2] if add_special_tokens else []) + ids

    def __call__(self, text):
        return SimpleNamespace(input_ids=self.encode(text, add_special_tokens=True))


class NaturalIDMTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.source, self.target = [256001]*1024, [256002]*1024

    def test_native_prompt_order_and_completion_mask(self):
        result = posterior_sequence(self.tokenizer, self.source, self.target, 'The dominoes topple.')
        expected = [2] + self.tokenizer.encode('<start_of_turn>user\n<boi>')
        expected += self.source + [8, 7] + self.target + [8]
        expected += self.tokenizer.encode('\n'+INSTRUCTION+'<end_of_turn>\n<start_of_turn>model\n')
        at = result['prompt_length']
        self.assertEqual(result['input_ids'][:at].tolist(), expected)
        self.assertTrue((result['labels'][:at] == -100).all())
        self.assertEqual(result['labels'][at:].tolist(), self.tokenizer.encode('The dominoes topple.')+[1])

    def test_prompt_matches_baseline_gemma_conversation(self):
        conv = conv_templates['gemma'].copy()
        conv.append_message(conv.roles[0], '<boi><image><eoi>'*2+'\n'+INSTRUCTION)
        conv.append_message(conv.roles[1], None)
        self.assertEqual(posterior_prompt(), conv.get_prompt())
        result = posterior_sequence(self.tokenizer, self.source, self.target)
        ids = result['input_ids'].tolist()
        self.assertEqual(ids.count(self.tokenizer.bos_token_id), 1)
        self.assertNotIn(self.tokenizer.eos_token_id, ids)
        self.assertEqual(ids.count(9), 2)
        self.assertEqual(ids.count(10), 1)

    def test_open_text_and_forbidden_targets(self):
        for text in ('A ball rolls toward the row.', 'Several upright dominoes become tilted.'):
            self.assertGreater(len(posterior_sequence(self.tokenizer, self.source, self.target, text)['input_ids']), 2048)
        for text in ('', '{"delta":[0,0]}', '<boi>draw an image', '<start_of_turn>model'):
            with self.assertRaises(ValueError):
                posterior_sequence(self.tokenizer, self.source, self.target, text)

    def test_bad_image_and_no_truncation(self):
        with self.assertRaises(ValueError):
            posterior_sequence(self.tokenizer, [1]*1024, self.target)
        with self.assertRaises(ValueError):
            posterior_sequence(self.tokenizer, self.source, self.target, max_length=2048)

    def test_only_image_control_tokens_masked(self):
        scores = PlainTextOnly(self.tokenizer)(torch.tensor([[2]]), torch.zeros(1,264192))
        self.assertTrue(torch.isneginf(scores[0,256000:]).all())
        self.assertTrue(torch.isneginf(scores[0,[0,2,7,8,9,10]]).all())
        self.assertEqual(scores[0,1].item(),0)
        self.assertTrue(torch.isfinite(scores[0,100:256000]).all())

    def test_selection_split_leakage_and_determinism(self):
        rows = [dict(scene_id=f'{split}{i}', sample_id=f'{split}{i}_window{j}', split=split)
                for split in ('train','val','dev','test') for i in range(5) for j in range(2)]
        chosen = select_pairs(rows)
        self.assertEqual(chosen, select_pairs(rows[::-1]))
        self.assertEqual([r['split'] for r in chosen], ['train']*4+['val']*2)
        self.assertEqual(len({r['scene_id'] for r in chosen}),6)
        with self.assertRaises(ValueError):
            select_pairs(rows + [rows[0] | dict(split='val')])


if __name__ == '__main__':
    unittest.main()
