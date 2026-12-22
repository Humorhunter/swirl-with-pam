"""Shared-GPU permission and headroom policies; do not allocate a real GPU."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from domino_action_free.launch import snapshot
from domino_action_free.train import limit_gpu_memory


class Resources(unittest.TestCase):
    cards='0, GPU-zero, 81920, 44058, 36991, 75\n4, GPU-four, 81920, 48594, 32455, 100\n1, GPU-one, 81920, 61373, 19677, 94\n'
    apps='GPU-zero, 123, 44000\nGPU-four, 456, 48000\nGPU-one, 789, 61000\n'

    def test_shared_cards_selected_by_free_memory_not_utilization(self):
        with patch('domino_action_free.launch.subprocess.check_output',side_effect=[self.cards,self.apps]):
            result=snapshot(allow_shared=True)
        self.assertEqual([g['index'] for g in result['gpus'] if g['available']],[0,4])
        self.assertEqual([p['pid'] for p in result['processes']],[123,456,789])

    def test_default_does_not_silently_authorize_sharing(self):
        with patch('domino_action_free.launch.subprocess.check_output',side_effect=[self.cards,self.apps]):
            result=snapshot()
        self.assertFalse(any(g['available'] for g in result['gpus']))

    def test_reserve_is_required_even_with_free_memory(self):
        with patch('domino_action_free.launch.subprocess.check_output',side_effect=[self.cards,self.apps]):
            result=snapshot(allow_shared=True,memory_budget_mib=32768,reserve_mib=4096)
        self.assertEqual([g['index'] for g in result['gpus'] if g['available']],[0])

    def test_uses_reported_free_not_total_minus_used(self):
        cards='0, GPU-zero, 81920, 44000, 30000, 70\n'
        with patch('domino_action_free.launch.subprocess.check_output',side_effect=[cards,self.apps]):
            self.assertFalse(snapshot(allow_shared=True)['gpus'][0]['available'])

    def test_allocator_cap_is_applied_before_model_loading(self):
        with patch.dict(os.environ,{'DOMINO_GPU_MEMORY_LIMIT_MIB':'27648'}), \
             patch('torch.cuda.get_device_properties',return_value=SimpleNamespace(total_memory=80*1024**3)), \
             patch('torch.cuda.set_per_process_memory_fraction') as setter:
            report=limit_gpu_memory()
        setter.assert_called_once_with(27/80,device=0)
        self.assertEqual(report['pytorch_allocator_limit_mib'],27648)


if __name__=='__main__':unittest.main()
