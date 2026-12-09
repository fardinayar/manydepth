"""Verify the high-resolution Table 2 run matches the released Large recipe."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends

FOLDER = Path('configs/ablations/vitb_table2')
CONFIG = str(FOLDER/'vitb_highres.yaml')


class Table2SuiteTests(unittest.TestCase):
    def test_training_settings_match_large_except_declared_controls(self):
        new = TrainConfig.from_dict(load_yaml_with_extends(CONFIG)[0]).to_dict()
        large = TrainConfig.from_dict(load_yaml_with_extends(
            'released/mdp_518_vitl/weights_4/config.yaml')[0]).to_dict()
        for c in (new, large):
            # The legacy None policy enables CLS gradients when the head is enabled.
            if c['train_cls_token'] is None:
                c['train_cls_token'] = c['use_cls_scale_shift']
        allowed = {'data_path', 'log_dir', 'model_name', 'depth_anything_encoder',
                   'pytorch_random_seed', 'dataloader_seed', 'isolate_cls_head_rng',
                   'pose_weights_init', 'save_frequency', 'log_frequency',
                   'eval_split', 'save_pred_disps'}
        different = {k for k in new if new[k] != large[k]}
        self.assertEqual(different, allowed)
        self.assertEqual((new['height'], new['width']), (378, 1246))
        self.assertEqual((new['batch_size'], new['gradient_accumulation_steps']), (2, 6))
        self.assertEqual(new['num_epochs'], 5)
        self.assertEqual(new['max_depth'], 300.)
        self.assertEqual(new['encoder_token_lr_coef'], 0.)
        self.assertEqual((new['lora_encoder_rank'], new['lora_decoder_rank']), (16, 16))
        self.assertFalse(new['pose_from_scratch'])
        self.assertIsNone(new['load_weights_folder'])

    def test_gpu_two_must_be_empty_and_recipe_is_frozen(self):
        plan = json.loads((FOLDER/'plan.json').read_text())
        self.assertEqual(plan['allowed_gpu_indices'], [2])
        self.assertTrue(plan['require_idle_gpu'] and plan['wait_for_gpu'])
        self.assertEqual(plan['input_resolution'], [378, 1246])
        self.assertEqual(list(plan['resolved_configs']), [CONFIG])
        self.assertEqual(plan['resolved_configs'][CONFIG],
                         TrainConfig.from_dict(load_yaml_with_extends(CONFIG)[0]).to_dict())
        for path in ('checkpoints/depth_anything_v2_vitb.pth',
                     'checkpoints/pose_encoder_R18.pth', 'checkpoints/pose_R18.pth'):
            self.assertIn(path, plan['source_sha256'])

    def test_queue_allows_high_resolution_only_with_an_explicit_suite(self):
        # Test resolution validation against the current queue. Historical source
        # hashes remain frozen and deliberately reject later source changes.
        plan = json.loads((FOLDER/'plan.json').read_text())
        plan['source_sha256'] = {}
        with tempfile.TemporaryDirectory() as temporary:
            current_plan = Path(temporary)/'plan.json'
            current_plan.write_text(json.dumps(plan))
            accepted = subprocess.run(['bash', 'ablation.sh', '--suite', str(current_plan),
                                       '--validate-only'], capture_output=True, text=True, timeout=30)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertIn('vitb_table2_highres_seed1', accepted.stdout)
        rejected = subprocess.run(['bash', 'ablation.sh', '--validate-only', CONFIG],
                                   capture_output=True, text=True, timeout=30)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('requested ViT-B resolution', rejected.stderr)


if __name__ == '__main__':
    unittest.main()
