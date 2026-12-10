"""Validate the one-seed Small-backbone GPS clipping comparison."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends

FOLDER = Path('configs/ablations/vits_gps_clipping')


class VitsGPSClippingTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((FOLDER/'plan.json').read_text())

    def test_two_fresh_single_seed_runs_change_only_the_residual_cap(self):
        paths = [s for s in Path(self.plan['run_list']).read_text().splitlines()
                 if s and not s.startswith('#')]
        self.assertEqual(paths, list(self.plan['resolved_configs']))
        self.assertEqual(len(paths), 2)
        configs = [TrainConfig.from_dict(load_yaml_with_extends(p)[0]).to_dict() for p in paths]
        for path, c in zip(paths, configs):
            self.assertEqual(c, self.plan['resolved_configs'][path])
            self.assertEqual((c['depth_anything_encoder'], c['height'], c['width']), ('vits', 182, 630))
            self.assertEqual((c['pytorch_random_seed'], c['dataloader_seed']), (1, 1))
            self.assertEqual((c['batch_size'], c['gradient_accumulation_steps'], c['num_epochs']), (12, 1, 5))
            self.assertTrue(c['gps_filter_low_motion'] and c['use_cls_scale_shift'])
            self.assertTrue(c['train_cls_token'] and c['isolate_cls_head_rng'])
            self.assertEqual(c['consistency_patch_size'], [32, 32])
            self.assertIsNone(c['load_weights_folder'])
        first, second = configs
        self.assertEqual({k for k in first if first[k] != second[k]}, {'model_name', 'gps_log_residual_clip'})
        self.assertIsNone(first['gps_log_residual_clip'])
        self.assertEqual(second['gps_log_residual_clip'], 5.)
        self.assertEqual(self.plan['preflight_references'][paths[1]],
                         str(Path(first['log_dir'])/first['model_name']/'preflight.json'))

    def test_small_backbone_requires_an_explicit_matching_suite(self):
        command = ['bash', 'ablation.sh', '--validate-only']
        # Exercise current backbone validation without rewriting historical
        # source hashes, which intentionally reject later source changes.
        current_plan = dict(self.plan)
        current_plan['source_sha256'] = {}
        with tempfile.TemporaryDirectory() as temporary:
            filename = Path(temporary)/'plan.json'
            filename.write_text(json.dumps(current_plan))
            accepted = subprocess.run(command+['--suite', str(filename)],
                                      capture_output=True, text=True, timeout=30)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(len(accepted.stdout.splitlines()), 2)
        config = next(iter(self.plan['resolved_configs']))
        rejected = subprocess.run(command+[config], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('requested ViT-B resolution', rejected.stderr)
        with tempfile.TemporaryDirectory() as temporary:
            current_plan.pop('depth_anything_encoder')
            filename = Path(temporary)/'plan.json'
            filename.write_text(json.dumps(current_plan))
            rejected = subprocess.run(command+['--suite', str(filename)],
                                      capture_output=True, text=True, timeout=30)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('requested ViT-B resolution', rejected.stderr)

    def test_gpu_two_is_excluded_and_source_changes_are_rejected(self):
        self.assertEqual(self.plan['allowed_gpu_indices'], [0, 1])
        self.assertEqual(self.plan['preferred_gpu_index'], 1)
        self.assertEqual(self.plan['total_seeds'], [1])
        rejected = subprocess.run(['bash', 'ablation.sh', '--gpu', '2', '--suite',
                                   str(FOLDER/'plan.json'), '--list'], capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('not allowed by this suite', rejected.stderr)
        with tempfile.TemporaryDirectory() as temporary:
            self.plan['source_sha256']['ablation.sh'] = '0'*64
            filename = Path(temporary)/'plan.json'
            filename.write_text(json.dumps(self.plan))
            rejected = subprocess.run(['bash', 'ablation.sh', '--suite', str(filename), '--validate-only'],
                                      capture_output=True, text=True, timeout=30)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn('Source/config mismatch: ablation.sh', rejected.stderr)


if __name__ == '__main__':
    unittest.main()
