"""Check the missing GPS condition against the completed three-seed controls."""

import json
from pathlib import Path
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends

FOLDER = Path('configs/ablations/vitb_gps_clipping_only')


class ClippingOnlySuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((FOLDER/'plan.json').read_text())
        cls.old = json.loads(Path('configs/ablations/vitb_gps_incremental/plan.json').read_text())

    def test_only_three_new_runs_have_the_missing_filter_combination(self):
        plan = self.plan
        paths = [line for line in Path(plan['run_list']).read_text().splitlines()
                 if line and not line.startswith('#')]
        self.assertEqual(paths, plan['summary_groups']['log_clipped_only'])
        self.assertEqual(set(paths), set(plan['resolved_configs']))
        self.assertEqual(len(paths), 3)
        for seed, path in zip((1, 2, 3), paths):
            c = TrainConfig.from_dict(load_yaml_with_extends(path)[0]).to_dict()
            self.assertEqual(c, plan['resolved_configs'][path])
            self.assertEqual((c['pytorch_random_seed'], c['dataloader_seed']), (seed, seed))
            self.assertEqual((c['height'], c['width']), (182, 630))
            self.assertEqual((c['batch_size'], c['gradient_accumulation_steps']), (12, 1))
            self.assertEqual(c['num_epochs'], 5)
            self.assertEqual(c['gps_loss_variant'], 'robust_log')
            self.assertFalse(c['gps_filter_low_motion'])
            self.assertEqual(c['gps_log_residual_clip'], 5.)
            self.assertIsNone(c['load_weights_folder'])

    def test_new_models_change_one_component_relative_to_neither_and_both(self):
        plan = self.plan
        all_configs = {**plan['reference_configs'], **plan['resolved_configs']}
        for i in range(3):
            new = all_configs[plan['summary_groups']['log_clipped_only'][i]]
            neither = all_configs[plan['summary_groups']['log_only'][i]]
            both = all_configs[plan['summary_groups']['log_low_motion_clipped'][i]]
            for control, allowed in [(neither, 'gps_log_residual_clip'), (both, 'gps_filter_low_motion')]:
                differences = {k for k in new if new[k] != control[k]}-{'model_name', 'log_dir'}
                self.assertEqual(differences, {allowed})

    def test_completed_controls_are_reused_without_recipe_changes(self):
        old_configs = {**self.old['reference_configs'], **self.old['resolved_configs']}
        self.assertEqual(len(self.plan['reference_configs']), 12)
        for path, c in self.plan['reference_configs'].items():
            self.assertEqual(c, old_configs[path])
            self.assertEqual(c, TrainConfig.from_dict(load_yaml_with_extends(path)[0]).to_dict())
        for name in self.old['summary_groups']:
            self.assertEqual(self.plan['summary_groups'][name], self.old['summary_groups'][name])
        comparison = self.plan['primary_comparison']
        self.assertEqual(comparison, {'before': 'log_low_motion', 'after': 'log_clipped_only'})
        for group in self.plan['summary_groups'].values():
            all_configs = {**self.plan['reference_configs'], **self.plan['resolved_configs']}
            self.assertEqual([all_configs[path]['pytorch_random_seed'] for path in group], [1, 2, 3])

    def test_authorized_gpu_policy_and_preflight_matches_each_seed(self):
        plan = self.plan
        self.assertEqual(plan['allowed_gpu_indices'], [0, 1])
        self.assertEqual(plan['preferred_gpu_index'], 0)
        self.assertTrue(plan['wait_for_gpu'])
        self.assertFalse(plan['require_idle_gpu'])
        for path, c in plan['resolved_configs'].items():
            seed = c['pytorch_random_seed']
            self.assertEqual(plan['preflight_references'][path],
                             f'outs/vitb_gps_incremental/vitb_gps_log_only_seed{seed}/preflight.json')
        for filename in ('ablation.sh', 'checkpoints/depth_anything_v2_vitb.pth',
                         'checkpoints/pose_encoder_R18.pth', 'checkpoints/pose_R18.pth'):
            self.assertIn(filename, plan['source_sha256'])


if __name__ == '__main__':
    unittest.main()
