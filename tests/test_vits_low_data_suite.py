"""Guard the fresh ViT-S data-efficiency study's matched training recipe."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends

FOLDER = Path('configs/ablations/vits_low_data')


class VitsLowDataTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((FOLDER/'plan.json').read_text())

    def test_five_fractions_change_only_data_availability_and_output_paths(self):
        paths = [s for s in Path(self.plan['run_list']).read_text().splitlines()
                 if s and not s.startswith('#')]
        self.assertEqual(len(paths), 5)
        self.assertEqual(paths, list(self.plan['resolved_configs']))
        reference = next(iter(self.plan['reference_configs'].values()))
        for pct, path in zip([1, 5, 10, 20, 50], paths):
            c = TrainConfig.from_dict(load_yaml_with_extends(path)[0]).to_dict()
            self.assertEqual(c, self.plan['resolved_configs'][path])
            self.assertEqual(c['data_percent'], pct)
            self.assertEqual({k for k in c if c[k] != reference[k]},
                             {'model_name', 'log_dir', 'data_percent'})
            self.assertEqual((c['depth_anything_encoder'], c['height'], c['width']), ('vits', 182, 630))
            self.assertEqual((c['pytorch_random_seed'], c['dataloader_seed']), (1, 1))
            self.assertEqual((c['batch_size'], c['gradient_accumulation_steps'], c['num_epochs']), (12, 1, 5))
            self.assertTrue(c['use_cls_scale_shift'] and c['gps_filter_low_motion'])
            self.assertIsNone(c['gps_log_residual_clip'])
            self.assertIsNone(c['load_weights_folder'])
            self.assertEqual(self.plan['summary_groups'][f'data_{pct}pct'], [path])

    def test_subsets_have_recorded_fixed_budgets_and_unique_run_names(self):
        selection = self.plan['subset_selection']
        self.assertTrue(selection['nested_prefixes'])
        self.assertEqual(selection['source_training_items'], 39810)
        self.assertEqual(selection['shuffle_seed'], 1)
        for pct, count in [(1, 398), (5, 1990), (10, 3981), (20, 7962), (50, 19905)]:
            subset = selection['subsets'][str(pct)]
            self.assertEqual(subset['unique_target_frames'], count)
            self.assertEqual(subset['effective_samples_per_epoch'], 39810)
            self.assertEqual(subset['total_optimizer_updates'], 16585)
            for key in ['selected_target_list_sha256', 'expanded_target_list_sha256']:
                self.assertEqual(len(subset[key]), 64)
        configs = self.plan['resolved_configs'].values()
        self.assertEqual(len({c['model_name'] for c in configs}), 5)
        self.assertTrue(self.plan['reference_100pct']['reuse_existing_fresh_training'])
        self.assertEqual(self.plan['initialization_reference']['preflight'],
                         'outs/vits_gps_clipping/vits_gps_without_clipping_seed1/preflight.json')

    def test_existing_queue_accepts_the_plan_and_excludes_gpu_two(self):
        # Test the current queue's config/GPU policy. Completed runs retain
        # their original frozen source hashes for snapshot reproduction.
        current_plan = dict(self.plan)
        current_plan['source_sha256'] = {}
        with tempfile.TemporaryDirectory() as temporary:
            filename = Path(temporary)/'plan.json'
            filename.write_text(json.dumps(current_plan))
            accepted = subprocess.run(['bash', 'ablation.sh', '--suite', str(filename),
                                       '--validate-only'], capture_output=True, text=True, timeout=30)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        self.assertEqual(len(accepted.stdout.splitlines()), 5)
        self.assertEqual(self.plan['allowed_gpu_indices'], [0, 1])
        self.assertEqual(self.plan['preferred_gpu_index'], 0)
        rejected = subprocess.run(['bash', 'ablation.sh', '--suite', str(FOLDER/'plan.json'),
                                   '--gpu', '2', '--list'], capture_output=True, text=True)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn('not allowed by this suite', rejected.stderr)


if __name__ == '__main__':
    unittest.main()
