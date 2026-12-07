"""Pairing, aggregation and resource-wait behavior for the SSI ablation."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from manydepth.config import TrainConfig, load_yaml_with_extends

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'manydepth'))
from evaluate_vitb_ablation import pair_configurations, summarize_suite
from evaluate_teacher_boundary_f1 import score_frame


class SSIScopeSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((ROOT/'configs/ablations/vitb_ssi_scope/plan.json').read_text())

    def test_three_global_runs_only_change_region_and_output_names(self):
        self.assertEqual(self.plan['total_seeds'], [1, 2, 3])
        self.assertEqual(self.plan['allowed_gpu_indices'], [2])
        self.assertEqual(len(self.plan['resolved_configs']), 3)
        for pair in self.plan['boundary_pairs']:
            configs = pair_configurations(ROOT, 'lowres', pair['first_config'], pair['second_config'], 'ssi_scope')
            local, full = (configs[name].to_dict() for name in ['patch_ssi', 'global_ssi'])
            differences = {k for k in local if local[k] != full[k]}
            self.assertEqual(differences, {'model_name', 'log_dir', 'consistency_patch_size'})
            self.assertEqual(local['consistency_patch_size'], [32, 32])
            self.assertEqual(full['consistency_patch_size'], [182, 630])
            self.assertEqual(full['num_epochs'], 5)
            self.assertTrue(full['use_cls_scale_shift'])
            self.assertFalse(full['no_consistency_loss'] or full['consistency_global_ssi'])
            self.assertEqual(full['batch_size']*full['gradient_accumulation_steps'], 12)

    def test_scope_pair_rejects_different_seeds(self):
        first, second = self.plan['boundary_pairs'][:2]
        with self.assertRaisesRegex(ValueError, 'configurations differ'):
            pair_configurations(ROOT, 'lowres', first['first_config'], second['second_config'], 'ssi_scope')

    def test_generic_boundary_names_preserve_the_existing_scores(self):
        depth = np.full((40, 80), 10., np.float32)
        depth[:, 40:] = 20
        original = {'large_raw': 100/depth+2, 'with_head': 1/depth, 'without_head': 1/depth}
        old, _ = score_frame(original, depth)
        generic = {'large_raw': original['large_raw'], 'patch_ssi': original['with_head'],
                   'global_ssi': original['without_head']}
        new, _ = score_frame(generic, depth, names=['patch_ssi', 'global_ssi'])
        self.assertEqual(old['with_head'], new['patch_ssi'])
        self.assertEqual(old['without_head'], new['global_ssi'])

    def test_summary_uses_training_seed_sample_sd(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {'total_seeds': [1, 2, 3], 'output_dir': str(root/'summary'),
                    'resolved_configs': {}, 'summary_groups': {}, 'boundary_pairs': []}
            for group in ['patch_ssi', 'whole_image_ssi', 'without_ssi']:
                keys = []
                for seed in [1, 2, 3]:
                    name = f'{group}_{seed}'
                    path = root/name/'models/weights_4'
                    path.mkdir(parents=True)
                    for suffix in ['errors', 'metric_errors']:
                        np.save(path/f'multi_eigen_benchmark_{suffix}.npy', np.full((652, 7), seed/100.))
                    plan['resolved_configs'][name] = {'log_dir': str(root), 'model_name': name,
                                                       'num_epochs': 5, 'pytorch_random_seed': seed}
                    keys.append(name)
                plan['summary_groups'][group] = keys
            filename = root/'plan.json'
            filename.write_text(json.dumps(plan))
            result = summarize_suite(filename)
            stats = result['groups']['whole_image_ssi']['unscaled']
            self.assertAlmostEqual(stats['mean']['abs_rel'], .02)
            self.assertAlmostEqual(stats['sample_std']['abs_rel'], .01)

    def test_busy_gpu_waits_without_starting_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'manydepth').symlink_to(ROOT/'manydepth', target_is_directory=True)
            (root/'ablation.sh').write_text((ROOT/'ablation.sh').read_text())
            binary = root/'bin'
            binary.mkdir()
            driver = binary/'nvidia-smi'
            driver.write_text('#!/bin/sh\nprintf "0, test, GPU-0, 46068, 30000\\n1, test, GPU-1, 46068, 30000\\n2, test, GPU-2, 46068, 1000\\n"\n')
            driver.chmod(0o755)
            config = str(ROOT/'configs/ablations/vitb_ssi_scope/global_seed_1.yaml')
            c = TrainConfig.from_dict(load_yaml_with_extends(config)[0]).to_dict()
            run_list = root/'runs.txt'
            run_list.write_text(config+'\n')
            plan = {'allowed_gpu_indices': [2], 'preferred_gpu_index': 2,
                    'run_list': str(run_list), 'output_dir': str(root/'outs/queue'),
                    'wait_for_gpu': True, 'source_sha256': {},
                    'resolved_configs': {config: c}, 'total_seeds': [1]}
            filename = root/'plan.json'
            filename.write_text(json.dumps(plan))
            env = {**os.environ, 'PATH': str(binary)+os.pathsep+os.environ['PATH'],
                   'MANYDEPTH_PYTHON': sys.executable}
            process = subprocess.Popen(['bash', str(root/'ablation.sh'), '--suite', str(filename)],
                                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True)
            try:
                status = root/'outs/queue/queue_status.json'
                deadline = time.monotonic()+10
                while time.monotonic()<deadline and not status.exists() and process.poll() is None:
                    time.sleep(.05)
                self.assertIsNone(process.poll())
                data = json.loads(status.read_text())
                self.assertEqual(data['state'], 'waiting_for_gpu')
                self.assertEqual(data['physical_gpu'], 2)
                self.assertIsNone(data['child_pid'])
            finally:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)


if __name__ == '__main__':
    unittest.main()
