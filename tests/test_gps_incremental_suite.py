"""Matched controls and output handling for the incremental GPS study."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from manydepth.config import TrainConfig, load_yaml_with_extends

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'manydepth'))
from evaluate_vitb_ablation import summarize_suite


class GPSIncrementalSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads((ROOT/'configs/ablations/vitb_gps_incremental/plan.json').read_text())

    def test_only_two_new_stages_are_trained_in_incremental_order(self):
        self.assertEqual(self.plan['allowed_gpu_indices'], [0, 2])
        self.assertEqual(self.plan['total_seeds'], [1, 2, 3])
        self.assertEqual(self.plan['incremental_order'], ['log_only', 'log_low_motion', 'log_low_motion_clipped'])
        paths = [p for p in Path(self.plan['run_list']).read_text().splitlines() if p and not p.startswith('#')]
        self.assertEqual(len(paths), 6)
        self.assertEqual(paths, self.plan['summary_groups']['log_only']+self.plan['summary_groups']['log_low_motion'])
        for path in paths:
            c = TrainConfig.from_dict(load_yaml_with_extends(path)[0]).to_dict()
            self.assertEqual(c, self.plan['resolved_configs'][path])
            self.assertEqual(c['gps_loss_variant'], 'robust_log')
            self.assertIsNone(c['gps_log_residual_clip'])
            self.assertEqual(c['num_epochs'], 5)
            self.assertEqual((c['depth_anything_encoder'], c['height'], c['width']), ('vitb', 182, 630))
            self.assertEqual(c['batch_size']*c['gradient_accumulation_steps'], 12)
            self.assertTrue(c['ignore_high_low_loss_pixels'] and c['use_cls_scale_shift'])
            self.assertEqual(c['consistency_patch_size'], [32, 32])
            self.assertIsNone(c['load_weights_folder'])

    def test_parallel_workers_are_disjoint_and_preserve_training_recipes(self):
        assigned = []
        sessions = []
        queue_dirs = []
        for gpu in (0, 2):
            spec = self.plan['parallel_workers'][str(gpu)]
            worker = json.loads(Path(spec['plan']).read_text())
            self.assertEqual(worker['allowed_gpu_indices'], [gpu])
            self.assertEqual(worker['preferred_gpu_index'], gpu)
            self.assertEqual(len(worker['resolved_configs']), 3)
            self.assertEqual(list(worker['resolved_configs']), spec['configs'])
            listed = [p for p in Path(worker['run_list']).read_text().splitlines() if p and not p.startswith('#')]
            self.assertEqual(listed, spec['configs'])
            for path, config in worker['resolved_configs'].items():
                self.assertEqual(config, self.plan['resolved_configs'][path])
            assigned.extend(spec['configs'])
            sessions.append(worker['tmux_session'])
            queue_dirs.append(worker['output_dir'])
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(assigned), set(self.plan['resolved_configs']))
        self.assertEqual(len(set(sessions)), 2)
        self.assertEqual(len(set(queue_dirs)), 2)
        worker2 = json.loads(Path(self.plan['parallel_workers']['2']['plan']).read_text())
        self.assertTrue(worker2['wait_for_gpu_lock'])
        self.assertEqual(worker2['summary_plan'], 'configs/ablations/vitb_gps_incremental/plan.json')
        self.assertEqual(worker2['summary_wait_for_queues'], [queue_dirs[0]+'/queue_status.json'])

    def test_successive_rows_change_exactly_one_gps_component(self):
        configs = {**self.plan['reference_configs'], **self.plan['resolved_configs']}
        stages = [[configs[p] for p in self.plan['summary_groups'][name]] for name in self.plan['incremental_order']]
        for i in range(3):
            first, second, third = [stage[i] for stage in stages]
            ignored = {'model_name', 'log_dir'}
            self.assertEqual({k for k in first if first[k] != second[k]}-ignored, {'gps_filter_low_motion'})
            self.assertEqual({k for k in second if second[k] != third[k]}-ignored, {'gps_log_residual_clip'})
            self.assertFalse(first['gps_filter_low_motion'])
            self.assertTrue(second['gps_filter_low_motion'])
            self.assertEqual(third['gps_log_residual_clip'], 5.)

    def test_l2_log_reference_is_matched_without_clipping(self):
        for ratio_path, log_path in zip(self.plan['summary_groups']['ratio_l2_low_motion_unclipped'],
                                       self.plan['summary_groups']['log_low_motion']):
            ratio = self.plan['reference_configs'][ratio_path]
            log = self.plan['resolved_configs'][log_path]
            differences = {k for k in ratio if ratio[k] != log[k]}-{'model_name', 'log_dir'}
            self.assertEqual(differences, {'gps_loss_variant'})
            self.assertTrue(log['gps_filter_low_motion'])
            self.assertIsNone(log['gps_log_residual_clip'])

    def test_component_changes_use_paired_seed_differences(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {'total_seeds': [1, 2, 3], 'output_dir': str(root/'summary'), 'resolved_configs': {},
                    'summary_groups': {}, 'boundary_pairs': [],
                    'component_comparisons': [{'component': 'example', 'before': 'before', 'after': 'after'}]}
            for group, factor in [('before', .01), ('after', .011)]:
                keys = []
                for seed in [1, 2, 3]:
                    name = f'{group}_{seed}'
                    output = root/name/'models/weights_4'
                    output.mkdir(parents=True)
                    for suffix in ['errors', 'metric_errors']:
                        np.save(output/f'multi_eigen_benchmark_{suffix}.npy', np.full((652, 7), factor*seed))
                    plan['resolved_configs'][name] = {'log_dir': str(root), 'model_name': name,
                                                       'num_epochs': 5, 'pytorch_random_seed': seed}
                    keys.append(name)
                plan['summary_groups'][group] = keys
            filename = root/'plan.json'
            filename.write_text(json.dumps(plan))
            result = summarize_suite(filename)
            delta = next(r for r in result['component_changes'] if r['mode']=='unscaled' and r['metric']=='abs_rel')
            self.assertAlmostEqual(delta['mean_change'], .002)
            self.assertAlmostEqual(delta['sample_std_change'], .001)

    def test_one_seed_summary_has_no_invented_seed_variability(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {'total_seeds': [1], 'output_dir': str(root/'summary'), 'resolved_configs': {},
                    'summary_groups': {}, 'boundary_pairs': [],
                    'component_comparisons': [{'component': 'clipping', 'before': 'before', 'after': 'after'}]}
            for group, value in [('before', .067), ('after', .066)]:
                output = root/group/'models/weights_4'
                output.mkdir(parents=True)
                for suffix in ['errors', 'metric_errors']:
                    np.save(output/f'multi_eigen_benchmark_{suffix}.npy', np.full((652, 7), value))
                plan['resolved_configs'][group] = {'log_dir': str(root), 'model_name': group,
                                                  'num_epochs': 5, 'pytorch_random_seed': 1}
                plan['summary_groups'][group] = [group]
            filename = root/'plan.json'
            filename.write_text(json.dumps(plan))
            result = summarize_suite(filename)
            for group in result['groups'].values():
                for mode in ('unscaled', 'median_scaled'):
                    self.assertTrue(all(v is None for v in group[mode]['sample_std'].values()))
            self.assertTrue(all(r['sample_std_change'] is None for r in result['component_changes']))
            delta = next(r for r in result['component_changes'] if r['mode']=='unscaled' and r['metric']=='abs_rel')
            self.assertAlmostEqual(delta['mean_change'], -.001)
            json.dumps(result, allow_nan=False)
            self.assertEqual(json.loads((root/'summary/results.json').read_text()), result)

    def test_disk_check_uses_the_actual_run_output_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'manydepth').symlink_to(ROOT/'manydepth', target_is_directory=True)
            (root/'ablation.sh').write_text((ROOT/'ablation.sh').read_text())
            binary = root/'bin'
            binary.mkdir()
            driver = binary/'nvidia-smi'
            driver.write_text('#!/bin/sh\nprintf "0, test, GPU-0, 46068, 30000\\n1, test, GPU-1, 46068, 30000\\n2, test, GPU-2, 46068, 30000\\n"\n')
            driver.chmod(0o755)
            disk = binary/'df'
            disk.write_text('#!/bin/sh\nprintf "%s" "$2" > "$TEST_DF_ARGUMENT"\nprintf "Filesystem 1024-blocks Used Available Capacity Mounted\\nmock 40000000 10000000 30000000 25%% /mock\\n"\n')
            disk.chmod(0o755)
            python = binary/'test-python'
            python.write_text('#!/bin/sh\nfor arg in "$@"; do\n  if [ "$arg" = "--preflight" ]; then exit 0; fi\ndone\nexec "'+sys.executable+'" "$@"\n')
            python.chmod(0o755)
            config = str(ROOT/'configs/ablations/vitb_gps_incremental/log_only_seed_1.yaml')
            c = TrainConfig.from_dict(load_yaml_with_extends(config)[0]).to_dict()
            run_list = root/'runs.txt'
            run_list.write_text(config+'\n')
            plan = {'allowed_gpu_indices': [2], 'preferred_gpu_index': 2, 'total_seeds': [1],
                    'run_list': str(run_list), 'output_dir': str(root/'outs/queue'),
                    'source_sha256': {}, 'resolved_configs': {config: c}}
            filename = root/'plan.json'
            filename.write_text(json.dumps(plan))
            argument = root/'df_argument'
            env = {**os.environ, 'PATH': str(binary)+os.pathsep+os.environ['PATH'],
                   'MANYDEPTH_PYTHON': str(python), 'TEST_DF_ARGUMENT': str(argument)}
            result = subprocess.run(['bash', str(root/'ablation.sh'), '--suite', str(filename), '--preflight-only'],
                                    env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(argument.read_text(), str(Path(c['log_dir'])/c['model_name']))
            status = json.loads((root/'outs/queue/queue_status.json').read_text())
            self.assertEqual(status['state'], 'preflight_complete')


if __name__ == '__main__':
    unittest.main()
