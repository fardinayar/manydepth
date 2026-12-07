"""Exercise worker handoff and final aggregation without a GPU or training."""

import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from manydepth.config import TrainConfig, load_yaml_with_extends

ROOT = Path(__file__).resolve().parents[1]


class ParallelQueueTests(unittest.TestCase):
    def prepare(self, root, other_state=None):
        (root/'manydepth').symlink_to(ROOT/'manydepth', target_is_directory=True)
        (root/'ablation.sh').write_bytes((ROOT/'ablation.sh').read_bytes())
        binary = root/'bin'
        binary.mkdir()
        driver = binary/'nvidia-smi'
        driver.write_text('#!/bin/sh\nprintf "0, test, GPU-0, 46068, 30000\\n1, test, GPU-1, 46068, 30000\\n2, test, GPU-2, 46068, 30000\\n"\n')
        driver.chmod(0o755)
        c = TrainConfig.from_dict(load_yaml_with_extends(
            ROOT/'configs/ablations/vitb_gps_incremental/log_only_seed_1.yaml')[0]).to_dict()
        c.update(model_name='completed', log_dir=str(root/'models'))
        config = root/'config.yaml'
        config.write_text(json.dumps(c))
        final = Path(c['log_dir'])/c['model_name']/'models/weights_4'
        final.mkdir(parents=True)
        for name in ('encoder.pth', 'depth.pth'):
            (final/name).touch()
        for suffix in ('errors', 'metric_errors'):
            np.save(final/f'multi_eigen_benchmark_{suffix}.npy', np.ones((652, 7)))
        runlist = root/'runs.txt'
        runlist.write_text(str(config)+'\n')
        queue = root/'outs/worker'
        summary = root/'summary_plan.json'
        summary.write_text(json.dumps({'output_dir': str(root/'summary'), 'total_seeds': [1],
            'resolved_configs': {str(config): c}, 'summary_groups': {'example': [str(config)]}}))
        plan = {'allowed_gpu_indices': [2], 'preferred_gpu_index': 2, 'total_seeds': [1],
                'run_list': str(runlist), 'output_dir': str(queue), 'source_sha256': {},
                'resolved_configs': {str(config): c}, 'wait_for_gpu_lock': True}
        if other_state is not None:
            other = root/'other_status.json'
            other.write_text(json.dumps({'state': other_state}))
            plan.update(summary_plan=str(summary), summary_wait_for_queues=[str(other)])
            sleeper = binary/'sleep'
            sleeper.write_text('#!/bin/sh\nflock -n "$TEST_GPU_LOCK" -c true || exit 9\n'
                +shlex.quote(sys.executable)+' -c '
                +shlex.quote('import json,sys;from pathlib import Path;Path(sys.argv[1]).write_text(json.dumps({"state":"complete"}))')
                +' "$TEST_OTHER_STATUS"\n')
            sleeper.chmod(0o755)
        filename = root/'plan.json'
        filename.write_text(json.dumps(plan))
        env = {**os.environ, 'PATH': str(binary)+os.pathsep+os.environ['PATH'],
               'MANYDEPTH_PYTHON': sys.executable, 'TEST_GPU_LOCK': str(root/'outs/.vitb_gpu_2.lock'),
               'TEST_OTHER_STATUS': str(root/'other_status.json')}
        command = ['bash', str(root/'ablation.sh'), '--suite', str(filename)]
        return command, env, queue

    def test_summary_waits_for_other_worker_and_releases_gpu_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, env, queue = self.prepare(root, 'training')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(json.loads((queue/'queue_status.json').read_text())['state'], 'complete')
            self.assertEqual(json.loads((root/'other_status.json').read_text())['state'], 'complete')
            self.assertTrue((root/'summary/results.json').is_file())

    def test_failed_other_worker_blocks_final_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, env, queue = self.prepare(root, 'needs_input')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Other worker did not complete', result.stderr)
            self.assertEqual(json.loads((queue/'queue_status.json').read_text())['state'], 'needs_input')
            self.assertFalse((root/'summary/results.json').exists())

    def test_waiting_worker_takes_over_without_retraining_completed_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, env, queue = self.prepare(root)
            (root/'outs').mkdir(exist_ok=True)
            with (root/'outs/.vitb_gpu_2.lock').open('w') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    deadline = time.monotonic()+10
                    status = {}
                    while time.monotonic()<deadline and process.poll() is None:
                        path = queue/'queue_status.json'
                        if path.is_file():
                            status = json.loads(path.read_text())
                            if status.get('state')=='waiting_for_gpu_lock':
                                break
                        time.sleep(.02)
                    self.assertEqual(status.get('state'), 'waiting_for_gpu_lock')
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    stdout, stderr = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, stdout+stderr)
            self.assertIn('SKIP complete: completed', stdout)
            self.assertNotIn('PREFLIGHT:', stdout)
            self.assertEqual(json.loads((queue/'queue_status.json').read_text())['state'], 'complete')

    def test_idle_gpu_policy_rejects_active_process_despite_free_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, env, queue = self.prepare(root)
            filename = root/'plan.json'
            plan = json.loads(filename.read_text())
            plan['require_idle_gpu'] = True
            filename.write_text(json.dumps(plan))
            driver = root/'bin/nvidia-smi'
            driver.write_text('#!/bin/sh\ncase "$*" in\n'
                '  *query-compute-apps*) printf "GPU-2, 123\\n" ;;\n'
                '  *) printf "0, test, GPU-0, 46068, 30000\\n1, test, GPU-1, 46068, 30000\\n2, test, GPU-2, 46068, 30000\\n" ;;\nesac\n')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('active compute process', result.stderr)
            self.assertNotIn('SKIP complete:', result.stdout)
            self.assertEqual(json.loads((queue/'queue_status.json').read_text())['state'], 'needs_input')

    def test_idle_gpu_policy_checks_only_the_selected_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command, env, queue = self.prepare(root)
            filename = root/'plan.json'
            plan = json.loads(filename.read_text())
            plan['require_idle_gpu'] = True
            filename.write_text(json.dumps(plan))
            driver = root/'bin/nvidia-smi'
            driver.write_text('#!/bin/sh\ncase "$*" in\n'
                '  *query-compute-apps*) printf "GPU-0, 123\\n" ;;\n'
                '  *) printf "0, test, GPU-0, 46068, 30000\\n1, test, GPU-1, 46068, 30000\\n2, test, GPU-2, 46068, 30000\\n" ;;\nesac\n')
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(json.loads((queue/'queue_status.json').read_text())['state'], 'complete')


if __name__ == '__main__':
    unittest.main()
