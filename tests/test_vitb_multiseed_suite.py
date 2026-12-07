"""Recipe and pairing controls for additional training seeds."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manydepth"))
from evaluate_vitb_ablation import pair_configurations


class VitbMultiseedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_path = ROOT / "configs/ablations/vitb_multiseed/plan.json"
        cls.plan = json.loads(cls.plan_path.read_text())

    def test_all_retained_experiments_are_repeated_for_seeds_two_and_three(self):
        self.assertEqual(self.plan["total_seeds"], [1, 2, 3])
        self.assertEqual(self.plan["training_seeds"], [2, 3])
        self.assertEqual(self.plan["allowed_gpu_indices"], [2])
        paths = [p for p in Path(self.plan["run_list"]).read_text().splitlines()
                 if p and not p.startswith("#")]
        self.assertEqual(len(paths), 22)
        self.assertEqual(set(paths), set(self.plan["resolved_configs"]))
        counts = {2: 0, 3: 0}
        names = set()
        for path in paths:
            current = TrainConfig.from_dict(load_yaml_with_extends(path)[0]).to_dict()
            historical = TrainConfig.from_dict(self.plan["resolved_configs"][path]).to_dict()
            self.assertEqual(current, historical)
            counts[current["pytorch_random_seed"]] += 1
            self.assertEqual(current["pytorch_random_seed"], current["dataloader_seed"])
            self.assertEqual((current["depth_anything_encoder"], current["height"], current["width"]),
                             ("vitb", 182, 630))
            self.assertEqual(current["data_percent"], 100.)
            self.assertTrue(current["g2s"])
            self.assertFalse(current["no_lora"])
            self.assertEqual(current["lora_encoder_targets"], ["mlp"])
            self.assertIsNone(current["load_weights_folder"])
            self.assertNotIn(current["model_name"], names)
            names.add(current["model_name"])
        self.assertEqual(counts, {2: 11, 3: 11})

    def test_wrappers_preserve_each_seed_one_recipe(self):
        for experiment in self.plan["experiments"]:
            original = TrainConfig.from_dict(load_yaml_with_extends(experiment["source_config"])[0]).to_dict()
            for seed in self.plan["training_seeds"]:
                snapshot = next(c for c in self.plan["resolved_configs"].values()
                                if c["model_name"] == experiment["id"] + f"_seed{seed}")
                current = TrainConfig.from_dict(snapshot).to_dict()
                differences = {k for k in original if original[k] != current[k]}
                self.assertEqual(differences,
                                 {"model_name", "log_dir", "pytorch_random_seed", "dataloader_seed"})
                self.assertEqual(current["num_epochs"], experiment["epochs"])

    def test_boundary_evaluator_uses_matched_pairs(self):
        for pair in self.plan["boundary_pairs"]:
            configs = pair_configurations(ROOT, "lowres", pair["with_head_config"],
                                          pair["without_head_config"])
            self.assertTrue(configs["with_head"].use_cls_scale_shift)
            self.assertFalse(configs["without_head"].use_cls_scale_shift)
            self.assertEqual(configs["with_head"].pytorch_random_seed,
                             configs["without_head"].pytorch_random_seed)

    def test_boundary_evaluator_rejects_cross_seed_pairing(self):
        first, second = self.plan["boundary_pairs"]
        with self.assertRaisesRegex(ValueError, "configurations differ"):
            pair_configurations(ROOT, "lowres", first["with_head_config"],
                                second["without_head_config"])

    def test_boundary_evaluator_requires_both_custom_configs(self):
        with self.assertRaisesRegex(ValueError, "Supply both"):
            pair_configurations(ROOT, "lowres", self.plan["boundary_pairs"][0]["with_head_config"])

    def test_queue_accepts_the_explicitly_authorized_gpu_two(self):
        result = subprocess.run(["bash", "ablation.sh", "--gpu", "2", "--suite",
                                 str(self.plan_path), "--list"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.splitlines()), 22)

    def test_queue_rejects_other_gpus_for_this_suite(self):
        for gpu in (0, 1):
            result = subprocess.run(["bash", "ablation.sh", "--gpu", str(gpu), "--suite",
                                     str(self.plan_path), "--list"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not allowed by this suite", result.stderr)


if __name__ == "__main__":
    unittest.main()
