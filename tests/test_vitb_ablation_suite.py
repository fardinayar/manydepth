"""Verify the config-driven suite uses the completed ViT-B training recipe."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

from manydepth.config import TrainConfig, load_yaml_with_extends


class VitbSuiteTests(unittest.TestCase):
    def test_remaining_configs_are_low_resolution_vitb_with_one_seed(self):
        paths = [p for p in Path("configs/ablations/vitb/run_list.txt").read_text().splitlines()
                 if p and not p.startswith("#")]
        self.assertEqual(len(paths), 9)
        names = set()
        for path in paths:
            opt = TrainConfig.from_dict(load_yaml_with_extends(path)[0])
            self.assertEqual((opt.depth_anything_encoder, opt.height, opt.width), ("vitb", 182, 630))
            self.assertEqual((opt.pytorch_random_seed, opt.dataloader_seed), (1, 1))
            self.assertEqual(opt.batch_size*opt.gradient_accumulation_steps, 12)
            self.assertEqual(opt.num_epochs, 10 if opt.model_name == "vitb_pose_from_scratch_2x" else 5)
            self.assertTrue(opt.train_cls_token and opt.isolate_cls_head_rng)
            self.assertTrue(opt.g2s)
            self.assertFalse(opt.no_lora)
            self.assertEqual(opt.lora_encoder_targets, ["mlp"])
            self.assertNotIn(opt.model_name, names)
            names.add(opt.model_name)

    def test_longer_pose_run_changes_only_budget_and_output(self):
        original = TrainConfig.from_dict(load_yaml_with_extends(
            "configs/ablation_pose_from_scratch.yaml")[0]).to_dict()
        longer = TrainConfig.from_dict(load_yaml_with_extends(
            "configs/ablation_pose_from_scratch_2x.yaml")[0]).to_dict()
        different = {k for k in longer if longer[k] != original[k]}
        self.assertEqual(different, {"num_epochs", "save_frequency", "model_name"})
        self.assertEqual(longer["num_epochs"], 2 * original["num_epochs"])
        self.assertTrue(longer["pose_from_scratch"])
        self.assertIsNone(longer["load_weights_folder"])
        self.assertEqual(longer["save_frequency"], longer["num_epochs"])

    def test_rank8_changes_only_rank_alpha_and_output(self):
        baseline = TrainConfig.from_dict(load_yaml_with_extends("configs/base_vitb.yaml")[0]).to_dict()
        lowrank = TrainConfig.from_dict(load_yaml_with_extends("configs/ablation_lora_rank8.yaml")[0]).to_dict()
        different = {k for k in lowrank if lowrank[k] != baseline[k]}
        self.assertEqual(different, {"model_name", "lora_encoder_rank", "lora_encoder_alpha",
                                     "lora_decoder_rank", "lora_decoder_alpha"})
        self.assertEqual((lowrank["lora_encoder_rank"], lowrank["lora_encoder_alpha"],
                          lowrank["lora_decoder_rank"], lowrank["lora_decoder_alpha"]), (8, 8, 8, 8))

    def test_data_efficiency_configs_keep_existing_vits_backbone(self):
        for pct in (1, 5, 10, 20, 50):
            opt = TrainConfig.from_dict(load_yaml_with_extends(f"configs/data_percent/{pct}pct.yaml")[0])
            self.assertEqual(opt.depth_anything_encoder, "vits")
            self.assertEqual(opt.model_name, f"mdp_{pct}pct")

    def test_base_recipe_matches_completed_reference(self):
        current = TrainConfig.from_dict(load_yaml_with_extends("configs/base_vitb.yaml")[0]).to_dict()
        reference = TrainConfig.from_dict(load_yaml_with_extends(
            "configs/ablations/vitb_head/lowres_with_head.yaml")[0]).to_dict()
        different = {k for k in current if current[k] != reference[k]}
        self.assertEqual(different, {"model_name", "log_dir"})

    def test_existing_train_entry_point_resolves_gps_config(self):
        result = subprocess.run([sys.executable, "manydepth/train.py", "-c",
                                 "configs/ablation_gps_g2s_original.yaml", "--validate-config"],
                                check=True, capture_output=True, text=True)
        opt = json.loads(result.stdout)
        self.assertEqual(opt["gps_loss_variant"], "g2s_original")
        self.assertEqual(opt["depth_anything_encoder"], "vitb")

    def test_queue_rejects_gpu_two_before_driver_access(self):
        result = subprocess.run(["bash", "ablation.sh", "--gpu", "2", "--list"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU 2 is excluded", result.stderr)


if __name__ == "__main__":
    unittest.main()
