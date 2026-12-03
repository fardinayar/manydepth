"""Controls needed for the matched head/no-head training experiment."""

import contextlib
import io
import unittest

import torch

from manydepth.config import TrainConfig, load_yaml_with_extends
from manydepth.networks.da import ManyDepthAnythingDecoder, MODEL_CONFIGS
from manydepth.networks.replace_with_lora import replace_conv_with_loraconv
from manydepth.run_vitb_head_ablation import gpu_selection, validate_plan


class VitbAblationControlTests(unittest.TestCase):
    def test_single_seed_pairs_differ_only_in_head_and_name(self):
        paths, configs, pairs = validate_plan()
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual({c.pytorch_random_seed for c in configs}, {1})
        self.assertEqual({(c.height, c.width) for c in configs}, {(182, 630)})

    def test_legacy_configs_keep_legacy_policies(self):
        opt = TrainConfig.from_dict(load_yaml_with_extends("configs/base.yaml")[0])
        self.assertIsNone(opt.train_cls_token)
        self.assertIsNone(opt.dataloader_seed)
        self.assertFalse(opt.isolate_cls_head_rng)

    def test_gpu_two_is_rejected_before_any_driver_access(self):
        with self.assertRaisesRegex(ValueError, "GPU 2 is excluded"):
            gpu_selection(2)

    def test_head_does_not_change_shared_decoder_or_lora_initialization(self):
        torch.set_num_threads(2)
        cfg = MODEL_CONFIGS["vitb"]

        def build(head):
            torch.manual_seed(1)
            model = ManyDepthAnythingDecoder(
                in_channels=cfg["in_channels"], features=cfg["features"],
                out_channels=cfg["out_channels"], patch_h=13, patch_w=45,
                use_cls_scale_shift=head, isolate_cls_head_rng=True)
            with contextlib.redirect_stdout(io.StringIO()):
                replace_conv_with_loraconv(model, r=16, lora_alpha=16, lora_dropout=.1)
            state = {k: v.detach().clone() for k, v in model.state_dict().items()
                     if not k.startswith("cls_scale_shift.")}
            return state, torch.get_rng_state()

        head, head_rng = build(True)
        no_head, no_head_rng = build(False)
        self.assertEqual(head.keys(), no_head.keys())
        for key in head:
            self.assertTrue(torch.equal(head[key], no_head[key]), key)
        self.assertTrue(torch.equal(head_rng, no_head_rng))


if __name__ == "__main__":
    unittest.main()
