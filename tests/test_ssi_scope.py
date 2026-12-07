"""Numerical controls for changing only the SSI normalization window."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"manydepth"))
from trainer_mda import Trainer
from manydepth.config import TrainConfig, load_yaml_with_extends


class SSIScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_square_loss_and_full_gradient_match_pre_change_fixture_exactly(self):
        with np.load(Path(__file__).parent/"fixtures/patch_ssi_legacy32.npz") as data:
            for window in (32, (32, 32)):
                p = torch.from_numpy(data['prediction'].copy()).requires_grad_(True)
                target = torch.from_numpy(data['target'].copy())
                loss, patches = Trainer.patch_ssi_loss(p, target, .05, patch_size=window)
                loss.backward()
                torch.testing.assert_close(loss, torch.from_numpy(data['loss']), rtol=0, atol=0)
                torch.testing.assert_close(patches, torch.from_numpy(data['patch_loss']), rtol=0, atol=0)
                torch.testing.assert_close(p.grad, torch.from_numpy(data['gradient']), rtol=0, atol=0)

    def test_one_rectangular_window_matches_direct_image_formula_and_gradient(self):
        generator = torch.Generator().manual_seed(7)
        original = torch.randn((2, 1, 7, 11), dtype=torch.float64, generator=generator)
        target = torch.randn(original.shape, dtype=torch.float64, generator=generator)
        p = original.clone().requires_grad_(True)
        q = original.clone().requires_grad_(True)
        loss, patches = Trainer.patch_ssi_loss(p, target, .05, patch_size=(7, 11))

        def normalize(x):
            centered = x-x.mean(dim=(-2, -1), keepdim=True)
            variance = centered.square().mean(dim=(-2, -1), keepdim=True)
            return centered/torch.sqrt(variance+1e-5), variance

        pred, pred_var = normalize(q)
        ref, target_var = normalize(target)
        residual = torch.clamp((pred-ref).abs().mean(dim=(1, 2, 3))-.05, min=0)
        gx = ((pred[:, :, :, 1:]-pred[:, :, :, :-1])-
              (ref[:, :, :, 1:]-ref[:, :, :, :-1])).abs().mean(dim=(1, 2, 3))
        gy = ((pred[:, :, 1:, :]-pred[:, :, :-1, :])-
              (ref[:, :, 1:, :]-ref[:, :, :-1, :])).abs().mean(dim=(1, 2, 3))
        valid = torch.minimum(pred_var, target_var).flatten() > 1e-5
        # Preserve the original integer-count + epsilon reduction, including
        # its float32 denominator even for float64 prediction tensors.
        denominator = valid.long()+1e-7
        expected = ((residual+.5*(gx+gy))*valid/denominator).mean()
        self.assertEqual(tuple(patches.shape), (2, 1))
        torch.testing.assert_close(loss, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(loss, p)[0],
                                   torch.autograd.grad(expected, q)[0], rtol=1e-12, atol=1e-12)

    def test_full_image_includes_the_rightmost_column(self):
        p = torch.linspace(0, 1, 66, dtype=torch.float64).reshape(1, 1, 6, 11).requires_grad_(True)
        target = p.detach().clone()
        target[:, :, :, -1] += 2
        loss, _ = Trainer.patch_ssi_loss(p, target, 0, patch_size=(6, 11))
        loss.backward()
        self.assertGreater(float(loss.detach()), 0)
        self.assertGreater(float(p.grad[:, :, :, -1].abs().sum()), 0)

    def test_constant_images_have_zero_loss_and_finite_zero_gradient(self):
        p = torch.full((2, 1, 7, 11), 3., requires_grad=True)
        loss, _ = Trainer.patch_ssi_loss(p, torch.full_like(p, 7), .05, patch_size=(7, 11))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0)
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertEqual(float(p.grad.abs().sum()), 0)

    def test_matching_geometry_with_a_constant_shift_has_zero_loss(self):
        p = torch.linspace(0, 1, 77, dtype=torch.float64).reshape(1, 1, 7, 11)
        loss, _ = Trainer.patch_ssi_loss(p, p+5, .05, patch_size=(7, 11))
        self.assertLess(float(loss), 1e-12)

    def test_old_configs_default_to_square_32(self):
        raw = load_yaml_with_extends('configs/base_vitb.yaml')[0]
        self.assertEqual(TrainConfig.from_dict(raw).consistency_patch_size, [32, 32])
        self.assertEqual(TrainConfig.from_dict({**raw, 'consistency_patch_size': 32}).consistency_patch_size, [32, 32])
        for invalid in ([1, 32], [182, 631], [32], [32., 32], [True, 32]):
            with self.assertRaises(ValueError):
                TrainConfig.from_dict({**raw, 'consistency_patch_size': invalid})


if __name__ == '__main__':
    unittest.main()
