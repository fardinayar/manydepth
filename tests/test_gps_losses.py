"""GPS formulation and weighting checks against known numeric/reference cases."""

import math
import unittest

import torch

from manydepth.layers import gps_scale_loss, gps_scale_loss_weight


class GPSLossTests(unittest.TestCase):
    def setUp(self):
        self.predicted = torch.tensor([[2., 4.], [1., 2.]], requires_grad=True)
        self.gps = torch.tensor([[4., 2.], [0., .01]])

    def test_robust_log_preserves_existing_values_and_gradients(self):
        old_prediction = self.predicted.detach().clone().requires_grad_(True)
        moving = self.gps > .05
        old = (torch.log(old_prediction.clamp_min(1e-5))-
               torch.log(self.gps.clamp_min(1e-5))).clamp(-5, 5)[moving].square().mean()
        current, scale, valid = gps_scale_loss(self.predicted, self.gps)
        torch.testing.assert_close(current, old, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(current, self.predicted)[0],
                                   torch.autograd.grad(old, old_prediction)[0], rtol=0, atol=0)
        self.assertAlmostEqual(float(scale), 1.25)
        self.assertAlmostEqual(float(valid), .5)

    def test_original_g2s_direction_sum_and_stationary_pairs(self):
        loss, scale, _ = gps_scale_loss(self.predicted, self.gps, "g2s_original")
        self.assertAlmostEqual(float(loss.detach()), 1.6200125, places=6)
        self.assertAlmostEqual(float(scale), .62625, places=6)

    def test_matched_ratio_uses_same_mask_and_average_as_ours(self):
        loss, scale, valid = gps_scale_loss(self.predicted, self.gps, "g2s_ratio_matched")
        self.assertAlmostEqual(float(loss.detach()), .625)
        self.assertAlmostEqual(float(scale), 1.25)
        self.assertAlmostEqual(float(valid), .5)

    def test_upstream_epoch_schedule_is_not_multiplied_by_our_curriculum(self):
        self.assertAlmostEqual(gps_scale_loss_weight("g2s_original", 0, 5, .8), math.exp(-4))
        self.assertEqual(gps_scale_loss_weight("g2s_original", 4, 5, .8), 1.)
        self.assertEqual(gps_scale_loss_weight("robust_log", 0, 5, .8), .4)
        self.assertEqual(gps_scale_loss_weight("g2s_ratio_matched", 0, 5, .8), .4)
        self.assertEqual(gps_scale_loss_weight("robust_log", 0, 5, .8, fixed=True), 1.)

    def test_no_moving_pairs_produces_zero_robust_gradient(self):
        loss, scale, _ = gps_scale_loss(self.predicted, torch.zeros_like(self.gps))
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(float(scale), 0.)
        self.assertTrue(torch.equal(self.predicted.grad, torch.zeros_like(self.predicted)))

    def test_zero_prediction_is_finite_for_original_baseline(self):
        predicted = torch.zeros((2, 2), requires_grad=True)
        loss, _, _ = gps_scale_loss(predicted, torch.ones((2, 2)), "g2s_original")
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_invalid_formulation_rejected(self):
        with self.assertRaises(ValueError):
            gps_scale_loss(self.predicted, self.gps, "unknown")


if __name__ == "__main__":
    unittest.main()
