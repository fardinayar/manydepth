"""GPS formulation and weighting checks against known numeric/reference cases."""

import math
import unittest

import torch

from manydepth.layers import gps_scale_loss, gps_scale_loss_weight
from manydepth.config import TrainConfig, load_yaml_with_extends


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

    def test_unfiltered_unclipped_log_includes_near_stationary_pairs(self):
        p = torch.ones((1, 2), dtype=torch.float64, requires_grad=True)
        gps = torch.tensor([[0., .01]], dtype=torch.float64)
        loss, _, valid = gps_scale_loss(p, gps, filter_low_motion=False, log_residual_clip=None)
        expected = .5*(math.log(1e5)**2+math.log(100)**2)
        self.assertAlmostEqual(float(loss.detach()), expected, places=10)
        self.assertEqual(float(valid), 1.)
        gradient = torch.autograd.grad(loss, p)[0]
        torch.testing.assert_close(gradient, torch.tensor([[math.log(1e5), math.log(100)]], dtype=torch.float64))
        filtered, _, valid = gps_scale_loss(p, gps, filter_low_motion=True, log_residual_clip=None)
        self.assertEqual(float(filtered.detach()), 0.)
        self.assertEqual(float(valid), 0.)

    def test_clipping_caps_large_log_errors_without_dropping_pairs(self):
        p = torch.tensor([[math.exp(6), math.exp(2)]], dtype=torch.float64, requires_grad=True)
        gps = torch.ones_like(p)
        raw, _, raw_valid = gps_scale_loss(p, gps, log_residual_clip=None)
        clipped, _, clipped_valid = gps_scale_loss(p, gps, log_residual_clip=5.)
        self.assertAlmostEqual(float(raw.detach()), 20.)
        self.assertAlmostEqual(float(clipped.detach()), 14.5)
        self.assertEqual(float(raw_valid), float(clipped_valid))
        raw_gradient = torch.autograd.grad(raw, p, retain_graph=True)[0]
        clipped_gradient = torch.autograd.grad(clipped, p)[0]
        self.assertGreater(float(raw_gradient[0, 0]), 0.)
        self.assertEqual(float(clipped_gradient[0, 0]), 0.)
        self.assertAlmostEqual(float(raw_gradient[0, 1]), float(clipped_gradient[0, 1]))

    def test_motion_threshold_is_the_same_five_centimeters(self):
        p = torch.ones((1, 2), dtype=torch.float64, requires_grad=True)
        loss, _, valid = gps_scale_loss(p, torch.tensor([[.05, .1]], dtype=torch.float64), log_residual_clip=None)
        self.assertEqual(float(valid), .5)
        self.assertAlmostEqual(float(loss.detach()), math.log(10)**2)

    def test_selected_recipe_matches_completed_unclipped_model(self):
        selected = TrainConfig.from_dict(load_yaml_with_extends(
            'configs/vitb_log_low_motion.yaml')[0]).to_dict()
        completed = TrainConfig.from_dict(load_yaml_with_extends(
            'configs/ablations/vitb_gps_incremental/log_low_motion_seed_1.yaml')[0]).to_dict()
        different = {k for k in selected if selected[k] != completed[k]}
        self.assertEqual(different, {'model_name', 'log_dir'})
        self.assertEqual(selected['gps_loss_variant'], 'robust_log')
        self.assertTrue(selected['gps_filter_low_motion'])
        self.assertIsNone(selected['gps_log_residual_clip'])

    def test_selected_recipe_keeps_gradients_for_large_log_residuals(self):
        opt = TrainConfig.from_dict(load_yaml_with_extends('configs/vitb_log_low_motion.yaml')[0])
        p = torch.tensor([[math.exp(6), 1.]], dtype=torch.float64, requires_grad=True)
        loss, _, _ = gps_scale_loss(p, torch.ones_like(p), variant=opt.gps_loss_variant,
                                    filter_low_motion=opt.gps_filter_low_motion,
                                    log_residual_clip=opt.gps_log_residual_clip)
        self.assertAlmostEqual(float(loss.detach()), 18.)
        gradient = torch.autograd.grad(loss, p)[0]
        self.assertAlmostEqual(float(gradient[0, 0]), 6/math.exp(6))

    def test_selected_gps_overlay_preserves_other_training_settings(self):
        overlay = load_yaml_with_extends('configs/gps_log_low_motion.yaml')[0]
        self.assertEqual(set(overlay), {'gps_loss_variant', 'gps_filter_low_motion', 'gps_log_residual_clip'})
        for path in ('configs/base_vitb.yaml', 'configs/ablations/vitb_table2/vitb_highres.yaml',
                     'configs_514/vitl.yaml'):
            raw = load_yaml_with_extends(path)[0]
            before = TrainConfig.from_dict(raw).to_dict()
            after = TrainConfig.from_dict({**raw, **overlay}).to_dict()
            self.assertEqual({k for k in after if after[k] != before[k]}, {'gps_log_residual_clip'})
            self.assertTrue(after['gps_filter_low_motion'])
            self.assertIsNone(after['gps_log_residual_clip'])

    def test_clipping_only_still_supervises_small_non_extreme_displacements(self):
        p = torch.tensor([[.02, 1.]], dtype=torch.float64, requires_grad=True)
        gps = torch.tensor([[.01, 0.]], dtype=torch.float64)
        loss, _, valid = gps_scale_loss(p, gps, filter_low_motion=False, log_residual_clip=5.)
        self.assertEqual(float(valid), 1.)
        self.assertAlmostEqual(float(loss.detach()), (math.log(2)**2+25)/2)
        gradient = torch.autograd.grad(loss, p)[0]
        self.assertAlmostEqual(float(gradient[0, 0]), math.log(2)/.02)
        self.assertEqual(float(gradient[0, 1]), 0.)
        gated, _, selected = gps_scale_loss(p, gps, filter_low_motion=True, log_residual_clip=5.)
        self.assertEqual(float(gated.detach()), 0.)
        self.assertEqual(float(selected), 0.)

    def test_legacy_gps_config_defaults_match_each_original_formulation(self):
        base = load_yaml_with_extends('configs/base_vitb.yaml')[0]
        for variant, filtered, clip in [('robust_log', True, 5.), ('g2s_ratio_matched', True, None),
                                        ('g2s_original', False, None)]:
            c = TrainConfig.from_dict({**base, 'gps_loss_variant': variant})
            self.assertEqual(c.gps_filter_low_motion, filtered)
            self.assertEqual(c.gps_log_residual_clip, clip)
        for invalid in (0, -1, True, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                TrainConfig.from_dict({**base, 'gps_log_residual_clip': invalid})


if __name__ == "__main__":
    unittest.main()
