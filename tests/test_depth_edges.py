"""Sanity checks for boundary diagnostics on controlled synthetic geometry."""

import unittest
from types import SimpleNamespace

import numpy as np

from manydepth.evaluate_depth_edges import (
    affine_align, boundary_pairs, boundary_scores, cluster_interval,
    edge_pixels, frame_metrics,
)


class DepthEdgeTests(unittest.TestCase):
    def setUp(self):
        self.gt = np.full((40, 80), 10., np.float32)
        self.gt[:, 40:] = 20.
        self.valid = np.ones(self.gt.shape, bool)
        self.args = SimpleNamespace(split="eigen_benchmark", max_depth=300.,
                                    ratio=1.25, min_jump=.5, band=3,
                                    tolerances=[0, 1, 2, 3])

    def test_perfect_prediction(self):
        metrics, _ = frame_metrics(1/self.gt, 1/self.gt, self.gt, self.args)
        self.assertAlmostEqual(metrics["f1_0px"], 1.)
        self.assertAlmostEqual(metrics["affine_boundary_absrel"], 0., places=6)
        self.assertAlmostEqual(metrics["affine_boundary_gradient_rel"], 0., places=6)

    def test_affine_change_cannot_improve_shape_scores(self):
        raw = 1/self.gt
        base, _ = frame_metrics(raw, raw, self.gt, self.args)
        changed, _ = frame_metrics(raw*3+2, raw*3+2, self.gt, self.args)
        for key in ["affine_boundary_absrel", "affine_boundary_gradient_rel", "f1_0px"]:
            self.assertAlmostEqual(base[key], changed[key], places=5)
        self.assertGreater(changed["metric_boundary_absrel"], base["metric_boundary_absrel"])

    def test_shifted_boundary_and_tolerance(self):
        _, edges = boundary_pairs(self.gt, self.valid)
        reference = edge_pixels(edges, self.gt.shape)
        predicted = np.roll(reference, 3, axis=1)
        scores = boundary_scores(predicted, reference, [0, 3])
        self.assertEqual(scores["f1_0px"], 0.)
        self.assertEqual(scores["f1_3px"], 1.)

    def test_holes_never_create_edges(self):
        depth = np.full(self.gt.shape, 10., np.float32)
        depth[:, 30:50] = 0
        _, edges = boundary_pairs(depth, depth > 0)
        self.assertFalse(edge_pixels(edges, depth.shape).any())

    def test_blurred_boundary_has_worse_shape(self):
        from scipy.ndimage import gaussian_filter
        raw = 1/self.gt
        blurred = gaussian_filter(raw, sigma=3)
        perfect, _ = frame_metrics(raw, raw, self.gt, self.args)
        result, _ = frame_metrics(blurred, blurred, self.gt, self.args)
        self.assertGreater(result["affine_boundary_absrel"], perfect["affine_boundary_absrel"])
        self.assertGreater(result["affine_boundary_gradient_rel"], perfect["affine_boundary_gradient_rel"])
        self.assertLess(result["f1_1px"], perfect["f1_1px"])

    def test_empty_prediction_and_reference(self):
        empty = np.zeros_like(self.valid)
        self.assertEqual(boundary_scores(empty, self.valid, [1])["f1_1px"], 0.)
        self.assertTrue(np.isnan(boundary_scores(empty, empty, [1])["f1_1px"]))

    def test_reversed_prediction_rejected(self):
        with self.assertRaises(ValueError):
            affine_align(-1/self.gt, self.gt, self.valid)

    def test_paired_sequence_bootstrap(self):
        result = cluster_interval([.1]*5, ["a", "a", "b", "b", "c"])
        self.assertAlmostEqual(result["mean"], .1)
        np.testing.assert_allclose(result["ci95"], [.1, .1])
        self.assertEqual(result["sequences"], 3)


if __name__ == "__main__":
    unittest.main()
