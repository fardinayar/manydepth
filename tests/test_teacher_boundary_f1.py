"""Synthetic checks for dense Large-reference boundary evaluation."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from manydepth.evaluate_teacher_boundary_f1 import normalized_edges, score_frame


class TeacherBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((40, 80), 10., np.float32)
        self.depth[:, 40:] = 20.
        self.large = 100/self.depth + 2
        self.predictions = {"large_raw": self.large,
                            "with_head": 1/self.depth,
                            "without_head": 1/self.depth}

    def test_identical_geometry_is_perfect_for_both_models(self):
        scores, _ = score_frame(self.predictions, self.depth)
        for name in ["with_head", "without_head"]:
            for protocol in ["jump", "canny"]:
                self.assertAlmostEqual(scores[name][f"{protocol}_f1_3px"], 1.)
            self.assertGreater(scores[name]["reference_jump_edges"], 0)

    def test_student_affine_calibration_does_not_change_geometry_score(self):
        self.predictions["with_head"] = self.predictions["with_head"]*3+7
        scores, _ = score_frame(self.predictions, self.depth)
        for protocol in ["jump", "canny"]:
            self.assertAlmostEqual(scores["with_head"][f"{protocol}_f1_3px"], 1.)

    def test_sparse_lidar_only_calibrates_reference(self):
        sparse = self.depth.copy()
        sparse[::2] = 0
        sparse[:, ::2] = 0
        scores, _ = score_frame(self.predictions, sparse)
        self.assertEqual(scores["with_head"]["reference_valid_pixels"], self.depth.size)
        self.assertEqual(scores["with_head"]["reference_jump_edges"], 80)
        self.assertEqual(scores["with_head"]["jump_f1_1px"], 1.)

    def test_blur_affects_only_the_changed_model(self):
        self.predictions["with_head"] = gaussian_filter(1/self.depth, sigma=3)
        scores, _ = score_frame(self.predictions, self.depth)
        self.assertLess(scores["with_head"]["jump_f1_1px"], scores["without_head"]["jump_f1_1px"])
        self.assertEqual(scores["without_head"]["jump_f1_1px"], 1.)

    def test_boundary_displacement_and_tolerance(self):
        self.predictions["with_head"] = np.pad((1/self.depth)[:, :-3], ((0, 0), (3, 0)), mode="edge")
        scores, _ = score_frame(self.predictions, self.depth)
        self.assertEqual(scores["with_head"]["jump_f1_1px"], 0.)
        self.assertEqual(scores["with_head"]["jump_f1_3px"], 1.)

    def test_normalized_canny_is_affine_invariant(self):
        np.testing.assert_array_equal(normalized_edges(self.large), normalized_edges(self.large*4+3))


if __name__ == "__main__":
    unittest.main()
