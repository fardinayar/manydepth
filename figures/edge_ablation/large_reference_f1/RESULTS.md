The trained with-head model has higher boundary F1 than the separately trained no-head model when frozen Depth Anything V2-Large supplies the dense reference geometry, using the previously defined depth-jump boundary metric. The additional normalized-disparity Canny check is essentially tied at three-pixel tolerance.

All 652 Eigen benchmark test images were processed. All three models receive the same 182 × 630 image with PIL LANCZOS resizing and ImageNet normalization. Boundary distances are measured at each image's original resolution. One image has no qualifying reference depth-jump edges; the primary means therefore use 651 paired images across 28 driving sequences. The Canny means use all 652.

| Boundary tolerance | With head: F1 | Without head: F1 | Difference, percentage points | Paired 95% CI, percentage points |
|---|---:|---:|---:|---:|
| 1 px | 36.9671% | 35.5231% | +1.4440 | [+1.1430, +1.7439] |
| 2 px | 45.6331% | 44.2255% | +1.4076 | [+1.0889, +1.7418] |
| 3 px | 49.5170% | 48.2937% | +1.2233 | [+0.9166, +1.5575] |

At 3 px, the gain is 1.2233 percentage points (about 2.53% relative). The head wins on 419 images, ties on 28, and loses on 204 of the 651 scored pairs. Confidence intervals resample whole driving sequences with 2,000 bootstrap replicates and seed 0. They quantify test-set uncertainty for the available checkpoints, not variation over training seeds.

| Secondary Canny boundary tolerance | With head: F1 | Without head: F1 | Difference, percentage points | Paired 95% CI, percentage points |
|---|---:|---:|---:|---:|
| 1 px | 15.4530% | 15.2186% | +0.2344 | [+0.0013, +0.4625] |
| 2 px | 24.0930% | 23.9240% | +0.1690 | [-0.1162, +0.4401] |
| 3 px | 27.6827% | 27.6780% | +0.0047 | [-0.3212, +0.2978] |

For the requested primary definition, a boundary is a valid neighboring depth pair with a ratio of at least 1.25 and a jump of at least 0.5 m. Large supplies all dense reference geometry. Because its disparity has arbitrary affine calibration, sparse KITTI measurements are used only to fit a single inverse-depth scale and shift per image. Neither KITTI hole boundaries nor KITTI depth discontinuities supply reference labels. Each student is also affine-aligned to the dense Large reference so the comparison assesses relative geometry.

The secondary Canny check uses no KITTI calibration: it extracts edges from the raw decoder fields after per-image 2nd–98th percentile normalization, using sigma 1, low threshold 0.1, and high threshold 0.2. Both protocols and all parameters were fixed before the complete dataset run. Both use the same tolerant many-to-one precision/recall/F1 matching and equal-weight per-image averaging.

Interpretation: these checkpoints show better agreement with Large on strong depth discontinuities when trained with the head. The general-edge Canny result at 3 px provides little separation between the models. Large is pseudo-ground truth, and the comparison is at matched low resolution; these results do not establish independent ground-truth accuracy or performance against a higher-resolution Large reference. They cannot be compared numerically with the earlier sparse-LiDAR F1 because the reference geometry and boundary support have changed.

The same existing student loader is used throughout. Independently checked outputs agree with the earlier cached student predictions within 1.5e-6 absolute error. The discrepancy with historical saved depth-error arrays remains unresolved. The two training runs did not use matched fixed seeds.

Validation: all 652 cached prediction triples are present, all 1,304 model/image measurements are unique, and both models cover exactly the same image indices. Eight existing boundary tests and six new pseudo-reference tests pass.

Artifacts: [complete metrics and paired intervals](report.json), [summary CSV](summary.csv), [per-image measurements](per_sample.csv), [reference/model boundary overlay](boundary_comparison.jpg), [exact settings](settings.json), and [full protocol](../../../docs/LARGE_REFERENCE_BOUNDARY_F1.md).

Reproduce or resume from the repository root:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python manydepth/evaluate_teacher_boundary_f1.py
```
