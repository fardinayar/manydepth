This evaluation measures boundary agreement of the separately trained with-head
and without-head checkpoints with a frozen Depth Anything V2-Large reference.
Large supplies pseudo-ground-truth geometry. The scores quantify agreement with
that model and do not establish correctness against independent dense depth.

Run from the repository root with the existing manydepth environment:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python \
  manydepth/evaluate_teacher_boundary_f1.py --limit 100
```

Repeat the command to continue processing the next images. Omitting `--limit`
processes all remaining images in one invocation. Completed measurements and
per-image network predictions are cached; settings must match to resume. A short
smoke run can use `--max-samples 4 --output /tmp/large_f1_smoke`.

The default evaluates all 652 stored Eigen benchmark test images. The reference
is `checkpoints/depth_anything_v2_vitl.pth`. The students are
`released/mdp/weights_4` and `released/mdp_no_cls_scale_shift/weights_4`. All three
receive identical 182 × 630 RGB inputs, resized with PIL LANCZOS and normalized
with ImageNet statistics. This is a comparison at the students' input resolution,
not Large's usual higher-resolution inference setting. Inference uses native
DINO attention on CPU with 16 PyTorch threads. No model weights are trained.

Primary score: same depth-jump boundary rule as the earlier KITTI diagnostic.

1. Apply ReLU to Large's native output, as in canonical DA inference, then
   bilinearly resize disparity to the original RGB/ground-truth image dimensions.
2. Raw Large has arbitrary inverse-depth scale and shift. Fit a single positive
   scale and additive shift to sparse KITTI inverse depth, using finite samples
   between 0.001 and 80 m. KITTI fixes only this global affine; no KITTI boundary
   labels or hole filling supply the reference geometry.
3. Reference validity is dense wherever the calibrated Large prediction gives a
   finite positive depth between 0.001 and 80 m. Sky and other predictions
   outside this range are excluded. Both adjacent pixels must be valid.
4. Mark a boundary when a horizontal or vertical adjacent pair has a depth ratio
   of at least 1.25 and an absolute difference of at least 0.5 m. Both endpoints
   are marked, exactly as in the earlier diagnostic.
5. Fit each student's pre-positivity, corrected inverse-depth output to the dense
   reference with a positive affine. This removes global calibration differences
   when comparing relative geometry. Convert to depth, capping it at 80 m, and
   apply the identical jump definition and identical reference validity mask.
6. Compute tolerant boundary precision and recall with Euclidean distance
   transforms and native-image tolerances of 1, 2, and 3 pixels. F1 is the harmonic
   mean of those precision and recall values. Matching is many-to-one, as in the
   earlier evaluator. Scores are computed per image and then averaged.

Secondary score: normalized-disparity Canny F1.

- Use the unclipped decoder fields of Large and the corrected unclipped fields
  of each student, resized identically to the original image dimensions.
- Normalize each image separately with its 2nd and 98th disparity percentiles,
  clipping the normalized result to [0, 1]. This removes positive affine scale
  and shift without using KITTI or assuming metric units.
- Extract edges using `skimage.feature.canny`, sigma 1 native pixel, low threshold
  0.1 and high threshold 0.2. Score with the same tolerant precision/recall/F1.
- This is a separate boundary definition, reported as a sensitivity check. It
  must not be substituted for the primary result after inspecting which model
  wins. Neither score is directly interchangeable with the earlier sparse-LiDAR
  F1 because the reference geometry and available boundary support differ.

For each definition, frames without any reference edges are excluded from its
mean; empty student edge maps receive zero F1 when reference edges are present.
Counts of evaluated frames and reference/predicted edges are saved. Paired F1
differences resample complete driving sequences with 2,000 bootstrap replicates
and seed 0. These intervals represent test-set uncertainty for these checkpoints,
not variation over training seeds.

Outputs are stored under `figures/edge_ablation/large_reference_f1`: predictions,
settings, per-image CSV measurements, summary CSV, a JSON report with paired
intervals, and an image showing reference/model boundary overlays. The image uses
four evenly spaced frames; crop selection depends only on reference edge density.

The same model-loading code as the previous experiments is used. On an
independent check, the new student outputs agree with previously cached student
outputs within 1.5e-6 absolute error, allowing for different CPU thread counts.
The previously noted discrepancy with historical saved depth-error arrays remains
unresolved and is separate from this check.

Six synthetic tests cover perfect agreement, affine invariance, displacement
tolerance, blur sensitivity, shared reference geometry, and independence from
sparse calibration holes:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python \
  -m unittest discover -s tests -p 'test_teacher_boundary_f1.py' -v
```
