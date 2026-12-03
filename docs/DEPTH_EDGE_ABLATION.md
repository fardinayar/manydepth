The scale–shift head needs a boundary-specific ablation before attributing sharper
edges to it. The current draft's KITTI ablation reports AbsRel 0.096 with the head
and 0.097 without it, while SqRel favors removing it (0.671 versus 0.679).
These global averages do not establish an edge benefit.

For a fixed decoder disparity field `d`, the head computes `s*d+b`, with `s>0`.
Before positivity clipping, `gradient(s*d+b) = s*gradient(d)`. It cannot introduce
spatial detail or change normalized disparity edges. The testable hypothesis is
that **training with an explicit affine head preserves better relative geometry**
than training without it. Comparing the two separately trained checkpoints tests
that hypothesis; bypassing the head on one checkpoint only tests calibration.

Run the diagnostic from the repository root:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python \
  manydepth/evaluate_depth_edges.py --output figures/edge_ablation
```

The default comparison uses `released/mdp/weights_4` and
`released/mdp_no_cls_scale_shift/weights_4`. Other checkpoints can be supplied
with repeated `--model NAME=directory` arguments. `--max-samples 32` runs an
evenly spaced smoke comparison. The defaults use all 652 Eigen benchmark images,
ImageNet normalization, saved input resolution, and the existing model loader,
including restoration of the pretrained decoder before loading LoRA adapters.
On CPU, the evaluator selects DINO's native attention fallback.
For the frozen foundation model at the same input size, use
`--model raw_da=pretrained:vits:182x630` with a separate output directory. Its
direct metric-depth scores are omitted because its output has arbitrary affine
calibration; compare its affine-aligned scores with the adapted models.
Measurements are saved after every 50 frames and each complete model pass. To
continue an interrupted run, repeat the same command with `--resume`; scoring
settings must match `settings.json`. The four figure samples are re-inferred so
the comparison figures can be reconstructed. `reload_and_affine_checks_frames`
records how many frames were freshly checked in that invocation.

The diagnostic uses the stored sparse ground truth conservatively:

- Only finite measurements between 0.001 and 80 m are scored. For the raw Eigen
  split, the usual evaluation crop also applies. The benchmark split is uncropped.
- A reference boundary is a horizontal or vertical pair of adjacent valid
  measurements with a depth ratio of at least 1.25 and a jump of at least 0.5 m.
  Both measured endpoints are marked. Ground-truth holes are never filled, and
  transitions between a measurement and a hole never become boundary labels.
- Boundary AbsRel uses valid measurements within 3 native-resolution pixels of
  those endpoints. Interior AbsRel uses the remaining valid measurements.
- AbsRel is reported for direct metric predictions, median-scaled predictions,
  and predictions with an oracle positive scale–shift fit in inverse depth.
  The fit uses raw network disparity before clipping; this last comparison removes
  affine calibration as a confounder when testing relative geometry.
- Boundary gradient error is the sum of absolute inverse-depth gradient residuals
  divided by the sum of absolute reference gradients on the boundary pairs.
  It is computed after affine alignment, without clipping the gradients.
- Precision, recall, and F1 use the same jump rule on affine-aligned predicted
  depths, restricted to observed neighboring pairs. Matching allows 0, 1, 2, or 3
  native-resolution pixels. This many-to-one matching is a sparse boundary proxy.
  A fixed 25% adjacent-pixel jump can yield very low recall when a low-resolution
  prediction spreads a discontinuity across several pixels, so continuous
  boundary error and gradient error should also be considered.
- Per-frame metrics are averaged with equal weight. Paired confidence intervals
  resample complete driving sequences, retaining correlations between frames.
  The default uses 2,000 replicates and bootstrap seed 0. These intervals measure
  test-set uncertainty for the available checkpoints, not training-seed variance.
  Frames without observed reference jumps are omitted from boundary metrics;
  their all-pixel errors still contribute to the global averages.

Outputs are `per_sample.csv`, `summary.csv`, `report.json`, `comparison.png`, and
`boundary_crops.png`.
The figure shows four evenly spaced samples selected independently of results;
it uses shared disparity colors across models and shared boundary-error colors.
The close-ups select the region with the most observed ground-truth boundary
endpoints in each of those frames, independently of either model's predictions.
`report.json` records settings, checkpoints, paired differences (first model minus
each other model), the largest normalized raw-versus-corrected output difference,
and discrepancies from the saved per-frame global AbsRel arrays. The last check
uses the original evaluator's ground-truth mask and predicted-depth clipping;
the main edge diagnostic uses the bounded mask described above.

Limitations for a paper claim:

- These sparse LiDAR labels omit many true object boundaries. This diagnostic
  cannot replace a dense, annotated boundary benchmark or establish correctness
  of unobserved thin structures. The depth-boundary accuracy and completeness
  metrics of [Koch et al., ECCV 2018](https://arxiv.org/abs/1805.01328) provide a
  useful independent benchmark on iBims-1.
- The released configs record a null training seed; the training entry point
  falls back to seed 1. Those runs lack the explicit initialization and
  data-loader matching audits used in the controlled ViT-B follow-up. A causal
  component claim needs matched training settings, preferably several paired
  seeds, and ideally a global learned scale–shift baseline to test whether CLS
  conditioning matters.
- Saved global error arrays do not exactly reproduce under the present loader.
  Treat new results as exploratory until checkpoint and evaluation provenance
  explains this discrepancy.
- `paper_extracted/proposed.tex` describes detached normalization and an affine
  applied in standardized coordinates. The present `manydepth/networks/da.py`
  computes `dn` but does not use it, does not detach the statistics, and applies
  `depth * scale + shift`. Even a detached normalization would not, by itself,
  prevent metric loss gradients from changing trainable dense-model adapters.
  The implementation and the claimed gradient mechanism need to be reconciled.

Sanity checks:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python \
  -m unittest discover -s tests -p 'test_depth_edges.py' -v
```

The tests check perfect, blurred, and displaced boundaries; invalid-data holes;
affine invariance; empty edge sets; reversed ordering; and paired sequence
resampling.

For an independent visual inspection of frozen DA, full adaptation, and no-head
adaptation, run `manydepth/compare_depth_boundaries.py`. This caches predictions
for eight RGB-selected frames and renders ten object crops plus gradient maps.
The [visual review](../figures/edge_ablation/raw_da_review/VISUAL_REVIEW.md)
records the actual observations, normalization, regions, and limitations.
