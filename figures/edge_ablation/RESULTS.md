The available checkpoints show small average boundary gains from training with the head, but no convincing improvement under this diagnostic: every paired sequence-bootstrap 95% interval includes zero. This does not establish equivalence or rule out a benefit with other training seeds.

Evaluated all 652 Eigen benchmark test images. Of these, 617 contain observed depth-jump pairs and contribute to boundary metrics. The 28 driving sequences are the bootstrap resampling units (2,000 replicates, seed 0). Both saved configurations are identical except for model_name and use_cls_scale_shift; their training seeds were not fixed.

| Metric | Full | Without head | Full minus without head, 95% CI |
|---|---:|---:|---:|
| Direct metric boundary AbsRel ↓ | 0.193723 | 0.195151 | -0.001429 [-0.003878, +0.000709] |
| Median-scaled boundary AbsRel ↓ | 0.191492 | 0.192575 | -0.001083 [-0.003464, +0.001005] |
| Affine-aligned boundary AbsRel ↓ | 0.198112 | 0.199751 | -0.001639 [-0.004049, +0.000595] |
| Affine-aligned boundary gradient error ↓ | 0.942018 | 0.943354 | -0.001336 [-0.003827, +0.000859] |
| Boundary F1 at 3 px ↑ | 0.026965 | 0.026141 | +0.000824 [-0.001363, +0.003023] |

Affine-aligned boundary AbsRel improves by approximately 0.82% relative; the gradient error improves by approximately 0.14% relative. These are small changes, and the uncertainty intervals do not support a clear benefit.

For a fixed decoder map, the head applies a positive global affine to disparity. The normalized pre-clipping map changes by at most 4.77e-7 in the four full-model frames checked after resuming. A direct increase in normalized disparity detail cannot come from this transformation; any preservation of detail must arise during training.

Treat these measurements as exploratory:

- The sparse ground truth supplies about 21 jump pairs per image on average. Only 116,313 of 46,207,103 valid measurement locations fall within the evaluated boundary bands (0.25%). Unobserved object contours and thin structures are not evaluated.
- The existing saved per-frame global depth errors do not exactly reproduce with the current model-loading and preprocessing code. The maximum observed AbsRel discrepancy is 0.00790 over four rechecked full-model frames and 0.03917 over all 652 no-head frames. The cause remains unresolved.
- Intervals describe test-set variation for these two checkpoints. Several matched training seeds are needed to establish a component effect.
- The draft describes detached standardization, while the present decoder computes an unused normalized map and directly applies depth * scale + shift. Reconcile this implementation discrepancy before claiming that the head shields shape from metric gradients.

The next stronger experiment is a matched-seed comparison of the full model, no-head model, and a learned image-independent scale–shift baseline, measured against dense boundary annotations. Include the frozen foundation model to assess how much boundary quality each adapted model retains.

See [the protocol](../../docs/DEPTH_EDGE_ABLATION.md), [machine-readable paired results](report.json), [per-frame measurements](per_sample.csv), [overview](comparison.png), and [boundary close-ups](boundary_crops.png). The evaluator passed eight synthetic correctness tests and an integration check confirming resume preserves unique measurements.
