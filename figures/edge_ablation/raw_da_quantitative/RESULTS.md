The frozen Depth Anything V2 baseline was evaluated on the same 652 Eigen benchmark images as the full and no-head adaptations, using ViT-S, identical 182 × 630 inputs, and the same PIL LANCZOS/ImageNet preprocessing. The model remains frozen; no ground-truth depth was used for training. Oracle inverse-depth affine fitting is used only to compare relative shape during evaluation.

Boundary metrics have ground-truth support on 617 frames across 28 driving sequences. All use the same masks, valid-neighbor jumps, and three-pixel boundary bands as the earlier comparison.

| Metric | Frozen DA | Adapted + head | Adapted without head |
|---|---:|---:|---:|
| Affine-aligned boundary AbsRel ↓ | 0.297967 | 0.198112 | 0.199751 |
| Affine-aligned boundary gradient error ↓ | 0.953100 | 0.942018 | 0.943354 |
| Boundary F1 at 3 px ↑ | 0.023667 | 0.026965 | 0.026141 |

Both adapted models substantially improve depth accuracy around the measured boundaries. The full model reduces boundary AbsRel by about 33.5% relative to frozen DA. The gradient-error change is smaller (about 1.16% relative), but its sequence-bootstrap interval also excludes zero. Boundary F1 does not show a clear improvement: its interval includes zero.

| Paired difference | Estimate | 95% sequence-bootstrap CI |
|---|---:|---:|
| Full minus frozen DA: boundary AbsRel | -0.099854 | [-0.114840, -0.084677] |
| Full minus frozen DA: gradient error | -0.011083 | [-0.015918, -0.006113] |
| Full minus frozen DA: F1 at 3 px | +0.003299 | [-0.002608, +0.008916] |
| Full minus no-head: boundary AbsRel | -0.001639 | [-0.004049, +0.000595] |
| Full minus no-head: gradient error | -0.001336 | [-0.003827, +0.000859] |
| Full minus no-head: F1 at 3 px | +0.000824 | [-0.001363, +0.003023] |

This supports a benefit from the complete adaptation procedure for boundary-region depth accuracy. It provides little evidence that the alignment head itself produces better contours: the full/no-head intervals all include zero, and the visual differences between those two models are small. It does not imply that every contour becomes sharper. The visual review includes examples where the frozen model retains cleaner car contours or finer gate structure.

The sparse LiDAR evaluation misses many true object contours. Training seeds are unmatched, and the earlier adapted-checkpoint reload discrepancy remains unresolved. These are exploratory results at matched low resolution, rather than claims about Depth Anything V2 at its usual higher inference resolution.

The frozen baseline evaluation was resumed from 351 saved frames; all 652 unique frame indices are present in the final CSV. Its predictions agree with the cached qualitative-comparison outputs on the independently checked frame. The adapted-model measurements are reused without alteration from the earlier complete runs.

See [paired statistics](three_model_comparison.json), [raw baseline measurements](per_sample.csv), and the [direct visual inspection](../raw_da_review/VISUAL_REVIEW.md).

Reproduce the frozen baseline from the repository root:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python manydepth/evaluate_depth_edges.py \
  --model raw_da=pretrained:vits:182x630 \
  --output figures/edge_ablation/raw_da_quantitative
```
