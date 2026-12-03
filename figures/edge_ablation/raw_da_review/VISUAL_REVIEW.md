I inspected 10 object crops from eight KITTI test frames, comparing frozen Depth
Anything V2 ViT-S, the full adapted model, and the separately trained no-head
model. Every model receives the same 182 × 630 image and ImageNet normalization.
This comparison tests the foundation model at the adaptation resolution, rather
than its usual higher-resolution inference setting.

The clearest visual conclusion is that adaptation changes some boundaries, while
the adapted models with and without the scale–shift head look very similar. There
is no consistent visual advantage from the head in these examples.

| Frame / object | What I see |
|---|---|
| 0: pole above stone wall | Both adapted models give a thinner, more distinct vertical pole than raw DA. The two adapted contours are nearly identical. |
| 12: gate and stone pillar | Raw DA retains more fine gate-bar structure. Both adaptations smooth it substantially. |
| 110: foreground cyclist | All models identify the torso, but the bicycle, wheels, and legs remain poorly separated. The adapted torso is broader; this is not an obvious improvement in boundary accuracy. |
| 217: parked car | Raw DA has a more distinct roof-to-rear-shoulder step. The adapted models round the contour more; neither head setting consistently looks better. |
| 244: car and trees | All retain the nearby trunk, while adaptation changes its separation from the background and the distant trunks. The head changes little visibly. |
| 401: traffic-island sign | All blur or lose the narrow supports at this input resolution. This object is a road sign, not a pedestrian. |
| 434: cyclist beside railing | Both adapted models make the cyclist's head and upper body more distinct against the background. Raw DA largely blends the upper silhouette into the background. The head/no-head difference is much smaller. |
| 651: foreground car | Raw DA gives a cleaner roof contour. The adaptations have a faint extra contour/halo near the upper-left roof edge. |
| 651: road signs | Adaptation changes foreground/background separation, but neither adapted variant clearly restores all thin sign structures. |

These are qualitative observations, not measurements against dense boundary
labels. A sharper contour can still be misplaced. RGB texture edges alone are
not ground-truth depth boundaries. The examples were selected from RGB images
before inspecting model predictions; the three key examples deliberately show
both apparent benefits and losses from adaptation. They are illustrative rather
than a random estimate of average performance.

The crop maps use per-crop 2nd–98th percentile contrast normalization so that
arbitrary disparity scale and shift do not determine their appearance. They are
bilinearly resized to the same original RGB size, with no additional spatial
sharpening. Their colors should not be interpreted as comparable metric depths.
The individual figures also show disparity gradient magnitudes with a common
display range across the three models for each object.

The main figures use raw decoder fields before positivity clipping, to compare
their relative shape. The postprocessed key-example sheet instead uses the raw
foundation model's ReLU output and each adapted model's corrected output with
its 1/300 disparity floor, applied before resizing. The visual assessment is
unchanged on those three examples.

- [Three key examples](object_comparison_key_examples.jpg)
- [The same examples after positivity clipping](object_comparison_key_examples_postprocessed.jpg)
- [All examples, page 1](object_comparison_1.jpg)
- [All examples, page 2](object_comparison_2.jpg)
- [Exact regions](regions.json), [model and input metadata](metadata.json)

Recreate the figures from the repository root:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python manydepth/compare_depth_boundaries.py
```

Predictions are cached separately for each model. All 24 cached predictions were
checked for finite values and identical dimensions. A frozen-model frame also
matches the predictions used by the quantitative evaluator.
