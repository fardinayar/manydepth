Eight-model KITTI visual comparison

20 uniformly random test images; RNG seed 42; all 20 included.
Frame identities and RGB SHA256 fingerprints were saved before inference.

Open index.html for all individual sheets, or overview.jpg for the contact sheet.
Each frame_XXX.png has RGB plus all eight models in a 3×3 grid. PDF versions embed the raster losslessly.
rgb/ contains copies of the original images. predictions/ contains unnormalized
float32 inverse-depth arrays, exact model/checkpoint fingerprints and input settings.
source/ records the shared runner and both Python environments. config.json is
the full configuration, including frame paths and official model source revisions.

Models: Ours ViT-B, Ours ViT-L, ProDepth, Depth Anything V2 ViT-L, Metric3D V2 ViT-L,
ManyDepth, UniDepth V2 ViT-L, Depth Pro 2 H+.

Display: same colormap and independent full-image 2nd-98th percentile inverse-
depth rule for every model. Bright colors mean near. No GT depth alignment.
No smoothing or sharpening. The colors compare geometry, not metric accuracy.
ProDepth/ManyDepth use target plus previous RGB; others use target RGB only.
Input resolutions follow each model's supported inference settings.

The HTML checkboxes produce a model-ID list for selection. Re-render a subset
using the existing shared entrypoint, e.g.
  outs/visual_comparison/venv/bin/python depth_predictions/vis.py \
    --config configs/evaluations/qualitative_7models_random20.json \
    --action render --models ours ours_vitl depth_anything
This changes sheets only; all raw predictions are retained.

All inference used GPUs 0 and 1. These newly selected random images replace the
unavailable original paper figure with the user's authorization.

Model-loading notes: ProDepth's placeholder ImageNet training initializer is
skipped before strictly loading the complete released checkpoint. Metric3D's
official checkpoint omits only the DINO training mask token, which is unused
for unmasked inference. Every other learned tensor is required to match.
Our model uses the existing checkpoint loader, including restoration of the
frozen DA V2 head before the trained adapters and alignment head are loaded.

review.zip contains the review figures, RGBs, configuration and metadata.
The larger raw .npy arrays remain in predictions/ in the workspace directory.
