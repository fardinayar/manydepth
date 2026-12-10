Cityscapes raw Depth Anything V2 evaluation

Completed 2026-12-09T16:53:30Z on GPUs 0 and 1; no training was needed.
1,525 official test frames, public ManyDepth SGM ground truth, 182x630 input.
The exact split and all image/camera/GT matches are in dataset_manifest.json.

Primary matched comparison (both use one per-image GT median depth scale):
Raw Depth Anything V2 ViT-S: abs_rel=0.14136778, sq_rel=1.60733401, rmse=7.35554830, rmse_log=0.19582143, delta1=0.84197304, delta2=0.95988165, delta3=0.98671518
Ours ViT-S (seed 1, unclipped GPS): abs_rel=0.11210078, sq_rel=1.07296334, rmse=6.27036239, rmse_log=0.16457533, delta1=0.88584686, delta2=0.97599092, delta3=0.99204659

The raw checkpoint exactly matches the official pretrained ViT-S encoder and
DPT head. It has no LoRA adapters or learned affine head. Raw predictions for
the median and affine evaluations are bit-identical (SHA256 verified).

The adapted control is the selected seed-1 unclipped-GPS ViT-S checkpoint from
outs/vits_gps_clipping/vits_gps_without_clipping_seed1/models/weights_4.
Its training config is preserved here; no Cityscapes fine-tuning was performed.
This newly evaluated checkpoint is distinct from historical paper table rows.

Protocol: keep the top 768 rows of original RGB/GT; resize the model disparity
to 2048x768; evaluate rows 256:768 and columns 192:1856 (512x1664). Use GT
depths strictly between .001 and 80 m; clip predictions to [.001,80] m after
alignment. Average the seven depth metrics across images equally.

results.json and summary.csv also report a separate raw-model per-image
inverse-depth affine fit to GT and the adapted model's direct metric scores.
The affine fit optimizes inverse-depth least squares, so it need not improve
every depth metric. Keep it separate from the median-only comparison. Raw
unscaled errors are intentionally omitted: DA V2 relative units are arbitrary.

The input resolution matches our low-resolution model; this is not a test of
raw DA V2 at its usual larger inference size. There is one adapted checkpoint;
these results do not estimate variation across training seeds.

All four per-image error arrays, exact sources/configs, logs, checkpoint and
archive fingerprints are included. Raw prediction arrays and the images remain
under outs/cityscapes_raw_depth_anything/. Official ZIP archives are retained on
the external experiment volume. Credentials and session cookies were not saved.
