# Config files and overrides

## Override order

Priority (lowest to highest):

1. **Saved run config** from `--load_weights_folder`, when provided
2. **Config file(s)** from `-c` / `--config` (if you pass multiple, **later files override earlier**)
3. **Command line** arguments

So: **CLI overrides config file overrides a saved run config.**

There are no parser defaults. A run needs either a complete config file, a config
that inherits a complete base via `extends`, or a saved run config from
`--load_weights_folder`.

## Base config inherited in-file (`extends`)

A YAML config can inherit a base **inside the file** via `extends`, so you don't need to pass the base on the CLI.

- **`extends: base.yaml`** – path is relative to the config file's directory. The base is loaded first, then the current file's keys override.
- **`extends: [first.yaml, second.yaml]`** – multiple bases; first, then second, then this file.

Example: `configs/ablation_lora_rank8.yaml` contains:

```yaml
extends: base_vitb.yaml
model_name: vitb_rank8
lora_encoder_rank: 8
lora_encoder_alpha: 8
lora_decoder_rank: 8
lora_decoder_alpha: 8
```

Then a single `-c configs/ablation_lora_rank8.yaml` resolves the inherited recipe plus these overrides.

## ViT-B ablations

The selected GPS recipe is **log loss + low-motion filtering, with no GPS
residual clipping**. Train the recommended low-resolution ViT-B config with
the existing entry point:

```bash
CUDA_VISIBLE_DEVICES=0 python manydepth/train.py -c configs/vitb_log_low_motion.yaml
```

This config matches the completed `log_low_motion` study except for output
paths. Direct AbsRel is **0.06642 ± 0.00016** across seeds 1–3, compared with
**0.06659 ± 0.00011** when clipping is added and **0.06738 ± 0.00046** with
clipping alone. Use GPU 0 or 1 as available.

For another backbone or resolution, apply `gps_log_low_motion.yaml` after the
complete config and give the new run a distinct output name, for example:

```bash
CUDA_VISIBLE_DEVICES=0 python manydepth/train.py \
  -c configs/ablations/vitb_table2/vitb_highres.yaml -c configs/gps_log_low_motion.yaml \
  --model_name vitb_highres_log_low_motion_seed1 --log_dir outs/vitb_log_low_motion
```

The high-resolution example has not been trained. Completed configs, manifests,
and checkpoints retain their historical settings for reproduction; the existing
main-table and component-ablation results must not be relabeled as unclipped.
The optional clipping implementation remains available for those experiments.

`base_vitb.yaml` inherits the completed head experiment's recipe: ViT-B,
182 × 630, seed 1, batch size 12, five epochs, and the existing local pose
pretraining. New runs write to `outs/vitb_ablations/`. The completed full model
and no-head model remain in `outs/vitb_head_ablation/`; reuse their results.
`base.yaml` remains the legacy ViT-S base for historical recipes.

| Config | Change from the full ViT-B model |
|--------|---------------------------------|
| `ablation_no_cls_scale_shift.yaml` | No alignment head; already complete |
| `ablation_no_consistency_loss.yaml` | No SSI consistency loss |
| `ablation_no_ignore_high_low_loss.yaml` | Keep all reprojection pixels |
| `ablation_gps_g2s_original.yaml` | Original G2S ratio loss and epoch schedule |
| `ablation_gps_ratio_matched.yaml` | Ratio loss with our moving-pair mask, reduction, and schedule |
| `ablation_no_loss_dynamic_weight.yaml` | Fixed GPS and SSI coefficients |
| `high_lora.yaml` | Encoder and decoder LoRA rank/alpha 32 |
| `ablation_lora_rank8.yaml` | Encoder and decoder LoRA rank/alpha 8 |
| `ablation_pose_from_scratch.yaml` | Random pose initialization |
| `ablation_pose_from_scratch_2x.yaml` | Random pose initialization, 10 epochs (2× budget) |

Rank 8, 16, and 32 all use alpha/rank = 1 in both encoder and decoder.
The 2× pose run starts fresh with a ten-epoch cosine schedule, the same 500-step
warmup and four-epoch GPS ramp, and a final checkpoint at `weights_9`.
The low-data table keeps the existing ViT-S results in
`released/mdp_{1,5,10,20,50}pct/weights_4/`. Its configs under `data_percent/`
continue to inherit the ViT-S `base.yaml` and are excluded from the ViT-B queue.

Use the existing trainer with a config argument for every run:

```bash
CUDA_VISIBLE_DEVICES=0 /data/fardin/miniconda3/envs/manydepth/bin/python \
  manydepth/train.py -c configs/ablation_gps_g2s_original.yaml
```

`--validate-config` prints the resolved configuration without creating a model.
`--preflight` performs one disposable forward/backward/optimizer step, saves
`preflight.json`, and exits without a model checkpoint. Start actual training in
a fresh process with the same config and seed.

The existing `ablation.sh` sequentially invokes that same training entry point.
Its default list contains nine component runs, excluding the completed full
and no-head models:

```bash
bash ablation.sh --validate-only
bash ablation.sh --list
bash ablation.sh --gpu 0 --detach
# Or select particular configs:
bash ablation.sh --gpu 0 configs/ablation_gps_g2s_original.yaml
```

The historical default queue accepts physical GPUs 0 and 1. A suite uses its
explicit GPU allowlist; the current multi-seed suite permits only GPU 2, as
requested on November 28. The queue checks card models and memory sizes, then
exposes only the selected physical UUID. A mismatch or failure stops the queue.
See [the experiment notes](../docs/VITB_ABLATIONS.md)
for loss definitions, controls, output locations, and queue management.

### Additional training seeds

`ablations/vitb_multiseed/plan.json` describes the three-seed follow-up. Seed 1
is reused; 22 inherited configs repeat the 11 retained experiments for seeds 2
and 3. They change only the output names and the training/data-loader seeds.
The existing trainer and queue are reused:

```bash
bash ablation.sh --suite configs/ablations/vitb_multiseed/plan.json --validate-only
bash ablation.sh --gpu 2 --suite configs/ablations/vitb_multiseed/plan.json --detach
```

New outputs go to `outs/vitb_multiseed/`. The suite runs each seed's matched
head boundary evaluation automatically once both checkpoints are complete.

### Patch versus whole-image SSI

`consistency_patch_size` defaults to `[32, 32]` for existing configs. The three
configs in `ablations/vitb_ssi_scope/` change it to `[182, 630]`, giving one
full-image window with the same normalization, margin, gradient term, validity
rule, and loss schedule. The optional extra global-L1 term remains disabled.

```bash
bash ablation.sh --suite configs/ablations/vitb_ssi_scope/plan.json --validate-only
bash ablation.sh --gpu 2 --suite configs/ablations/vitb_ssi_scope/plan.json --detach
```

This suite reuses the completed patch-SSI and no-SSI runs for seeds 1–3. It waits
automatically if GPU 2 has less than 20,000 MiB free. Its disk reserve is 10 GiB;
the three new final checkpoints and boundary caches fit the measured output
budget without deleting previous results. Status and outputs are under
`outs/vitb_ssi_scope/`. Each new optimizer-step preflight must match the original
patch model's initial weights and first augmented batch before training starts.
Each seed gets a patch-versus-global boundary comparison. Once all three finish,
the queue writes three-way depth means/sample SD and paired boundary gains to
`results.json` and `summary.csv` in that output directory.

### Incremental GPS loss controls

`ablations/vitb_gps_incremental/plan.json` adds GPS components in order:

| Stage | Low-motion filtering | GPS log-residual clipping |
|-------|----------------------|---------------------------|
| Log loss only | Off | Off |
| + Low-motion filtering | Keep displacement > 0.05 m | Off |
| + Residual clipping (completed full model) | Keep displacement > 0.05 m | Clamp to [-5, 5] |

The first two stages each train seeds 1–3; the final stage reuses the three
completed full models. The completed matched ratio-L2 controls are compared
with the second stage to isolate the residual formula with identical filtering,
reduction, and coefficient. All stages keep the photometric pixel mask enabled.

```bash
bash ablation.sh --suite configs/ablations/vitb_gps_incremental/plan.json --validate-only
bash ablation.sh --suite configs/ablations/vitb_gps_incremental/plan_gpu0.json --detach
bash ablation.sh --suite configs/ablations/vitb_gps_incremental/plan_gpu2.json --detach
```

These six new runs use the existing trainer, with one process on GPU 0 and one
on GPU 2 under the user's updated instruction. Each worker has three disjoint
assignments and its own tmux session, lock, and status under
`outs/vitb_gps_incremental/workers/gpu{0,2}/`. GPU 2's original active run
finishes uninterrupted; its replacement worker waits for the GPU queue lock,
then skips that completed checkpoint. The original queue's `stop_after_current`
file prevents it from taking jobs assigned to the other worker. GPU 2's worker
waits for GPU 0's queue to finish before writing the combined summary.
Outputs and paired component changes are under `outs/vitb_gps_incremental/`. On this machine,
that directory links to `/ehsan/fardin/manydepth_runs/vitb_gps_incremental_20261205`
because the local drive cannot hold the additional checkpoints. The queue
checks free space on the output volume and requires a 15 GiB reserve.

The six new runs are complete. The numerical summary, paired component
changes, manifest, and six matched preflight audits are saved in
`results/vitb_gps_incremental/`; see the
[incremental results](../docs/VITB_ABLATION_RESULTS.md#incremental-gps-loss-study).

### Clipping-only GPS follow-up

The separate clipping-only GPS follow-up uses
`ablations/vitb_gps_clipping_only/plan.json`. Its three configs inherit the
completed low-resolution log-only runs for seeds 1–3 and change only the output
paths and `gps_log_residual_clip` to `5.0`; the low-motion gate stays disabled.
It uses the same five-epoch ViT-B recipe at 182×630 and batch size 12. Run it
through the existing queue:

```bash
bash ablation.sh --suite configs/ablations/vitb_gps_clipping_only/plan.json --detach
```

The queue selects GPU 0 under the updated GPU 0/1 instruction and waits for
20,000 MiB free. It checks matched preflight initialization and first batches,
and automatically compares the new models with all completed GPS controls.
Its outputs are under `outs/vitb_gps_clipping_only/`.

All three runs are complete. Clipping-only direct AbsRel is
**0.06738 ± 0.00046**, compared with **0.06642 ± 0.00016** for low-motion-only;
low-motion-only wins in all three seeds. The complete five-condition summary,
paired changes, manifest, and preflight audits are saved under
`results/vitb_gps_clipping_only/`.

### One-seed ViT-S GPS clipping check

`ablations/vits_gps_clipping/plan.json` compares two fresh ViT-S runs with
GPS log-residual clipping disabled or set to ±5. Both keep low-motion filtering
enabled and use seed 1 for initialization and sampling, 182×630 inputs, batch
size 12, five epochs, rank-16 LoRA, the alignment head, and 32×32 SSI. They run
sequentially on GPU 1 through the existing entry point and shared queue:

```bash
bash ablation.sh --gpu 1 --suite configs/ablations/vits_gps_clipping/plan.json --detach
```

The suite permits GPUs 0 and 1 and requires at least 20,000 MiB free. Its
preflights verify identical initial weights and the first batch before the
clipped run trains. Status, logs, checkpoints, and the final 652-image depth
comparison are written to `outs/vits_gps_clipping/`, linked to
`/ehsan/fardin/manydepth_runs/vits_gps_clipping_20261208`.
This one-seed check cannot estimate training-seed variability; sample SD is
reported as unavailable (`null`) rather than zero. Both runs are complete.
Direct AbsRel is **0.07244 without clipping** and **0.07247 with clipping**;
RMSE is **3.30321** and **3.32145**, respectively. This one-seed check shows
essentially unchanged AbsRel and does not support adding clipping. The matched
initial weights and first batch passed verification. Reports are saved under
`results/vits_gps_clipping/`.

### Table 3 improved-GT evaluation audit

`evaluations/table3_improved_gt.yaml` provides evaluation overrides for the five
existing low-data ViT-S checkpoints: 652-image improved GT, batch 2, two workers,
student inference, direct metric output plus per-image median scaling. No
training is needed to run this evaluation.

The completed audit found a checkpoint/code mismatch. Four saved heads have
two hidden layers while the current evaluator constructs three. Matching the
head depth and requiring strict complete weight loading still does not reproduce
the original Table 3 numbers. The report includes both the improved benchmark
and the original 697-image Eigen check. These scores are **not accepted as a
verified historical low-data ablation**. The old source is unavailable; the
completed fresh retraining below replaces the paper rows.

Use the source snapshot and compatibility patch in `results/table3_improved_gt/`
to reproduce this audit. The original checkpoints and old table were archived; the paper now uses fresh retraining results.
See the [audit results](../docs/VITB_ABLATION_RESULTS.md#table-3-low-data-vit-s-checkpoint-audit--not-verified)
and [loading diagnosis](../results/table3_improved_gt/loading_audit.json).

### Fresh Table 3 training: one-seed ViT-S

The original low-data checkpoint/code source is unavailable, so
`ablations/vits_low_data/plan.json` retrains the five fractions using the current
recipe. All runs use ViT-S at 182×630, batch 12, seed 1 for model initialization
and sampling, five epochs, rank-16 LoRA, the alignment head, 32×32 SSI, and
unclipped GPS log loss with low-motion filtering. No weights are resumed from
the historical low-data models.

| Training-data fraction | Unique target frames | Dataset entries per epoch | Optimizer updates |
|---|---:|---:|---:|
| 1% | 398 | 39,810 | 16,585 |
| 5% | 1,990 | 39,810 | 16,585 |
| 10% | 3,981 | 39,810 | 16,585 |
| 20% | 7,962 | 39,810 | 16,585 |
| 50% | 19,905 | 39,810 | 16,585 |

The target-frame subsets are nested prefixes of one seed-1 shuffle. The normal
trainer repeats each subset to a full-length epoch (six entries are dropped
for complete batches), keeping the warmup,
curriculum, scheduler, and optimizer budget matched. Adjacent source frames
and GPS remain available for every selected target as usual. The fresh
100% unclipped run in `outs/vits_gps_clipping/` is reused as a matching reference.

```bash
bash ablation.sh --gpu 0 --suite configs/ablations/vits_low_data/plan.json --detach
```

The five runs execute sequentially through `manydepth/train.py -c CONFIG` on
GPU 0; the independent GPU 1 clipping study is complete. Only GPUs 0/1 are allowed. All model
outputs, exact selected/repeated frame lists, source snapshots, and preflight
audits are saved under `outs/vits_low_data/`, linked to
`/ehsan/fardin/manydepth_runs/vits_low_data_20261208`. All five runs and evaluations are complete. The summary scores the 652-image
improved Eigen benchmark, reporting direct metric and median-scaled output.
With one seed, sample SD is unavailable.

All five actual-subset and optimizer preflights passed, including matched shared
initial weights, identical CLS-head initialization across fractions, and zero
overlap between selected train targets/context and improved-GT test frames.
All five checkpoints passed final config, tensor-finiteness, resolution, epoch,
and update-count checks. Full metrics, including the matching 100% reference,
are saved in `results/vits_low_data/table3.json` and `table3.csv`. Table 3 in the
paper now uses these fresh improved-GT results. The historical partial report is
superseded. The code/config snapshot, exact subset lists, and audit reports are
preserved with the new checkpoints.

### Raw Depth Anything V2 on Cityscapes

Raw ViT-S is evaluated at 182×630 on our 1,525-image Cityscapes test
list. The staged `mono_encoder.pth` and `mono_depth.pth` tensors are identical
to `checkpoints/depth_anything_v2_vits.pth`: there are no LoRA adapters or learned
alignment-head weights. Raw relative output is not a calibrated metric baseline.

The public ManyDepth SGM depth cache has been downloaded and extracted into
`splits/cityscapes/gt_depths/`. The official test RGB images and camera JSONs
have also been downloaded and extracted. The single-frame loader supports the archive's standard
`camera/test/` layout as well as the legacy nested layout; it no longer requires
the sequence archive when evaluating frame 0 alone.

The existing `download_cityscapes.pbs` script expects `CITYSCAPES_USER` and
`CITYSCAPES_PASS` environment variables. Its form string is a printf template,
not stored credentials. The user subsequently provided a working account and
authorized the official RGB/camera downloads. Authentication succeeded with
credentials and cookies kept only in process memory. Download/extraction status
is recorded in `outs/cityscapes_raw_depth_anything/data/download_status.json`;
evaluation status is in `outs/cityscapes_raw_depth_anything/evaluation_status.json`.

With the dataset at
`outs/cityscapes_raw_depth_anything/data/cityscapes`, use the existing evaluator:

```bash
CUDA_VISIBLE_DEVICES=0 python manydepth/evaluate_depth_mda.py \
  -c configs/evaluations/cityscapes_raw_vits_affine.yaml
CUDA_VISIBLE_DEVICES=0 python manydepth/evaluate_depth_mda.py \
  -c configs/evaluations/cityscapes_raw_vits_median.yaml
CUDA_VISIBLE_DEVICES=1 python manydepth/evaluate_depth_mda.py \
  -c configs/evaluations/cityscapes_ours_vits_median.yaml
```

The first pass saves predictions and reports the teacher branch's per-image
inverse-depth least-squares scale-and-shift fit. The second scores those exact
raw predictions with median scaling only, matching the alignment used for our
non-metric student results. Report these two protocols separately. Both use the
same Cityscapes crop, valid-depth mask, and 80 m prediction cap. Setup status,
checkpoint hashes, protocol details, and the GT archive checksum are in
`results/cityscapes_raw_depth_anything/experiment_manifest.json`.
The third config re-evaluates the selected, unclipped GPS ViT-S seed-1 checkpoint
on those same images with median scaling, and also saves direct metric errors.
Its weights are staged through links in a separate evaluation folder so the
training checkpoint and historical results are preserved. The new control is
identified explicitly; historical Cityscapes scores in the paper are not treated
as reproduced by this run. Completed results are saved to `results.json` and
`summary.csv` in the result bundle above.
At this matched resolution with median scaling, raw ViT-S has AbsRel 0.141368,
RMSE 7.355548, and delta1 0.841973; the selected adapted ViT-S has AbsRel
0.112101, RMSE 6.270362, and delta1 0.885847. Raw ViT-S with the separate
GT inverse-depth affine fit has AbsRel 0.119639 and RMSE 7.341814. That fit
optimizes inverse-depth least squares, so it need not improve every depth metric.

### Main Table 2: high-resolution ViT-B

`ablations/vitb_table2/vitb_highres.yaml` trains one ViT-B full model at
**378×1246 (height×width)**. It matches the released ViT-L recipe's microbatch
2, gradient accumulation 6 (effective batch 12), five epochs, learning rate
`1e-4`, rank/alpha 16, 300 m depth cap, zero CLS/position-token learning rate,
GPS log loss with the 0.05 m gate and ±5 clipping, and local 32×32 SSI.

The historical `configs_514/vitb.yaml` instead uses microbatch 3/accumulation 4,
a 1000 m depth cap, and token learning-rate multiplier 1. The new comparison
does not inherit those differences. It fixes training and loader seeds to 1
and uses the current reproducible initialization controls. The original Large
run did not record an explicit seed. `comparison.json` records every resolved
config difference, including logging, evaluation, and local pose-loading details.

```bash
bash ablation.sh --suite configs/ablations/vitb_table2/plan.json --validate-only
bash ablation.sh --suite configs/ablations/vitb_table2/plan.json --detach
```

The existing queue and trainer are reused. This suite permits only GPU 2 and
waits until it has no active compute processes. Outputs and status are under
`outs/vitb_table2/`, linked on this machine to
`/ehsan/fardin/manydepth_runs/vitb_table2_20261206`. The optimizer-step preflight
must pass before the fresh training process starts. The run retains its final
full checkpoint and evaluates on the same 652-image Eigen benchmark, saving
both direct and median-scaled errors. Historical Large scores and its fresh
evaluation report remain separate references in the manifest.

This run is complete: five epochs, 16,590 optimizer updates, and the final
652-image evaluation. Direct AbsRel is **0.06123** and median-scaled AbsRel is
**0.05279**. See the [high-resolution result table](../docs/VITB_ABLATION_RESULTS.md#main-table-2-high-resolution-backbones)
and the reproducibility bundle under `results/vitb_table2/`.

## Qualitative comparison on 20 random KITTI frames

`evaluations/qualitative_7models_random20.json` fixes 20 uniformly sampled frames
from the 652-image improved-GT KITTI test split (NumPy default_rng seed 42).
The selection was saved before inference. The eight models are ours (ViT-B and ViT-L),
ProDepth, raw Depth Anything V2 (ViT-L), Metric3D V2 (ViT-L), ManyDepth,
UniDepth V2 (ViT-L), and Depth Pro 2 (H+).

Use the existing shared visualization entrypoint with this config:

```bash
CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/manydepth_matplotlib \
  outs/visual_comparison/venv/bin/python depth_predictions/vis.py \
  --config configs/evaluations/qualitative_7models_random20.json \
  --action infer --model ours_vitl

MPLCONFIGDIR=/tmp/manydepth_matplotlib \
  outs/visual_comparison/venv/bin/python depth_predictions/vis.py \
  --config configs/evaluations/qualitative_7models_random20.json --action render
```

Inference accepts one model ID per process to isolate upstream module names.
Depth Pro 2 uses `/data/fardin/temp/depthpro2-venv/bin/python`; the remaining
models use the isolated comparison environment above. The completed comparison
used GPUs 0 and 1. To render a selected subset, add `--models ours prodepth
 depth_anything` to the render command (this replaces the rendered sheets, while
preserving all raw predictions).

Artifacts are in `figures/qualitative_7models_random20/`: `index.html`,
`overview.jpg`, individual PNG/PDF sheets, original `rgb/`, raw inverse-depth
`predictions/`, and preprocessing/checkpoint metadata. Each full map uses the
same 2nd–98th percentile inverse-depth display rule independently. The figures
compare shape and boundaries; their colors do not establish metric accuracy.
No GT depth, smoothing, sharpening, or test-time augmentation is used.
ProDepth and ManyDepth also receive the preceding RGB frame, as in their official
inference protocols. Native input resolutions and preprocessing differ by model
and are recorded explicitly. These are newly selected random images, replacing
the unavailable paper Figure 3 images with the user's authorization.
