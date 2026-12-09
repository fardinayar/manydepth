# ViT-B results and ablations

The selected GPS objective is **log loss + low-motion filtering, without
residual clipping**. The completed three-seed GPS study gives direct AbsRel
**0.06642 ± 0.00016** and RMSE **3.090 ± 0.043** at 182×630. New training
should use `configs/vitb_log_low_motion.yaml`, or apply the
`configs/gps_log_low_motion.yaml` overlay to another complete recipe.

The main-table and earlier component-ablation checkpoints below were trained
with GPS log-residual clipping at ±5. Their recorded scores and recipes remain
unchanged. They need retraining to represent the selected unclipped recipe;
the low-resolution GPS result cannot replace a high-resolution main-table row.

## Main Table 2: high-resolution backbones

The new ViT-B model completed five epochs and 16,590 optimizer updates on GPU 2.
Both backbones use **378×1246 (height×width)** inputs, microbatch 2, six gradient
accumulation steps (effective batch 12), LoRA rank/alpha 16, learning rate
`1e-4`, a 300 m depth cap, and zero encoder token learning rate. The saved
ViT-B checkpoint metadata and resolved training config agree on this resolution.

Scores use the **652-image improved KITTI Eigen benchmark**. Direct output uses
the predicted metric scale. Median-scaled output uses one ground-truth scale
factor per image, with no fitted shift. The ViT-L row comes from its fresh
evaluation under the current evaluator, rather than its older archived scores.

| Backbone | Output | AbsRel ↓ | SqRel ↓ | RMSE ↓ | RMSElog ↓ | δ1 ↑ | δ2 ↑ | δ3 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ViT-B, new run | Direct metric | 0.06123 | 0.24697 | 2.74046 | 0.09167 | 0.96617 | 0.99573 | 0.99880 |
| ViT-L, fresh evaluation | Direct metric | 0.06228 | 0.26962 | 2.77216 | 0.09148 | 0.96826 | 0.99541 | 0.99875 |
| ViT-B, new run | Median-scaled | 0.05279 | 0.22543 | 2.65696 | 0.08445 | 0.97171 | 0.99582 | 0.99873 |
| ViT-L, fresh evaluation | Median-scaled | 0.05447 | 0.24375 | 2.67886 | 0.08455 | 0.97316 | 0.99567 | 0.99876 |

These are one checkpoint per backbone; the ViT-B run uses seed 1 and the
historical ViT-L config does not record an explicit seed. The comparison does
not estimate seed variability. ViT-B has lower AbsRel, SqRel, and RMSE in both
output modes, while ViT-L has higher δ1. This does not establish a general
backbone ranking. These improved-ground-truth scores must not be mixed with
the original 697-image Eigen scores or treated as a protocol-matched comparison
to quoted third-party numbers whose evaluation details have not been verified.

Checkpoint: `outs/vitb_table2/vitb_table2_highres_seed1/models/weights_4`.

[Full-precision results](../results/vitb_table2/results.json) ·
[CSV table](../results/vitb_table2/summary.csv) ·
[Training config](../results/vitb_table2/training_config.yaml) ·
[Experiment manifest](../results/vitb_table2/experiment_manifest.json) ·
[Fresh ViT-L evaluation](../results/vitb_table2/reference_evaluation.json) ·
[Bundle checksums](../results/vitb_table2/bundle_metadata.json)

## Table 3: fresh low-data ViT-S, improved GT

All five fresh runs and final evaluations are complete. This replaces the
historical low-data rows in the paper. The matched 100% unclipped ViT-S control
is reused as a reference. Every checkpoint is ViT-S with 12 encoder blocks,
width 384, a three-layer CLS head, 182×630 inputs, and seed 1. All use batch 12,
five epochs, 16,585 optimizer updates, rank-16 LoRA, local SSI, and GPS log loss
with low-motion filtering and no residual clipping.

The subsets contain 398 / 1,990 / 3,981 / 7,962 / 19,905 unique target frames
for 1 / 5 / 10 / 20 / 50 percent. They are nested prefixes of one shuffle and
are repeated to 39,810 entries per epoch; six entries are dropped for complete
batches. This compares data availability with a fixed optimization budget.
Standard adjacent source frames and GPS are retained. Preflights verified the
actual frame lists, matched initialization, and zero train/test context overlap.

All scores use the same 652-image improved Eigen benchmark. Direct metric
output uses no ground-truth scale. MS applies one median ratio per image,
without a fitted shift. Values are per-image means from one checkpoint per
fraction; training-seed variability is not estimated.

| Training data | Direct AbsRel ↓ | Direct RMSE ↓ | MS AbsRel ↓ | MS RMSE ↓ |
|---|---:|---:|---:|---:|
| 1% | 0.07960 | 3.62722 | 0.07222 | 3.53527 |
| 5% | 0.07376 | 3.40878 | 0.06796 | 3.34245 |
| 10% | 0.07354 | 3.38273 | 0.06698 | 3.31870 |
| 20% | 0.07286 | 3.34015 | 0.06606 | 3.26518 |
| 50% | 0.07236 | 3.31413 | 0.06515 | 3.23159 |
| 100% reference | 0.07244 | 3.30321 | 0.06474 | 3.21869 |

From 1% to 50%, direct AbsRel improves from 0.07960 to 0.07236. At 5% it is
0.07376, compared with 0.07244 for the full-data reference. The small direct
AbsRel reversal between 50% and 100% does not establish that less data is better.
All checkpoint tensors and saved resolutions were checked; the final epoch is
4 and optimizer step is 16,585 for every condition. Saved configs match the
frozen manifest, and every reported metric matches its finite 652×7 error array.

[Full Table 3 metrics](../results/vits_low_data/table3.json) ·
[CSV table](../results/vits_low_data/table3.csv) ·
[Checkpoint audits](../results/vits_low_data/checkpoint_audits.json) ·
[Training manifest](../results/vits_low_data/experiment_manifest.json) ·
[Subset preflights](../results/vits_low_data/preflight_audits.json) ·
[Frozen source](../results/vits_low_data/source_snapshot.tar.gz)

## Table 3: low-data ViT-S checkpoint audit — not verified

All five available `released/mdp_{1,5,10,20,50}pct/weights_4` checkpoints
were evaluated at 182×630 on the 652-image improved Eigen benchmark and
checked on the original 697-image Eigen protocol. **None reproduces its
archived Table 3 scores. These are checkpoint audit results, not verified
low-data ablation results, and must not replace the paper table.**

| Saved data-fraction label | Hidden CLS-head layers | Improved-GT direct AbsRel ↓ | Improved-GT MS AbsRel ↓ | Original Table 3 reproduced? |
|---|---:|---:|---:|---|
| 1% | 2 | 0.93794 | 0.29701 | No |
| 5% | 3 | 0.91103 | 0.14904 | No |
| 10% | 2 | 0.94945 | 0.34233 | No |
| 20% | 2 | 0.95076 | 0.34438 | No |
| 50% | 2 | 0.94435 | 0.30467 | No |

The current evaluator constructs a three-layer CLS head. Four saved heads
have two layers, so the initial evaluation left an extra layer randomly
initialized. An isolated evaluation copy matches the saved head depth,
verifies that duplicated convolution aliases are identical, and requires
zero missing or unexpected encoder and decoder keys. Even after this strict
loading, the original scores do not reproduce: the 1% checkpoint gives
original-Eigen direct AbsRel 0.94156 versus the paper's 0.101. Checks of the
historical standardized-field affine also fail to recover that row. The
original nonparametric forward operations cannot be established from the
saved tensors alone.

The data fractions above come from saved YAML labels; the original training
subsets and sampling strategy are not independently verified. The saved
training-state files all record step 16,585; this is consistent with the current
trainer's deliberate repetition of each subset to keep the update budget fixed,
and is not itself evidence of an incorrect fraction. There is one checkpoint per label,
so no training-seed standard deviation is reported for the historical audit.
Those scores remain unverified. The original source is unavailable, and the
completed fresh study above now replaces Table 3 in the paper. This does not
retroactively validate the old checkpoints. The original table is preserved
in the historical audit bundle.

[Full audit metrics](../results/table3_improved_gt/results.json) ·
[CSV: both protocols and output modes](../results/table3_improved_gt/summary.csv) ·
[Loading diagnosis](../results/table3_improved_gt/loading_audit.json) ·
[Checkpoint/config manifest](../results/table3_improved_gt/experiment_manifest.json) ·
[Compatibility patch](../results/table3_improved_gt/legacy_evaluation_compat.patch) ·
[Evaluation source snapshot](../results/table3_improved_gt/evaluation_source.tar.gz) ·
[Archived original table](../results/table3_improved_gt/original_table3.tex)

## Three-seed depth results

The original 22 follow-up training runs and both new head/no-head boundary evaluations are complete.
The whole-image SSI follow-up adds three completed runs and three boundary comparisons.
Together with the existing seed-1 runs, this gives three seeds (1, 2, 3) for all 12 variants below.
These ablations use **ViT-B, 182×630**, effective batch size 12, and 652 KITTI Eigen benchmark images per run.

Values are mean +/- sample standard deviation across the three training seeds (ddof=1).
Metrics are averaged over images within each run before averaging over training seeds.
Main metrics use predicted metric scale; MS denotes per-image ground-truth median scaling.

| Variant | Epochs | AbsRel ↓ | SqRel ↓ | RMSE ↓ | δ1 ↑ | MS AbsRel ↓ | MS RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical full model (rank 16; GPS clip ±5) | 5 | 0.0666 ± 0.0001 | 0.3126 ± 0.0016 | 3.091 ± 0.028 | 0.9560 ± 0.0012 | 0.0594 ± 0.0002 | 3.005 ± 0.020 |
| Without alignment head | 5 | 0.0672 ± 0.0001 | 0.3190 ± 0.0006 | 3.141 ± 0.020 | 0.9540 ± 0.0006 | 0.0600 ± 0.0001 | 3.054 ± 0.012 |
| Without SSI consistency | 5 | 0.0672 ± 0.0004 | 0.3164 ± 0.0051 | 3.117 ± 0.045 | 0.9546 ± 0.0017 | 0.0597 ± 0.0004 | 3.032 ± 0.037 |
| Whole-image SSI (182×630) | 5 | 0.0674 ± 0.0003 | 0.3180 ± 0.0031 | 3.116 ± 0.033 | 0.9544 ± 0.0014 | 0.0599 ± 0.0003 | 3.026 ± 0.023 |
| Without high-loss filtering | 5 | 0.0704 ± 0.0005 | 0.3241 ± 0.0063 | 3.187 ± 0.044 | 0.9510 ± 0.0015 | 0.0602 ± 0.0004 | 3.061 ± 0.033 |
| Original G2S GPS loss | 5 | 0.0696 ± 0.0006 | 0.3296 ± 0.0024 | 3.214 ± 0.037 | 0.9517 ± 0.0017 | 0.0618 ± 0.0003 | 3.151 ± 0.025 |
| Ratio GPS loss, matched mask/schedule | 5 | 0.0680 ± 0.0004 | 0.3194 ± 0.0010 | 3.135 ± 0.024 | 0.9544 ± 0.0009 | 0.0604 ± 0.0001 | 3.063 ± 0.012 |
| Fixed SSI/GPS weights | 5 | 0.0710 ± 0.0006 | 0.3956 ± 0.0014 | 3.363 ± 0.019 | 0.9455 ± 0.0009 | 0.0658 ± 0.0004 | 3.294 ± 0.017 |
| LoRA rank 8 | 5 | 0.0679 ± 0.0002 | 0.3203 ± 0.0005 | 3.135 ± 0.028 | 0.9527 ± 0.0010 | 0.0608 ± 0.0002 | 3.045 ± 0.024 |
| LoRA rank 32 | 5 | 0.0662 ± 0.0003 | 0.3157 ± 0.0006 | 3.097 ± 0.021 | 0.9565 ± 0.0009 | 0.0588 ± 0.0003 | 3.010 ± 0.014 |
| Pose from scratch (1x budget) | 5 | 0.0709 ± 0.0008 | 0.3395 ± 0.0064 | 3.274 ± 0.046 | 0.9474 ± 0.0007 | 0.0631 ± 0.0007 | 3.182 ± 0.018 |
| Pose from scratch (2x budget) | 10 | 0.0672 ± 0.0007 | 0.3383 ± 0.0045 | 3.257 ± 0.032 | 0.9532 ± 0.0008 | 0.0609 ± 0.0004 | 3.185 ± 0.027 |

The ten-epoch pose run is a higher-budget control; the five-epoch pose row is the equal-budget comparison.
LoRA ranks 8, 16, and 32 use alpha equal to rank in both encoder and decoder.

## One-seed ViT-S GPS clipping result

Both fresh matched runs are complete on the 652-image improved Eigen benchmark.
They use ViT-S, seed 1, 182×630, batch 12, five epochs, and low-motion filtering.
Initial weights and first augmented batch matched; only the GPS residual cap
and model name differ.

| GPS log-loss setup | Direct AbsRel ↓ | Direct RMSE ↓ | MS AbsRel ↓ | MS RMSE ↓ |
|---|---:|---:|---:|---:|
| No residual clipping | 0.07244 | 3.30321 | 0.06474 | 3.21869 |
| Residual clipping at ±5 | 0.07247 | 3.32145 | 0.06491 | 3.23313 |

Clipping raises direct AbsRel by 0.0000206 on this seed. The values are
essentially unchanged; this one-seed check does not support adding clipping.
It cannot estimate training-seed variability or establish statistical
significance. The selected recipe remains log loss with low-motion filtering
and no residual clipping.

[Full metrics](../results/vits_gps_clipping/results.json) ·
[Conclusion](../results/vits_gps_clipping/conclusion.json) ·
[Matched preflight](../results/vits_gps_clipping/comparison_preflight.json)

## Incremental GPS loss study

All six incremental runs and three clipping-only follow-up runs are complete.
This study uses the same 182×630 ViT-B recipe
and seeds 1–3. The clipped full model and the matched ratio-L2 controls are reused.
Values are mean ± sample SD across seeds; errors are scored on the 652-image
improved benchmark. The photometric high-loss pixel mask stays enabled.

| GPS variant | Direct AbsRel ↓ | Direct RMSE ↓ | MS AbsRel ↓ |
|---|---:|---:|---:|
| Log loss only | 0.06752 ± 0.00011 | 3.129 ± 0.026 | 0.05981 ± 0.00015 |
| + Low-displacement filtering | 0.06642 ± 0.00016 | 3.090 ± 0.043 | 0.05925 ± 0.00028 |
| Matched ratio-L2 + low-displacement filtering | 0.06803 ± 0.00036 | 3.135 ± 0.024 | 0.06035 ± 0.00014 |

These are the GPS variants used in the paper's objective ablation. All three
use uncapped residuals. The moving-pair gate retains GPS displacement >0.05 m.
The log-versus-ratio comparison uses the filtered log row so the mask,
reduction, and coefficient match. The results support log loss and low-motion
filtering, which is the selected recipe.

The completed clipping experiments are retained here as historical evidence
for removing residual clipping from the selected method:

| Historical GPS variant | Direct AbsRel ↓ | Direct RMSE ↓ | MS AbsRel ↓ |
|---|---:|---:|---:|
| Low-motion filtering + log-residual clipping | 0.06659 ± 0.00011 | 3.091 ± 0.028 | 0.05935 ± 0.00024 |
| Clipping only, no low-motion gate | 0.06738 ± 0.00046 | 3.123 ± 0.043 | 0.05969 ± 0.00038 |

Clipping bounds log residuals to ±5 before squaring. With the low-motion gate
enabled, adding clipping raises mean direct AbsRel by 0.00017. Clipping alone
also has higher direct AbsRel than low-motion filtering alone in all three
seeds: the paired mean increase is 0.00096 ± 0.00031 (sample SD), or 1.44%
relative to the low-motion-only mean. These runs do not support replacing the
low-motion gate with clipping. Low-motion-only has the lowest mean direct
AbsRel among the tested log-loss conditions. The follow-up trained on GPU 0;
all three initial-weight and first-batch comparisons passed.

[Full five-condition results](../results/vitb_gps_clipping_only/results.json) ·
[Paired component changes](../results/vitb_gps_clipping_only/component_changes.csv) ·
[Experiment manifest](../results/vitb_gps_clipping_only/experiment_manifest.json) ·
[Recipe selection](../results/vitb_gps_clipping_only/recipe_selection.json) ·
[Original incremental study](../results/vitb_gps_incremental/results.json)

## Patch versus whole-image SSI

The same complete SSI formula is used with overlapping 32×32 windows or one 182×630 window.
The head, teacher, margin, gradient term, validity rule, loss coefficient/schedule, optimizer,
five-epoch budget, and batch size 12 are matched. Initial model weights and first augmented
batches matched the stored patch-control audits in every seed.

Patch SSI has lower AbsRel and RMSE than whole-image SSI in each of seeds 1, 2, and 3.
Mean unscaled AbsRel is 1.23% lower than whole-image SSI and 0.92% lower than no SSI.
The global depth gains are modest; the boundary comparison provides additional support.
Both boundary definitions favor patch SSI in all three seed means.

| Training seed | Depth-jump F1 gain at 3 px (pp) | Normalized-Canny F1 gain at 3 px (pp) |
|---|---:|---:|
| 1 | +1.171 | +1.727 |
| 2 | +2.179 | +1.746 |
| 3 | +1.890 | +1.600 |
| Mean ± sample SD | +1.746 ± 0.519 | +1.691 ± 0.079 |

Gains are patch minus whole-image F1. Across-seed standard deviations are not confidence intervals.
All per-seed depth-jump 95% sequence-bootstrap intervals at 3 px are positive. The corresponding
Canny interval crosses zero for seed 1; the intervals for seeds 2 and 3 are positive.
The edge reference is Large-model pseudo-ground truth, so these scores establish reference agreement.
The results support the patch design in this three-seed KITTI setup, without establishing universal superiority.

[Full numerical SSI comparison](../results/vitb_ssi_scope/results.json) ·
[Per-seed boundary scores and intervals](../results/vitb_ssi_scope/boundary_per_seed.csv) ·
[Experiment manifest](../results/vitb_ssi_scope/experiment_manifest.json)

## Head boundary results across training seeds

Reference: frozen Depth Anything V2-Large pseudo-ground truth at matched input resolution.
The table reports paired with-head minus without-head F1, in percentage points, at 3 native-image pixels.

| Training seed | Depth-jump F1 gain (pp) | Normalized-Canny F1 gain (pp) |
|---|---:|---:|
| 1 | +1.390 | +2.228 |
| 2 | +1.487 | +1.111 |
| 3 | +1.416 | -0.447 |
| Mean ± sample SD | +1.431 ± 0.050 | +0.964 ± 1.343 |

The primary depth-jump benefit is positive in all three training seeds.
Normalized-Canny agreement is seed dependent: seed 3 favors the model without the head.
These across-seed standard deviations differ from the per-seed driving-sequence bootstrap confidence intervals.
The latter are included in the committed [per-seed boundary results](../results/vitb_ablation/boundary_per_seed.csv)
and the individual reports for [seed 1](../results/vitb_ablation/boundary_seed_1.json),
[seed 2](../results/vitb_ablation/boundary_seed_2.json), and [seed 3](../results/vitb_ablation/boundary_seed_3.json).

Full-precision results, local checkpoint paths and individual seed metrics:
[results.json](../results/vitb_ablation/results.json).
CSV files: [depth summary](../results/vitb_ablation/depth_summary.csv),
[depth per seed](../results/vitb_ablation/depth_per_seed.csv),
[boundary summary](../results/vitb_ablation/boundary_summary.csv), and
[boundaries per seed](../results/vitb_ablation/boundary_per_seed.csv).
The result bundle contains numerical reports and resolved experiment configurations;
checkpoint paths refer to the local training outputs.

## Historical seed-1 depth results

| Variant | Epochs | AbsRel ↓ | SqRel ↓ | RMSE ↓ | δ1 ↑ | MS AbsRel ↓ | MS RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full model (ours; rank 16) | 5 | 0.0665 | 0.3125 | 3.080 | 0.9564 | 0.0593 | 2.992 |
| Without alignment head | 5 | 0.0672 | 0.3197 | 3.138 | 0.9542 | 0.0601 | 3.052 |
| Without SSI consistency | 5 | 0.0668 | 0.3111 | 3.077 | 0.9562 | 0.0593 | 3.001 |
| Without high-loss filtering | 5 | 0.0697 | 0.3168 | 3.149 | 0.9519 | 0.0597 | 3.028 |
| Original G2S GPS loss | 5 | 0.0702 | 0.3316 | 3.194 | 0.9527 | 0.0618 | 3.141 |
| Ratio GPS loss, matched mask/schedule | 5 | 0.0681 | 0.3195 | 3.121 | 0.9553 | 0.0603 | 3.055 |
| Fixed SSI/GPS weights | 5 | 0.0711 | 0.3953 | 3.345 | 0.9462 | 0.0655 | 3.275 |
| LoRA rank 8 | 5 | 0.0678 | 0.3200 | 3.108 | 0.9534 | 0.0607 | 3.022 |
| LoRA rank 32 | 5 | 0.0659 | 0.3164 | 3.074 | 0.9574 | 0.0585 | 2.995 |
| Pose from scratch (1x budget) | 5 | 0.0709 | 0.3452 | 3.320 | 0.9466 | 0.0627 | 3.201 |
| Pose from scratch (2x budget) | 10 | 0.0670 | 0.3399 | 3.293 | 0.9523 | 0.0609 | 3.206 |

The [experiment manifest](../results/vitb_ablation/experiment_manifest.json) records
the resolved training configurations, seed-1 checkpoint references, and source hashes.
[Bundle metadata](../results/vitb_ablation/bundle_metadata.json) records aggregation
details and file checksums.
