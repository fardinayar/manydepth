# ViT-B component ablations

The full model and the no-head comparison are complete. Their final checkpoints
are `outs/vitb_head_ablation/vitb_lowres_with_head/models/weights_4` and
`outs/vitb_head_ablation/vitb_lowres_without_head/models/weights_4`. Results are in
`outs/vitb_head_ablation/RESULTS.md`. These provide the common reference; they
are not repeated in the remaining queue.

All ViT-B component configs inherit `configs/base_vitb.yaml`, which matches the completed
full-model recipe except for output names. Every run uses ViT-B, 182 × 630,
effective batch size 12, and one fixed seed (1). Standard runs use five epochs;
the extended pose-from-scratch control uses ten epochs. Shared initialization
and independent seeded data loaders follow the head experiment's controls.
The original single-seed runs used physical GPU 0 or 1. The multi-seed follow-up
now uses physical GPU 2 under the user's updated instruction, with one training
process at a time.

## Main Table 2 high-resolution checkpoint

The main foundation-model table specifies 1246×378 (width×height) for both
adapted backbones. The original high-resolution ViT-B checkpoint has not been
located locally; the completed ViT-B ablations above use 182×630. The replacement
full-model run in `configs/ablations/vitb_table2/vitb_highres.yaml` is complete.
It matches the released Large model at 378×1246, with microbatch 2 and six
accumulation steps, effective batch 12, five epochs, LoRA rank/alpha 16, the
300 m depth cap, and encoder token learning-rate multiplier zero. All other
core loss and optimizer settings match the normalized saved Large config.
This avoids the 1000 m cap and trainable-token learning rate in the older
`configs_514/vitb.yaml`. All resolved differences are recorded in the new
suite's `comparison.json`; they include explicit seed/loader controls and
logging/evaluation settings. The complete local pretrained pose checkpoint
overwrites the scratch constructor state, avoiding an ImageNet fetch without
changing the loaded pose weights. The old Large seed is not recorded explicitly,
so this is a single-run main-table comparison rather than a paired three-seed
backbone ablation.

The run completed five epochs and 16,590 optimizer updates, and its final
652-image evaluation finished successfully. Direct AbsRel/RMSE are
**0.06123 / 2.74046**; median-scaled AbsRel/RMSE are **0.05279 / 2.65696**.
The fresh Large reference has direct AbsRel/RMSE **0.06228 / 2.77216** and
median-scaled AbsRel/RMSE **0.05447 / 2.67886**. The
[results table](VITB_ABLATION_RESULTS.md#main-table-2-high-resolution-backbones)
includes all seven metrics and the single-run comparison limits.
The numerical reports, completed-run manifest, actual saved config, preflight,
and checksums are bundled under `results/vitb_table2/`. The final checkpoint is
`outs/vitb_table2/vitb_table2_highres_seed1/models/weights_4`.

The shared queue waits for an empty GPU 2 and checks frozen source, config,
split, and initialization-checkpoint hashes before starting. Use:

```bash
bash ablation.sh --suite configs/ablations/vitb_table2/plan.json --detach
```

Status is `outs/vitb_table2/queue_status.json`. Outputs use the dedicated
`/ehsan/fardin/manydepth_runs/vitb_table2_20261206` storage directory through
that local symlink. Final evaluation saves direct and median-scaled errors for
the same 652 benchmark images. The paper training paragraph's 364×1260 value
is inconsistent with the original high-resolution configs and released Large
checkpoint, both of which specify 378×1246.

## Three-seed follow-up

The authorized follow-up reuses the completed seed-1 checkpoints and trains
seeds 2 and 3 for every retained experiment: 11 variants per additional seed,
22 new training runs. Low-data experiments remain on ViT-S and are excluded.
The same five-epoch budgets apply, except for the ten-epoch pose control.

Each YAML under `configs/ablations/vitb_multiseed/seed_2/` and `seed_3/` inherits
its original experiment config and changes only the model/output names and
training/data-loader seeds. All original configs were checked against the saved
seed-1 training configs. The source/config/split hashes and resolved recipes are
recorded in `configs/ablations/vitb_multiseed/plan.json` and copied to
`outs/vitb_multiseed/manifest.json`. A source or resolved-recipe mismatch stops
the queue before the next run.

Use the existing queue and training entry point:

```bash
bash ablation.sh --gpu 2 --suite configs/ablations/vitb_multiseed/plan.json --detach
```

The queue remains sequential and its current suite allowlist permits only GPU 2.
The user changed the GPU restriction on November 28. The three completed seed-2
training runs and its completed head boundary evaluation are retained. The
fourth run, which had just started on GPU 1, was interrupted and restarted from
its original seed on GPU 2. Its partial-run logs and the previous GPU policy are
archived under `outs/vitb_multiseed/interruptions/gpu1_to_gpu2_20261128/`.
Each run invokes `manydepth/train.py -c CONFIG`, preceded by the same entry
point's disposable optimizer-step check. Before starting full training, both
new head/no-head pairs are checked for identical common initial weights and
identical first augmented batches within each seed.

After both members of a seed's head pair finish, the existing boundary evaluator
runs with their config arguments and the cached frozen Large reference. It
uses the same depth-jump and normalized-Canny protocols as seed 1. No other
variant receives a new boundary score in this follow-up.

The new status is `outs/vitb_multiseed/queue_status.json`; logs and checkpoints
also live under that directory. Boundary reports are under
`outs/vitb_multiseed/boundary_metrics/seed_2/` and `seed_3/`. The original
seed-1 depth and edge results remain available at their existing paths.

The follow-up is complete: all 22 new training runs and both new boundary
evaluations finished. The main table now reports means and sample standard
deviations over seeds 1, 2, and 3; the historical seed-1 table is retained below
it. Individual depth metrics and paired head boundary gains are saved in
`outs/vitb_multiseed/results.json` and the CSV files beside it. Across-seed
standard deviations are reported separately from each seed's driving-sequence
bootstrap intervals. Depth-jump F1 improves in all three seeds; normalized-Canny
F1 improves in seeds 1 and 2 and decreases in seed 3.

## SSI normalization-window control

All three whole-image training runs and all three boundary comparisons are
complete. The [result table](VITB_ABLATION_RESULTS.md) now includes the global
SSI row and per-seed edge gains. Full numerical reports and the experiment
manifest are saved under `results/vitb_ssi_scope/`. Patch SSI has lower AbsRel
and RMSE than whole-image SSI in all three seeds, and both boundary definitions
favor patch SSI in all three seed means. At 3 px, the mean paired gains are
1.746 ± 0.519 pp for depth jumps and 1.691 ± 0.079 pp for Canny (sample SD across
seeds). The seed-1 Canny sequence-bootstrap interval includes zero.

The follow-up compares the original overlapping 32×32 SSI windows with one
182×630 window covering the full image, for seeds 1, 2, and 3. Only the three
whole-image models are new. The completed patch-SSI full models and no-SSI
models provide the two existing controls for each seed. The head, teacher,
LoRA rank 16, five-epoch budget, batch size 12, data order, optimizer, and all
other losses remain matched.

`consistency_patch_size` selects the window in the original `patch_ssi_loss`
formula. Both variants retain the same mean/variance normalization, epsilon,
variance threshold, 0.05 margin, gradient residual with coefficient 0.5, and
per-image reduction. The same SSI coefficient and GPS-linked schedule apply.
The existing `consistency_global_ssi` additive L1 option remains false. The
whole-image loss is not substituted with that different auxiliary loss.
The original local windows use stride 16 without padding; the rectangular
variant produces one window. The stored pre-change square-window fixture
checks both loss values and the complete prediction gradient exactly.

The plan is `configs/ablations/vitb_ssi_scope/plan.json`. Start it with:

```bash
bash ablation.sh --gpu 2 --suite configs/ablations/vitb_ssi_scope/plan.json --detach
```

GPU 2 is the only permitted GPU. The persistent queue waits for 20,000 MiB of
free GPU memory instead of starting an unmatched smaller batch. It uses a
10 GiB free-disk reserve, sized for three additional checkpoints and boundary
caches. Every new preflight must match the stored patch-control model hashes
and first-batch hashes before the normal training process starts.

New models are labeled `vitb_ssi_global_seed1`, `seed2`, and `seed3` under
`outs/vitb_ssi_scope/`. Boundary evaluations use the same cached Large reference
and score definitions, with the two models labeled `patch_ssi` and `global_ssi`;
both have the alignment head enabled. A positive reported
`patch_ssi_minus_global_ssi` difference favors patch-level SSI.
The queue automatically writes three-way depth means/sample standard
deviations and boundary gain summaries after all runs and evaluations finish.

Each suite freezes its source/config hashes. Historical suites retain their
original snapshots; use commit `83d807c` to rerun the prior suite under its
original implementation. The new SSI scope plan snapshots the generalized loss,
whose default 32×32 behavior passes the pre-change regression fixture.

## Component run list

The authoritative list is `configs/ablations/vitb/run_list.txt`:

1. No SSI consistency loss.
2. No reprojection high-loss pixel rejection.
3. Original G2S GPS loss and epoch schedule.
4. G2S ratio penalty with our mask, reduction, and schedule.
5. Fixed loss coefficients.
6. LoRA rank/alpha 32 for encoder and decoder.
7. Pose network trained from scratch, five epochs.
8. Pose network trained from scratch, ten epochs (2× budget).
9. LoRA rank/alpha 8 for encoder and decoder.

All nine listed component runs, including the ten-epoch pose and rank-8 controls,
are complete. The full model and head comparison are also complete. The current
depth-accuracy table is in [VITB_ABLATION_RESULTS.md](VITB_ABLATION_RESULTS.md).

The ten-epoch pose experiment starts from fresh initialization with seed 1,
using `configs/ablation_pose_from_scratch_2x.yaml`. It performs 33,170 optimizer
steps instead of 16,585, with the cosine LR schedule stretched across the full
ten epochs. Warmup remains 500 steps and the GPS curriculum still reaches full
weight after four epochs. Only the final checkpoint (`weights_9`) is saved and
evaluated. Retain the original five-epoch pose result so its matched-budget
comparison and the longer-budget comparison remain distinguishable.

The rank-8 config is `configs/ablation_lora_rank8.yaml`. Both encoder and decoder
use rank 8 and alpha 8, keeping alpha/rank equal to 1 as in ranks 16 and 32.
All other training settings follow the five-epoch full model.

On November 16 the user excluded the low-data table from the ViT-B migration.
That table keeps the existing ViT-S checkpoints in
`released/mdp_{1,5,10,20,50}pct/weights_4/`; its configs under
`configs/data_percent/` inherit the original ViT-S base. The four pending ViT-B
data runs were removed. The already-running 1% experiment finished as an extra
result, outside the requested table.

The existing data-subset recipe repeats the selected subset to the full 39,810
training examples per epoch, holding update count and the loss curriculum
constant.
Changing LoRA rank changes adapter parameter shapes and initialization.

## GPS comparison

Let `p` be a predicted translation magnitude and `g` the corresponding GPS
distance, with two directions per training image. All variants keep the same
depth model, head, pose initialization, optimizer, and other losses.

| Config | GPS residual and reduction | GPS coefficient |
|--------|----------------------------|-----------------|
| Selected recipe (`robust_log`) | Mean squared `log(p) - log(g)` over pairs with `g > 0.05`, without residual clipping | `0.5 * step_curriculum` |
| `ablation_gps_g2s_original.yaml` | Batch mean of the sum of both squared `(g/p - 1)` residuals, including stationary pairs | `exp(epoch - num_epochs + 1)` |
| `ablation_gps_ratio_matched.yaml` | Mean squared `(g/p - 1)` over the same moving pairs as ours | `0.5 * step_curriculum` |

The original comparator follows the supplied
[G2S implementation](https://github.com/NeurAI-Lab/G2S/blob/main/lossG2S.py),
including its directional sum and exponential weight. A `1e-5` denominator floor
is the only numerical safeguard added to that formulation. The original
coefficient replaces our GPS coefficient; they are not multiplied together.
SSI retains the full model's schedule in this comparison. The matched ratio
control separates the residual formulation from the changes in masking,
normalization, and weighting. Both the matched ratio residual and the selected
log residual are unbounded. The fixed-coefficient variant changes both SSI and
GPS weighting.

The three-seed study selects log loss with the 0.05 m motion gate and no
residual cap. Train the new recipe with
`python manydepth/train.py -c configs/vitb_log_low_motion.yaml`, or apply
`configs/gps_log_low_motion.yaml` after another complete config. Give new runs
distinct output names. The low-resolution recipe exactly matches the completed
`log_low_motion` runs apart from output paths.

Completed main-table, head, and other component-ablation checkpoints retain
their historical ±5 clipping, configs, scores, and manifests. They are not
evaluations of the newly selected recipe. The optional clipping code is kept
for reproduction, and unit tests retain its value/gradient checks alongside
the original G2S formula, exponential schedule, and stationary-pair behavior.
Optimizer gradient-norm clipping is a separate setting and stays enabled.
Effective GPS coefficients are logged as `g2s_coefficient`.

### Incremental GPS filtering study

The subsequent **one-seed ViT-S** clipping check is defined in
`configs/ablations/vits_gps_clipping/plan.json`. It uses two new matched runs
at 182×630, batch size 12, and five epochs, retaining low-motion filtering in
both. The only training difference is `gps_log_residual_clip: null` versus
`5.0`. The existing `ablation.sh` queue accepts ViT-S only when explicitly
declared by the suite; its default remains ViT-B. The new suite permits GPUs
0/1, selects GPU 1, runs sequentially, and checks initialization and first-batch
hashes before training the clipped model. Follow progress in
`outs/vits_gps_clipping/queue_status.json`. Its final summary reports depth
metrics and the clipping-minus-no-clipping change; with one seed, sample SD is
unavailable. Both runs are complete: direct AbsRel is 0.07244 without clipping
and 0.07247 with clipping; direct RMSE is 3.30321 and 3.32145. AbsRel is
essentially unchanged on this seed, so the result does not support adding
clipping. Both preflights and their shared initialization/first-batch comparison
passed. Full reports are under `results/vits_gps_clipping/`; the selected recipe
remains unclipped GPS log loss with low-motion filtering.

The completed study starts with unclipped log loss, then adds the two GPS
components one at a time. It does not change the photometric high-loss pixel mask.
The six new models and all reused controls have been evaluated; numerical
results and preflight audits are bundled under `results/vitb_gps_incremental/`.

| Stage | `gps_filter_low_motion` | `gps_log_residual_clip` | Training |
|-------|-------------------------|-------------------------|----------|
| Log loss only | `false` | `null` | Three new runs |
| + Low-motion filtering | `true` | `null` | Three new runs |
| + GPS residual clipping | `true` | `5.0` | Reuse three completed full models |

Low-motion filtering retains pairs with GPS displacement strictly greater than
0.05 m. Without that filter, all pairs contribute, including stationary pairs;
both log arguments use the same `1e-5` floor. Clipping clamps log residuals to
[-5, 5] before squaring; it does not reject pairs. The trainer logs both the
low-motion fraction and the fraction of selected residuals exceeding magnitude
5, so an inactive clipping bound can be identified rather than presumed useful.

All rows use the same mean over selected directional pairs and
`0.5 * step_curriculum` coefficient. ViT-B, 182×630 resolution, the alignment
head, local 32×32 SSI, rank-16 LoRA, batch size 12, five epochs, pose
initialization, and seeds 1–3 remain matched. Within each seed, the new preflight
must reproduce the full model's initial weights and first augmented batch.

The completed matched ratio-L2 controls are compared with the **unclipped log
+ low-motion filtering** stage. Both therefore have the same moving-pair mask,
uncapped residual, reduction, and schedule; only `(g/p - 1)` versus
`log(p) - log(g)` changes. The original published G2S row remains a separate
reference because it also changes the schedule and reduction. The completed
results support log loss and low-motion filtering; adding clipping does not
improve mean AbsRel. See the [incremental result table](VITB_ABLATION_RESULTS.md#incremental-gps-loss-study)
and the paired per-seed changes in the result bundle.

The completed clipping-only follow-up is defined in
`configs/ablations/vitb_gps_clipping_only/`: `gps_filter_low_motion: false` and
`gps_log_residual_clip: 5.0`. It adds three five-epoch runs for seeds 1–3, reusing
all 12 completed control runs. Each new config differs from its log-only
control only in residual clipping and output paths, and from its full-model
control only in the motion gate and output paths. No trainer or loss code is
changed. Each preflight must reproduce the corresponding log-only model's
initial weights and first augmented batch. All three runs and matched preflight
comparisons passed. Clipping-only direct AbsRel is 0.06738 ± 0.00046 versus
0.06642 ± 0.00016 for low-motion-only. The latter has lower AbsRel in each seed;
the paired clipping-minus-gate increase is 0.00096 ± 0.00031. Full reports and
the completed-run manifest are saved under `results/vitb_gps_clipping_only/`.

```bash
bash ablation.sh --suite configs/ablations/vitb_gps_clipping_only/plan.json --detach
```

The user moved this follow-up from the occupied GPU 2 to GPU 0, permitting
GPUs 0 and 1. It selects GPU 0 and waits if less than 20,000 MiB is free. It keeps ViT-B,
182×630 inputs, microbatch/effective batch 12, rank-16 LoRA, local SSI, and the
photometric high-loss mask fixed. Status and outputs are under
`outs/vitb_gps_clipping_only/`, linked to the dedicated storage directory
`/ehsan/fardin/manydepth_runs/vitb_gps_clipping_only_20261207`. The final summary
reports all five conditions and paired seed differences for clipping-only
versus low-motion-only, clipping versus neither, and the gate added to clipping.

The six YAMLs and immutable source/config snapshot are under
`configs/ablations/vitb_gps_incremental/`. Start the existing queue with:

```bash
bash ablation.sh --suite configs/ablations/vitb_gps_incremental/plan_gpu0.json --detach
bash ablation.sh --suite configs/ablations/vitb_gps_incremental/plan_gpu2.json --detach
```

The user authorized concurrent execution on GPUs 0 and 2 after the first run
started. GPU 0 trains log-only seeds 2 and 3, then filtered-log seed 3. GPU 2
finishes log-only seed 1 and trains filtered-log seeds 1 and 2. Each worker
therefore has three disjoint assignments, and within each worker log-only
training precedes filtered-log training. This changes execution order only;
all training sources and resolved recipes remain identical.

The original GPU 2 queue stops after its active run. Its replacement worker
waits for that queue's GPU lock and skips the completed seed-1 checkpoint;
training is not restarted. Worker plans use separate tmux sessions and status
directories under `workers/gpu0/` and `workers/gpu2/`. The original manifest and
runner are archived under `execution_history/`. The GPU 2 worker aggregates
the canonical six-run plan only after the GPU 0 worker reports completion;
an incomplete or failed worker cannot produce a final combined result.

Each worker waits for 20,000 MiB free and keeps batch size fixed. Status, logs,
checkpoints, and the final summary live under
`outs/vitb_gps_incremental/`, linked on this machine to the dedicated directory
`/ehsan/fardin/manydepth_runs/vitb_gps_incremental_20261205`. Existing outputs are
preserved. Free disk space is checked on that output volume, with a 15 GiB
reserve. The final summary reports each row's depth mean/sample SD and paired
per-seed changes for the two filtering steps and the matched L2-to-log change.

## Running and inspecting

Use the existing training entry point with the selected config:

```bash
CUDA_VISIBLE_DEVICES=0 /data/fardin/miniconda3/envs/manydepth/bin/python \
  manydepth/train.py -c configs/ablation_gps_g2s_original.yaml
```

The existing queue script invokes this command for each config sequentially:

```bash
bash ablation.sh --validate-only
bash ablation.sh --gpu 0 --detach
```

The detached queue lives in tmux socket `codex_vitb_ablations`, session
`vitb_ablations`. It checks allowed GPU hardware and free memory, resolves each
config, and runs one disposable optimizer step through `train.py --preflight`
before starting a fresh training process. No separate trainer is created for a
variant. A failure or mismatch stops the queue instead of modifying the recipe.

Outputs are under `outs/vitb_ablations/`:

- `queue_status.json`: active config, process, physical GPU UUID, completed runs.
- `logs/MODEL.preflight.log` and `logs/MODEL.train.log`: captured output.
- `MODEL/preflight.json`: initial model/batch hashes and finite-step checks.
- `MODEL/models/weights_4/`: five-epoch checkpoint and ordinary trainer depth metrics.
- `vitb_pose_from_scratch_2x/models/weights_9/`: ten-epoch pose checkpoint and metrics.

Complete checkpoints with saved depth metrics are skipped on a queue restart.
A partial final checkpoint blocks automatic overwriting. The list is reread
between runs, allowing pending runs to be removed. Creating
`outs/vitb_ablations/stop_after_current` stops the queue before the next run;
remove that file before restarting.

Final evaluation uses the same Eigen benchmark protocol as the completed
reference, saving direct and median-scaled depth errors. Compare direct errors
to assess metric scale from GPS; median scaling can hide scale differences.
The existing boundary evaluator can compare final checkpoints against the same
cached Depth Anything V2 Large pseudo-reference. A single seed does not estimate
training-run variability.
