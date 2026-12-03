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
| Full model (`robust_log`) | Mean squared clipped `log(p) - log(g)` over pairs with `g > 0.05` | `0.5 * step_curriculum` |
| `ablation_gps_g2s_original.yaml` | Batch mean of the sum of both squared `(g/p - 1)` residuals, including stationary pairs | `exp(epoch - num_epochs + 1)` |
| `ablation_gps_ratio_matched.yaml` | Mean squared `(g/p - 1)` over the same moving pairs as ours | `0.5 * step_curriculum` |

The original comparator follows the supplied
[G2S implementation](https://github.com/NeurAI-Lab/G2S/blob/main/lossG2S.py),
including its directional sum and exponential weight. A `1e-5` denominator floor
is the only numerical safeguard added to that formulation. The original
coefficient replaces our GPS coefficient; they are not multiplied together.
SSI retains the full model's schedule in this comparison. The matched ratio
control separates the residual formulation from the changes in masking,
normalization, and weighting. Its ratio residual is unbounded, whereas our log
residual is clipped to [-5, 5]. The fixed-coefficient variant changes both SSI
and GPS weighting.

The completed full model keeps its previous GPS loss values and gradients.
Unit tests check that equivalence, the original formula, its exponential
schedule, and stationary/zero-motion behavior. Effective GPS coefficients are
logged as `g2s_coefficient`.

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
