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
