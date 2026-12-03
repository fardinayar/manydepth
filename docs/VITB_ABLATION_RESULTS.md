# ViT-B ablation results

All 22 follow-up training runs and both new head/no-head boundary evaluations are complete.
Together with the existing seed-1 runs, this gives three seeds (1, 2, 3) for all 11 retained variants.
ViT-B, 182 x 630, effective batch size 12; 652 KITTI Eigen benchmark images per run.

## Three-seed depth results

Values are mean +/- sample standard deviation across the three training seeds (ddof=1).
Metrics are averaged over images within each run before averaging over training seeds.
Main metrics use predicted metric scale; MS denotes per-image ground-truth median scaling.

| Variant | Epochs | AbsRel ↓ | SqRel ↓ | RMSE ↓ | δ1 ↑ | MS AbsRel ↓ | MS RMSE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full model (ours; rank 16) | 5 | 0.0666 ± 0.0001 | 0.3126 ± 0.0016 | 3.091 ± 0.028 | 0.9560 ± 0.0012 | 0.0594 ± 0.0002 | 3.005 ± 0.020 |
| Without alignment head | 5 | 0.0672 ± 0.0001 | 0.3190 ± 0.0006 | 3.141 ± 0.020 | 0.9540 ± 0.0006 | 0.0600 ± 0.0001 | 3.054 ± 0.012 |
| Without SSI consistency | 5 | 0.0672 ± 0.0004 | 0.3164 ± 0.0051 | 3.117 ± 0.045 | 0.9546 ± 0.0017 | 0.0597 ± 0.0004 | 3.032 ± 0.037 |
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
