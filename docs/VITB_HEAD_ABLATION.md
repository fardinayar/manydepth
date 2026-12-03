This head comparison is complete; results are in
`outs/vitb_head_ablation/RESULTS.md`. The controller commands below document the
completed experiment. New component ablations use the existing `train.py -c
CONFIG` entry point and shared `ablation.sh` queue, as described in
[VITB_ABLATIONS.md](VITB_ABLATIONS.md).

The ViT-B ablation uses one fixed seed (1) and runs sequentially in this order:

1. 182 × 630, with head.
2. 182 × 630, without head.

Only the 182 × 630 case is retained, as requested. Each model trains on the full
Eigen Zhou split for five epochs. The resolved configurations differ only in the
run name and head flag. Both use batch size 12, depth cap 300, and token learning
rate multiplier 0.

Configs and the exact order are under `configs/ablations/vitb_head/`. The extra
seed repetitions were removed at the user's request. Both models explicitly
enable CLS-token trainability; low-resolution token parameters have zero learning
rate in both variants. The optional head construction preserves the CPU RNG so
it cannot shift shared decoder/LoRA initialization. Independent seeded training
and validation generators match data order and augmentation seeds. Legacy
configs retain their original behavior unless these controls are enabled.

The runner first checks every pair with actual model initialization and one real
training minibatch, including forward/backward and finite-gradient checks. It
verifies shared weight hashes, optimizer trainability/LRs, CPU/CUDA RNG states,
sampling order, and the first augmented minibatch. Both preflights must pass
before full training starts. Initial weights are checked again at training start.

Only physical GPU 0 or 1 is accepted. The runner verifies their card names and
memory sizes match, selects one physical UUID, and exposes exactly that UUID to
each child. GPU 2 is never exposed. GPU 1 became busy during setup, so the queue
is assigned to physical GPU 0. The process sees it as logical `cuda:0`.

Start the persistent queue from the repository root:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python -u \
  manydepth/run_vitb_head_ablation.py --gpu 0 --detach
```

It uses a separate tmux server/socket (`codex_vitb_ablation`) and session
`vitb_head_ablation`. It remains running after the shell/chat turn ends. Status,
logs, resolved configs, and initialization audits are under
`outs/vitb_head_ablation/`. A mismatch, changed source/config, insufficient space,
or failed process halts the queue with `state: needs_input` in `status.json`.
No other user's GPU processes are stopped. No fallback to GPU 2 is permitted.

The final model checkpoint is saved at epoch 4; TensorBoard records training and
validation traces every 100 optimizer updates. Final depth evaluation saves both
median-scaled and unscaled errors and predicted disparities on the improved
Eigen benchmark split. Complete local pose checkpoints are loaded directly,
without a redundant ImageNet weight download.

After each complete pair, the queue computes the same Large-reference depth-jump
and normalized-Canny boundary F1 protocols described in
[LARGE_REFERENCE_BOUNDARY_F1.md](LARGE_REFERENCE_BOUNDARY_F1.md). The low-resolution
comparison reuses the already cached frozen Large reference at 182 × 630. The
students and reference receive the same low resolution. High-resolution training
and evaluation are excluded.

Boundary metrics, paired sequence-bootstrap intervals, CSVs, predictions, and
overlays are written under `outs/vitb_head_ablation/boundary_metrics/lowres`.
There is one training seed; sequence-bootstrap intervals describe
test-set uncertainty rather than training-run variance.

Control tests:

```bash
/data/fardin/miniconda3/envs/manydepth/bin/python -m unittest \
  discover -s tests -p 'test_vitb_ablation_controls.py' -v
```

The scope was reduced while the first low-resolution model was training. Its
training process is preserved. A handoff controller waits for it to finish,
then continues with only the without-head model. The original controller's
source-change guard prevents it from starting any superseded queued work. The
authorized scope change and original manifest are recorded in the output folder.
