#!/usr/bin/env python3
"""Paired, sparse-ground-truth boundary diagnostic for trained depth models.

Run from the repository root, using the manydepth Python environment. This is a
KITTI boundary proxy, not the dense, annotated iBims-1 depth-boundary benchmark.
No ground-truth hole filling or RGB edges are used as boundary labels.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/manydepth_matplotlib")

import cv2
import numpy as np


def boundary_pairs(depth, valid, ratio=1.25, min_jump=0.5):
    """Label discontinuities only when both adjacent depth samples are valid."""
    pairs, edges = [], []
    safe = np.maximum(depth, 1e-6)
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]),
                          (np.s_[:-1, :], np.s_[1:, :])):
        support = valid[first] & valid[second]
        relative = np.maximum(safe[first] / safe[second], safe[second] / safe[first])
        pairs.append(support)
        edges.append(support & (relative >= ratio)
                     & (np.abs(depth[first] - depth[second]) >= min_jump))
    return pairs, edges


def edge_pixels(edges, shape):
    """Mark both measured endpoints; do not invent an edge inside a LiDAR hole."""
    result = np.zeros(shape, bool)
    result[:, :-1] |= edges[0]
    result[:, 1:] |= edges[0]
    result[:-1, :] |= edges[1]
    result[1:, :] |= edges[1]
    return result


def distances(edges):
    if not edges.any():
        return np.full(edges.shape, np.inf, np.float32)
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2,
                                 cv2.DIST_MASK_PRECISE)


def boundary_scores(predicted, reference, tolerances):
    """Tolerant many-to-one boundary matching, restricted to observed pairs."""
    if not reference.any():
        return {f"{metric}_{r}px": np.nan for r in tolerances
                for metric in ("precision", "recall", "f1")}
    to_reference, to_prediction = distances(reference), distances(predicted)
    scores = {}
    for r in tolerances:
        precision = float((to_reference[predicted] <= r).mean()) if predicted.any() else 0.0
        recall = float((to_prediction[reference] <= r).mean())
        scores.update({f"precision_{r}px": precision, f"recall_{r}px": recall,
                       f"f1_{r}px": 2 * precision * recall / (precision + recall)
                       if precision + recall else 0.0})
    return scores


def affine_align(disparity, gt, valid):
    """Oracle inverse-depth alignment removes global calibration from shape."""
    x = disparity[valid].astype(np.float64)
    y = 1.0 / gt[valid].astype(np.float64)
    centered_x, centered_y = x - x.mean(), y - y.mean()
    variance = np.dot(centered_x, centered_x)
    if variance < 1e-20:
        raise ValueError("Constant prediction: inverse-depth affine fit is undefined")
    scale = np.dot(centered_x, centered_y) / variance
    if scale <= 0:
        raise ValueError("Non-positive affine scale: prediction has reversed depth ordering")
    shift = y.mean() - scale * x.mean()
    return (scale * disparity + shift).astype(np.float32), float(scale), float(shift)


def frame_metrics(raw, output, gt, args):
    if not np.isfinite(raw).all() or not np.isfinite(output).all():
        raise ValueError("Non-finite network output")
    shape = gt.shape
    raw = cv2.resize(raw, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    # Match the existing evaluator: positivity clamp BEFORE resizing/inversion.
    output = cv2.resize(np.maximum(output, 1 / args.max_depth),
                        (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    valid = np.isfinite(gt) & (gt > 1e-3) & (gt < 80)
    if args.split == "eigen":
        crop = np.zeros(shape, bool)
        h, w = shape
        crop[int(.40810811*h):int(.99189189*h),
             int(.03594771*w):int(.96405229*w)] = True
        valid &= crop
    pairs, gt_edges = boundary_pairs(gt, valid, args.ratio, args.min_jump)
    gt_edge_pixels = edge_pixels(gt_edges, shape)
    band = valid & (distances(gt_edge_pixels) <= args.band)
    interior = valid & ~band
    aligned, scale, shift = affine_align(raw, gt, valid)
    aligned_depth = 1 / np.maximum(aligned, 1 / 80)
    metric_depth = 1 / output
    median_depth = metric_depth * (np.median(gt[valid]) / np.median(metric_depth[valid]))
    metrics = {"valid_pixels": int(valid.sum()), "boundary_pixels": int(band.sum()),
               "gt_edge_pixels": int(gt_edge_pixels.sum()),
               "valid_pairs": int(sum(p.sum() for p in pairs)),
               "gt_edge_pairs": int(sum(e.sum() for e in gt_edges)),
               "affine_scale": scale, "affine_shift": shift}
    for mode, depth in (("metric", metric_depth), ("median", median_depth),
                        ("affine", aligned_depth)):
        error = np.abs(np.clip(depth, 1e-3, 80) - gt) / np.maximum(gt, 1e-3)
        for region, mask in (("all", valid), ("boundary", band), ("interior", interior)):
            metrics[f"{mode}_{region}_absrel"] = float(error[mask].mean()) if mask.any() else np.nan
    inverse_gt = np.zeros(shape, np.float32)
    inverse_gt[valid] = 1 / gt[valid]
    gradients_gt = (np.diff(inverse_gt, axis=1), np.diff(inverse_gt, axis=0))
    gradients_pred = (np.diff(aligned, axis=1), np.diff(aligned, axis=0))
    for region, masks in (("all", pairs), ("boundary", gt_edges)):
        numerator = sum(float(np.abs(p - g)[m].sum())
                        for p, g, m in zip(gradients_pred, gradients_gt, masks))
        denominator = sum(float(np.abs(g)[m].sum()) for g, m in zip(gradients_gt, masks))
        metrics[f"affine_{region}_gradient_rel"] = numerator / denominator if denominator else np.nan
    _, predicted_edges = boundary_pairs(aligned_depth, valid, args.ratio, args.min_jump)
    pred_edge_pixels = edge_pixels(predicted_edges, shape)
    metrics.update(boundary_scores(pred_edge_pixels, gt_edge_pixels, args.tolerances))
    visual = {"aligned": aligned, "gt_edges": gt_edge_pixels, "band": band,
              "error": np.abs(aligned_depth - gt) / np.maximum(gt, 1e-3)}
    return metrics, visual


def cluster_interval(values, groups, bootstrap=2000, seed=0):
    """Paired frame-mean delta, resampling whole driving sequences."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    good = np.isfinite(values)
    values, groups = values[good], groups[good]
    unique = np.unique(groups)
    if not len(values):
        return {"mean": None, "ci95": [None, None], "sequences": 0}
    sums = np.array([values[groups == g].sum() for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    draws = np.random.default_rng(seed).integers(len(unique), size=(bootstrap, len(unique)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"mean": float(values.mean()), "ci95": np.percentile(estimates, [2.5, 97.5]).tolist(),
            "sequences": len(unique), "frames": len(values)}


def image_path(root, line):
    folder, frame, side = line.split()
    camera = "image_02" if side in {"l", "2"} else "image_03"
    for extension in ("png", "jpg"):
        path = root / folder / camera / "data" / f"{int(frame):010d}.{extension}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing RGB image: {line}")


def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_figure(path, visuals, lines, data_path, names, crop=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    indices = sorted({i for _, i in visuals})
    fig, axes = plt.subplots(len(indices), 2 + 2 * len(names), squeeze=False,
                             figsize=(4 * (2 + 2 * len(names)), 1.65 * len(indices)))
    for row, i in enumerate(indices):
        rgb = np.asarray(Image.open(image_path(data_path, lines[i])).convert("RGB"))
        first = visuals[names[0], i]
        edges = first["gt_edges"]
        roi = np.s_[:, :]
        if crop:
            # Pick the most observed GT boundaries, without looking at either
            # model's predictions or errors. Keep the ROI common to every panel.
            density = cv2.boxFilter(edges.astype(np.float32), -1, (240, 120),
                                    normalize=False, borderType=cv2.BORDER_CONSTANT)
            y, x = np.unravel_index(density.argmax(), density.shape)
            top = max(0, min(int(y)-60, edges.shape[0]-120))
            left = max(0, min(int(x)-120, edges.shape[1]-240))
            roi = np.s_[top:top+120, left:left+240]
        axes[row, 0].imshow(rgb[roi])
        axes[row, 1].imshow(rgb[roi])
        overlay = np.zeros((*edges.shape, 4), np.float32)
        # Dilate for legibility in the figure only; scores use the original edges.
        display_edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        overlay[display_edges] = (0, 1, 1, 1)
        axes[row, 1].imshow(overlay[roi])
        common = np.concatenate([visuals[n, i]["aligned"].ravel() for n in names])
        lo, hi = np.percentile(common, [2, 98])
        for column, name in enumerate(names):
            v = visuals[name, i]
            axes[row, 2 + column].imshow(v["aligned"][roi], cmap="magma", vmin=lo, vmax=hi)
            errors = np.ma.masked_where(~v["band"], v["error"])
            axes[row, 2 + len(names) + column].imshow(errors[roi], cmap="inferno", vmin=0, vmax=.3)
        axes[row, 0].set_ylabel(f"Frame {i}")
    titles = ["RGB", "Observed GT jumps (cyan)"] + [f"{n}: aligned disparity" for n in names]
    titles += [f"{n}: boundary AbsRel (0–0.3)" for n in names]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=.4)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help=(
        "NAME=checkpoint_directory or NAME=pretrained:vits:182x630 (repeatable)"))
    parser.add_argument("--data-path", type=Path, default=Path("kitti_data"))
    parser.add_argument("--split", choices=["eigen_benchmark", "eigen"], default="eigen_benchmark")
    parser.add_argument("--output", type=Path, default=Path("figures/edge_ablation"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="Evenly spaced subset; 0 uses all frames")
    parser.add_argument("--ratio", type=float, default=1.25)
    parser.add_argument("--min-jump", type=float, default=.5, help="Minimum GT/predicted jump in meters")
    parser.add_argument("--band", type=int, default=3, help="Boundary band radius at native GT resolution")
    parser.add_argument("--tolerances", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--max-depth", type=float, default=300, help="Network disparity positivity floor")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--resume", action="store_true", help="Reuse per_sample.csv from the same settings")
    args = parser.parse_args()
    if args.ratio <= 1 or args.min_jump < 0 or args.band < 0 or min(args.tolerances) < 0:
        parser.error("ratio must exceed 1; jump, band, and tolerances must be non-negative")
    if args.max_samples < 0 or args.threads < 1 or args.bootstrap < 1 or args.max_depth <= 0:
        parser.error("Invalid sample count, thread count, bootstrap count, or maximum depth")
    models = [spec.split("=", 1) for spec in (args.model or [
        "full=released/mdp/weights_4", "no_head=released/mdp_no_cls_scale_shift/weights_4"])]
    if any(len(spec) != 2 for spec in models) or len({spec[0] for spec in models}) != len(models):
        parser.error("Each model must have a unique NAME=checkpoint_directory")

    import torch
    import networks
    from config import TrainConfig
    from scripts.utils_scripts import setup_models, load_image
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cpu":
        # The installed xFormers exposes CUDA operators only. Use DINO's native
        # attention fallback for this evaluator without changing the model source.
        from networks.depth_anything_v2.dinov2_layers import attention
        attention.XFORMERS_AVAILABLE = False
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(0)
    split_dir = Path("splits") / args.split
    lines = split_dir.joinpath("test_files.txt").read_text().splitlines()
    archives = [split_dir / "gt_depths.npz"]
    if not archives[0].is_file():
        archives = sorted(split_dir.glob("gt_depths_part*.npz"))
    if not archives:
        raise FileNotFoundError(f"No ground truth in {split_dir}")
    parts = []
    for archive in archives:
        with np.load(archive, allow_pickle=True, encoding="latin1") as data:
            parts.extend(data["data"])
    if len(parts) != len(lines):
        raise ValueError("Ground truth and split have different lengths")
    indices = np.arange(len(lines))
    if args.max_samples and args.max_samples < len(indices):
        indices = np.unique(np.linspace(0, len(lines)-1, args.max_samples).astype(int))
    paths = {int(i): image_path(args.data_path, lines[i]) for i in indices}
    args.output.mkdir(parents=True, exist_ok=True)
    # Validate the configuration before reusing any measurements. Paths to the
    # output directory and resume switch do not affect the scoring protocol.
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"resume", "output"}}
    settings_path = args.output / "settings.json"
    if args.resume and settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError("Cannot resume: evaluation settings differ from settings.json")
    elif args.resume:
        raise ValueError("Cannot resume without settings.json from the original run")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    visual_indices = set(indices[np.linspace(0, len(indices)-1, min(4, len(indices))).astype(int)])
    rows, visuals, invariance, reproduction = [], {}, {}, {}
    if args.resume and (args.output / "per_sample.csv").exists():
        with (args.output / "per_sample.csv").open() as f:
            for row in csv.DictReader(f):
                rows.append({k: v if k in {"model", "sequence"} else int(v) if k == "index" else float(v)
                             for k, v in row.items()})
    cached = {(r["model"], r["index"]): r for r in rows}
    checked_frames = {}
    inference_dimensions = {}
    for name, folder in models:
        print(f"Loading {name}: {folder}", flush=True)
        foundation = folder.startswith("pretrained:")
        if foundation:
            _, encoder_name, size = folder.split(":")
            h, w = map(int, size.split("x"))
            if min(h, w) <= 0 or h % 14 or w % 14:
                raise ValueError("Foundation input dimensions must be positive multiples of 14")
            encoder, decoder = networks.get_da_encoder_decoder(encoder_name, checkpoint_dir="checkpoints")
            encoder.to(device).eval()
            decoder.to(device).eval()
        else:
            saved_config = TrainConfig.from_saved_run_dir(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                encoder, decoder, h, w = setup_models(
                    folder, saved_config.depth_anything_encoder,
                    saved_config.height, saved_config.width, device)
        inference_dimensions[name] = [h, w]
        captured = {}
        hook = decoder.scratch.output_conv2.register_forward_hook(
            lambda _module, _inputs, output: captured.update(raw=output))
        max_affine_residual, max_saved_absrel_delta = 0., 0.
        checked_frames[name] = 0
        saved_path = Path(folder) / f"multi_{args.split}_metric_errors.npy"
        saved = np.load(saved_path) if saved_path.is_file() else None
        with torch.inference_mode():
            for step, i in enumerate(indices):
                if (name, int(i)) in cached and i not in visual_indices:
                    continue
                x = load_image(str(paths[int(i)]), h, w).to(device)
                if foundation:
                    features = encoder.get_intermediate_layers(
                        x, encoder.intermediate_layer_idx, return_class_token=True)
                    output, _ = decoder(features, h//14, w//14)
                else:
                    output, _ = decoder(encoder(x))
                raw = captured.pop("raw")[0, 0].cpu().numpy()
                output = output[0, 0].cpu().numpy()
                metrics, visual = frame_metrics(raw, output, parts[i], args)
                if foundation:
                    # Raw DA has arbitrary affine calibration. Its direct output
                    # is not metric depth; compare its oracle-aligned geometry.
                    metrics.update({k: np.nan for k in metrics if k.startswith("metric_")})
                row = {"model": name, "index": int(i), "sequence": lines[i].split()[0], **metrics}
                if (name, int(i)) not in cached:
                    rows.append(row)
                checked_frames[name] += 1
                # Check that the head is globally affine before any positivity clipping.
                raw_std = (raw - raw.mean()) / max(float(raw.std()), 1e-12)
                out_std = (output - output.mean()) / max(float(output.std()), 1e-12)
                max_affine_residual = max(max_affine_residual, float(np.abs(raw_std-out_std).max()))
                if saved is not None:
                    gt = parts[i]
                    pred = 1 / cv2.resize(np.maximum(output, 1/args.max_depth), (gt.shape[1], gt.shape[0]))
                    mask = gt > 0
                    if args.split == "eigen":
                        crop = np.zeros(gt.shape, bool)
                        gh, gw = gt.shape
                        crop[int(.40810811*gh):int(.99189189*gh), int(.03594771*gw):int(.96405229*gw)] = True
                        mask &= crop & (gt < 80)
                    error = float((np.abs(pred[mask].clip(1e-3, 80)-gt[mask])/gt[mask]).mean())
                    max_saved_absrel_delta = max(max_saved_absrel_delta, abs(error-float(saved[i, 0])))
                if i in visual_indices:
                    visuals[name, int(i)] = visual
                if step % 50 == 0 or step == len(indices)-1:
                    print(f"  {step+1}/{len(indices)} frames", flush=True)
                    save_csv(args.output / "per_sample.csv", rows)
        hook.remove()
        invariance[name] = max_affine_residual
        reproduction[name] = max_saved_absrel_delta if saved is not None else None
        del encoder, decoder
        save_csv(args.output / "per_sample.csv", rows)
    metric_names = [k for k in rows[0] if k not in {"model", "index", "sequence"}]
    summaries = []
    for name, _ in models:
        selected = [row for row in rows if row["model"] == name]
        summaries.append({"model": name, **{
            k: float(np.nanmean([row[k] for row in selected]))
            if any(np.isfinite(row[k]) for row in selected) else np.nan
            for k in metric_names}})
    save_csv(args.output / "summary.csv", summaries)
    paired = {}
    baseline = {r["index"]: r for r in rows if r["model"] == models[0][0]}
    for name, _ in models[1:]:
        selected = [r for r in rows if r["model"] == name]
        paired[f"{models[0][0]}_minus_{name}"] = {
            k: cluster_interval([baseline[r["index"]][k]-r[k] for r in selected],
                                [r["sequence"] for r in selected], args.bootstrap)
            for k in metric_names if k.endswith("absrel") or k.endswith("gradient_rel") or k.startswith("f1_")}
    report = {"protocol": "sparse valid-neighbor boundary proxy; not iBims DBE",
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "models": dict(models), "frames": len(indices),
              "max_standardized_raw_output_difference": invariance,
              "max_absrel_difference_from_saved_evaluation": reproduction,
              "reload_and_affine_checks_frames": checked_frames,
              "inference_dimensions": inference_dimensions,
              "paired_differences": paired}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    save_figure(args.output / "comparison.png", visuals, lines, args.data_path, [n for n, _ in models])
    save_figure(args.output / "boundary_crops.png", visuals, lines, args.data_path,
                [n for n, _ in models], crop=True)
    for summary in summaries:
        print(json.dumps({k: v for k, v in summary.items() if k == "model" or k.endswith("boundary_absrel")
                          or k.endswith("boundary_gradient_rel") or k.startswith("f1_")}), flush=True)
    print(f"Wrote results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
