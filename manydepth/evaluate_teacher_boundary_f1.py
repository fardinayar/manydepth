#!/usr/bin/env python3
"""Compare trained head/no-head boundary F1 against frozen DA V2-Large.

The primary metric reuses the sparse-KITTI diagnostic's jump rule and tolerant
boundary matching, with dense Large predictions replacing ground-truth geometry.
Sparse KITTI samples only fix Large's global inverse-depth scale and shift.
A secondary normalized-disparity Canny diagnostic uses no LiDAR calibration.
Predictions and measurements are cached so interrupted runs can resume.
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
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np
from PIL import Image
from skimage.feature import canny

if __package__:
    from .evaluate_depth_edges import (
        affine_align, boundary_pairs, boundary_scores, cluster_interval, edge_pixels,
        image_path, save_csv,
    )
else:
    from evaluate_depth_edges import (
        affine_align, boundary_pairs, boundary_scores, cluster_interval, edge_pixels,
        image_path, save_csv,
    )


NAMES = ["with_head", "without_head"]


def normalized_edges(disparity):
    """Fixed Canny settings on a positive-affine-invariant intensity range."""
    lo, hi = np.percentile(disparity, [2, 98])
    if hi-lo < 1e-12:
        return np.zeros(disparity.shape, bool)
    normalized = np.clip((disparity-lo)/(hi-lo), 0, 1).astype(np.float32)
    return canny(normalized, sigma=1., low_threshold=.1, high_threshold=.2)


def score_frame(predictions, lidar, tolerances=(1, 2, 3), names=None):
    """Return both models' metrics using exactly the same reference and masks."""
    names = NAMES if names is None else names
    h, w = lidar.shape
    resize = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
    teacher_raw = resize(predictions["large_raw"])
    # Match canonical DA inference: ReLU BEFORE resizing. Preserve teacher_raw
    # separately for the scale/shift-invariant secondary Canny comparison.
    teacher_positive = resize(np.maximum(predictions["large_raw"], 0))
    calibration_mask = np.isfinite(lidar) & (lidar > 1e-3) & (lidar < 80)
    inverse_reference, scale, shift = affine_align(teacher_positive, lidar, calibration_mask)
    valid = np.isfinite(inverse_reference) & (inverse_reference > 1/80) & (inverse_reference < 1e3)
    if valid.sum() < 100:
        raise ValueError("Too few valid pixels after reference calibration")
    reference_depth = 1/np.maximum(inverse_reference, 1e-6)
    _, reference_pairs = boundary_pairs(reference_depth, valid, ratio=1.25, min_jump=.5)
    reference_jump_edges = edge_pixels(reference_pairs, lidar.shape)
    reference_canny_edges = normalized_edges(teacher_raw)
    metrics, visuals = {}, {"jump_reference": reference_jump_edges,
                            "canny_reference": reference_canny_edges}
    for name in names:
        student = resize(predictions[name])
        aligned, student_scale, student_shift = affine_align(student, reference_depth, valid)
        depth = 1/np.maximum(aligned, 1/80)
        _, predicted_pairs = boundary_pairs(depth, valid, ratio=1.25, min_jump=.5)
        jump_edges = edge_pixels(predicted_pairs, lidar.shape)
        canny_edges = normalized_edges(student)
        row = {"reference_scale": scale, "reference_shift": shift,
               "reference_valid_pixels": int(valid.sum()),
               "reference_jump_edges": int(reference_jump_edges.sum()),
               "predicted_jump_edges": int(jump_edges.sum()),
               "reference_canny_edges": int(reference_canny_edges.sum()),
               "predicted_canny_edges": int(canny_edges.sum()),
               "student_scale": student_scale, "student_shift": student_shift}
        for protocol, predicted, reference in (
            ("jump", jump_edges, reference_jump_edges),
            ("canny", canny_edges, reference_canny_edges),
        ):
            row.update({f"{protocol}_{k}": v for k, v in
                        boundary_scores(predicted, reference, tolerances).items()})
            visuals[f"{protocol}_{name}"] = predicted
        metrics[name] = row
    return metrics, visuals


def summarize(rows, out, settings, names=None):
    names = NAMES if names is None else names
    metrics = [k for k in rows[0] if "_f1_" in k or "_precision_" in k or "_recall_" in k]
    summary = []
    for name in names:
        selected = [r for r in rows if r["model"] == name]
        row = {"model": name, "images": len(selected)}
        for k in metrics:
            values = np.array([r[k] for r in selected], float)
            row[k] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
        for protocol in ["jump", "canny"]:
            row[f"{protocol}_scored_images"] = sum(np.isfinite(r[f"{protocol}_f1_3px"]) for r in selected)
        summary.append(row)
    save_csv(out/"summary.csv", summary)
    by_name = {name: {r["index"]: r for r in rows if r["model"] == name} for name in names}
    indices = sorted(set(by_name[names[0]]) & set(by_name[names[1]]))
    paired = {k: cluster_interval(
        [by_name[names[0]][i][k]-by_name[names[1]][i][k] for i in indices],
        [by_name[names[0]][i]["sequence"] for i in indices], bootstrap=2000, seed=0)
        for k in metrics if "_f1_" in k}
    report = {"reference": "frozen Depth Anything V2-Large predictions (pseudo-ground truth)",
              "settings": settings, "paired_images": len(indices),
              "summary": [{k: int(v) if isinstance(v, np.integer) else v for k, v in r.items()}
                          for r in summary],
              f"{names[0]}_minus_{names[1]}": paired}
    (out/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    for row in summary:
        print(json.dumps({k: v for k, v in row.items() if k in {"model", "images"} or "f1_" in k}), flush=True)
    return report


def render(out, lines, lidar, data_path, indices, names=None, titles=None):
    names = NAMES if names is None else names
    titles = ["With head", "Without head"] if titles is None else titles
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 2.5*len(indices)), squeeze=False)
    for row, i in enumerate(indices):
        with np.load(out/"predictions"/f"{i:06d}.npz") as data:
            values = {k: data[k] for k in ["large_raw"]+list(names)}
        scores, visual = score_frame(values, lidar[i], names=names)
        reference = visual["jump_reference"]
        # Select a crop from reference boundaries, independently of either model.
        density = cv2.boxFilter(reference.astype(np.float32), -1, (320, 160),
                                normalize=False, borderType=cv2.BORDER_CONSTANT)
        y, x = np.unravel_index(density.argmax(), density.shape)
        top, left = max(0, min(int(y)-80, reference.shape[0]-160)), max(0, min(int(x)-160, reference.shape[1]-320))
        roi = np.s_[top:top+160, left:left+320]
        rgb = np.asarray(Image.open(image_path(data_path, lines[i])).convert("RGB"))
        axes[row, 0].imshow(rgb[roi])
        axes[row, 0].set_ylabel(f"Image {i}")
        for column, name in enumerate(names, 1):
            predicted = visual[f"jump_{name}"]
            overlay = np.zeros((*reference.shape, 4), np.float32)
            overlay[reference] = (0, 1, 1, 1)
            overlay[predicted] = (1, .45, 0, 1)
            overlay[reference & predicted] = (1, 1, 1, 1)
            axes[row, column].imshow(rgb[roi])
            axes[row, column].imshow(overlay[roi])
            axes[row, column].set_xlabel(f'Whole-image F1 @3px: {scores[name]["jump_f1_3px"]:.3f}')
    for ax, title in zip(axes[0], ["RGB crop"]+list(titles)):
        ax.set_title(title)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Jump boundaries: cyan = Large reference; orange = model; white = exact overlap", fontsize=10)
    fig.tight_layout(pad=.6)
    fig.savefig(out/"boundary_comparison.jpg", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/edge_ablation/large_reference_f1"))
    parser.add_argument("--data-path", type=Path, default=Path("kitti_data"))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Maximum new images per invocation; repeat to resume")
    args = parser.parse_args()
    if args.threads < 1 or min(args.max_samples, args.limit) < 0:
        parser.error("Invalid thread, sample, or limit count")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out/"predictions").mkdir(exist_ok=True)
    (out/"predictions"/".gitignore").write_text("*.npz\n")
    lines = Path("splits/eigen_benchmark/test_files.txt").read_text().splitlines()
    indices = np.arange(len(lines))
    if args.max_samples and args.max_samples < len(indices):
        indices = np.unique(np.linspace(0, len(lines)-1, args.max_samples).astype(int))
    checkpoints = {"large": "checkpoints/depth_anything_v2_vitl.pth",
                   "with_head": "released/mdp/weights_4", "without_head": "released/mdp_no_cls_scale_shift/weights_4"}
    settings = {"indices": indices.tolist(), "data_path": str(args.data_path),
                "input_height": 182, "input_width": 630, "threads": args.threads,
                "checkpoints": checkpoints, "reference_jump_ratio": 1.25,
                "reference_jump_meters": .5, "tolerances_native_pixels": [1, 2, 3],
                "reference_calibration": "positive inverse-depth least squares using sparse KITTI 0.001-80m",
                "primary_geometry": "dense calibrated Large predictions; positive Large depth below 80m",
                "student_alignment": "positive inverse-depth affine fit to dense Large reference",
                "secondary_edges": "Canny on pre-positivity disparity, 2-98 percentile normalization, sigma=1, thresholds=0.1/0.2"}
    settings_path = out/"settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Output directory contains different evaluation settings")
    settings_path.write_text(json.dumps(settings, indent=2)+"\n")
    rows = []
    if (out/"per_sample.csv").exists():
        with (out/"per_sample.csv").open() as f:
            rows = [{k: v if k in {"model", "sequence"} else int(v) if k == "index" else float(v)
                     for k, v in r.items()} for r in csv.DictReader(f)]
    measured = {(r["model"], r["index"]): r for r in rows}
    pending = [int(i) for i in indices if not all((n, int(i)) in measured for n in NAMES)]
    if args.limit:
        pending = pending[:args.limit]
    print(f"Already complete: {len(measured)//2}/{len(indices)}; this invocation: {len(pending)} new images", flush=True)

    parts = []
    for p in sorted(Path("splits/eigen_benchmark").glob("gt_depths_part*.npz")):
        with np.load(p, allow_pickle=True, encoding="latin1") as d:
            parts.extend(d["data"])
    if not parts:
        with np.load("splits/eigen_benchmark/gt_depths.npz", allow_pickle=True, encoding="latin1") as d:
            parts.extend(d["data"])
    if len(parts) != len(lines):
        raise ValueError("KITTI calibration depths and test split do not match")

    models = None
    if any(not (out/"predictions"/f"{i:06d}.npz").exists() for i in pending):
        import torch
        from networks.depth_anything_v2.dpt import DepthAnythingV2
        from networks.depth_anything_v2.dinov2_layers import attention
        from scripts.utils_scripts import setup_models

        attention.XFORMERS_AVAILABLE = False
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(0)
        large = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        large.load_state_dict(torch.load(checkpoints["large"], map_location="cpu", weights_only=True), strict=True)
        large.eval()
        models = {"large": large}
        with contextlib.redirect_stdout(io.StringIO()):
            for name in NAMES:
                encoder, decoder, h, w = setup_models(checkpoints[name], "vits", 182, 630, torch.device("cpu"))
                if (h, w) != (182, 630):
                    raise ValueError("Student input dimensions differ from matched teacher dimensions")
                models[name] = (encoder, decoder)
        from scripts.utils_scripts import load_image

    for step, i in enumerate(pending):
        cache = out/"predictions"/f"{i:06d}.npz"
        if cache.exists():
            with np.load(cache) as d:
                predictions = {k: d[k] for k in ["large_raw"]+NAMES}
        else:
            image = load_image(str(image_path(args.data_path, lines[i])), 182, 630)
            with torch.inference_mode():
                large = models["large"]
                features = large.pretrained.get_intermediate_layers(
                    image, large.intermediate_layer_idx["vitl"], return_class_token=True)
                large_raw, _ = large.depth_head(features, 13, 45)
                predictions = {"large_raw": large_raw[0, 0].numpy().copy()}
                for name in NAMES:
                    encoder, decoder = models[name]
                    output, _ = decoder(encoder(image))
                    predictions[name] = output[0, 0].numpy().copy()
            np.savez_compressed(cache, **predictions)
        if any(a.shape != (182, 630) or not np.isfinite(a).all() for a in predictions.values()):
            raise ValueError(f"Invalid cached prediction at image {i}")
        frame, _ = score_frame(predictions, parts[i])
        for name in NAMES:
            measured[name, i] = {"model": name, "index": i, "sequence": lines[i].split()[0], **frame[name]}
        if step % 10 == 0 or step == len(pending)-1:
            save_csv(out/"per_sample.csv", list(measured.values()))
            print(f"Complete: {len(measured)//2}/{len(indices)} (latest image {i})", flush=True)

    rows = list(measured.values())
    report = summarize(rows, out, settings)
    complete = report["paired_images"] == len(indices)
    if complete:
        selected = indices[np.linspace(0, len(indices)-1, min(4, len(indices))).astype(int)]
        render(out, lines, parts, args.data_path, selected)
    print(f"Evaluation {'complete' if complete else 'saved; repeat command to continue'}: {report['paired_images']}/{len(indices)} images", flush=True)


if __name__ == "__main__":
    main()
