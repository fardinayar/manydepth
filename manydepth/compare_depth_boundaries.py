#!/usr/bin/env python3
"""Inspect frozen Depth Anything V2, full adaptation, and no-head adaptation.

Uses the same ViT-S input resolution and preprocessing for every model. Saves
raw network outputs so figures can be revised without repeating inference.
ROI coordinates are selected from RGB images, without inspecting predictions.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/manydepth_matplotlib")

import cv2
import numpy as np
from PIL import Image

from evaluate_depth_edges import image_path


SAMPLES = [0, 12, 110, 217, 244, 401, 434, 651]
MODELS = ["raw_da", "full", "no_head"]
LABELS = {"raw_da": "Raw Depth Anything V2", "full": "Adapted + head",
          "no_head": "Adapted without head"}
# (frame, name, left/top/right/bottom in original RGB pixels).
REGIONS = [
    (0, "wall_and_pole", (680, 60, 890, 250)),
    (12, "gate_and_pillar", (930, 60, 1170, 330)),
    (110, "cyclist", (210, 150, 400, 360)),
    (217, "parked_car", (690, 150, 890, 330)),
    (244, "car_and_distant_trunks", (540, 100, 795, 300)),
    (244, "near_tree_trunk", (900, 25, 1045, 320)),
    (401, "traffic_island_sign", (460, 130, 670, 300)),
    (434, "cyclist_and_rail", (740, 135, 900, 300)),
    (651, "car", (550, 140, 740, 290)),
    (651, "signs", (170, 70, 340, 230)),
]


def infer(output_dir, lines, data_path, refresh):
    import torch
    import networks
    from scripts.utils_scripts import setup_models, load_image
    from networks.depth_anything_v2.dinov2_layers import attention

    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    attention.XFORMERS_AVAILABLE = False
    meta = {"samples": SAMPLES, "height": 182, "width": 630,
            "encoder": "vits", "preprocessing": "PIL LANCZOS + ImageNet normalization",
            "models": {"raw_da": "checkpoints/depth_anything_v2_vits.pth",
                       "full": "released/mdp/weights_4", "no_head": "released/mdp_no_cls_scale_shift/weights_4"}}
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists() and not refresh:
        if json.loads(metadata_path.read_text()) != meta:
            raise ValueError("Cached prediction settings differ; use --refresh")
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    for name in MODELS:
        path = output_dir / f"{name}_raw_outputs.npz"
        if path.exists() and not refresh:
            print(f"Using cached {name}", flush=True)
            continue
        print(f"Inferring {name}", flush=True)
        if name == "raw_da":
            encoder, decoder = networks.get_da_encoder_decoder("vits", checkpoint_dir="checkpoints")
            encoder.eval()
            decoder.eval()
            h, w = meta["height"], meta["width"]
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                encoder, decoder, h, w = setup_models(meta["models"][name], "vits", 182, 630,
                                                     torch.device("cpu"))
            if (h, w) != (meta["height"], meta["width"]):
                raise ValueError("Comparison requires identical input dimensions")
        captured = {}
        hook = decoder.scratch.output_conv2.register_forward_hook(
            lambda _module, _inputs, out: captured.update(raw=out))
        predictions, outputs = [], []
        with torch.inference_mode():
            for i in SAMPLES:
                x = load_image(str(image_path(data_path, lines[i])), h, w)
                if name == "raw_da":
                    features = encoder.get_intermediate_layers(
                        x, encoder.intermediate_layer_idx, return_class_token=True)
                    out, _ = decoder(features, h//14, w//14)
                else:
                    out, _ = decoder(encoder(x))
                raw = captured.pop("raw")[0, 0].cpu().numpy().copy()
                predictions.append(raw)
                outputs.append(out[0, 0].cpu().numpy().copy())
                print(f"  frame {i}", flush=True)
        hook.remove()
        np.savez_compressed(path, raw=np.stack(predictions), output=np.stack(outputs), indices=SAMPLES)
        del encoder, decoder


def local_contrast(crop):
    lo, hi = np.percentile(crop, [2, 98])
    return np.clip((crop-lo) / max(float(hi-lo), 1e-8), 0, 1).astype(np.float32)


def render(output_dir, lines, data_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    maps, final_maps = {}, {}
    for name in MODELS:
        with np.load(output_dir / f"{name}_raw_outputs.npz") as data:
            for i, raw, output in zip(data["indices"], data["raw"], data["output"]):
                maps[name, int(i)] = raw
                final_maps[name, int(i)] = np.maximum(output, 0 if name == "raw_da" else 1/300)
    rgb = {i: np.asarray(Image.open(image_path(data_path, lines[i])).convert("RGB")) for i in SAMPLES}
    manifest = []
    all_crops, processed_crops = [], []
    for i, label, (left, top, right, bottom) in REGIONS:
        roi = np.s_[top:bottom, left:right]
        image = rgb[i]
        crops = {}
        gradients = {}
        for name in MODELS:
            disp = cv2.resize(maps[name, i], (image.shape[1], image.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
            crops[name] = local_contrast(disp[roi])
            gx = cv2.Sobel(crops[name], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(crops[name], cv2.CV_32F, 0, 1, ksize=3)
            gradients[name] = np.hypot(gx, gy)
        common_gradient_max = max(float(np.percentile(g, 99)) for g in gradients.values())
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), squeeze=False)
        for row in range(2):
            axes[row, 0].imshow(image[roi])
        for column, name in enumerate(MODELS, 1):
            axes[0, column].imshow(crops[name], cmap="magma", vmin=0, vmax=1,
                                   interpolation="nearest")
            axes[1, column].imshow(gradients[name], cmap="gray", vmin=0,
                                   vmax=common_gradient_max, interpolation="nearest")
            axes[0, column].set_title(LABELS[name], fontsize=10)
        axes[0, 0].set_title(f"RGB: frame {i}, {label.replace('_', ' ')}", fontsize=10)
        axes[1, 0].set_title("RGB reference; right: disparity gradients", fontsize=9)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Matched 182 × 630 input; each disparity crop contrast-normalized; shared gradient scale", fontsize=9)
        fig.tight_layout(pad=.5)
        destination = output_dir / f"{i:03d}_{label}.png"
        fig.savefig(destination, dpi=130)
        plt.close(fig)
        manifest.append({"frame": i, "object": label, "roi": [left, top, right, bottom],
                         "image": str(destination)})
        all_crops.append((i, label, image[roi], crops))
        processed_crops.append((i, label, image[roi], {
            name: local_contrast(cv2.resize(final_maps[name, i], (image.shape[1], image.shape[0]),
                                            interpolation=cv2.INTER_LINEAR)[roi])
            for name in MODELS}))
    # Split the contact sheets so the displayed figures remain legible.
    pages = [(str(page), all_crops[offset:offset+5])
             for page, offset in enumerate(range(0, len(all_crops), 5), 1)]
    pages.append(("key_examples", [r for r in all_crops if (r[0], r[1]) in {
        (0, "wall_and_pole"), (434, "cyclist_and_rail"), (651, "car")}]))
    pages.append(("key_examples_postprocessed", [r for r in processed_crops if (r[0], r[1]) in {
        (0, "wall_and_pole"), (434, "cyclist_and_rail"), (651, "car")}]))
    for page, selected in pages:
        fig, axes = plt.subplots(len(selected), 4, figsize=(12, 2.4*len(selected)), squeeze=False)
        for row, (i, label, image, crops) in enumerate(selected):
            axes[row, 0].imshow(image)
            axes[row, 0].set_ylabel(f"{i}: {label.replace('_', ' ')}", fontsize=9)
            for column, name in enumerate(MODELS, 1):
                axes[row, column].imshow(crops[name], cmap="magma", vmin=0, vmax=1,
                                         interpolation="nearest")
        for ax, title in zip(axes[0], ["RGB"]+[LABELS[n] for n in MODELS]):
            ax.set_title(title, fontsize=11)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout(pad=.5)
        fig.savefig(output_dir / f"object_comparison_{page}.jpg", dpi=120)
        plt.close(fig)
    (output_dir / "regions.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Saved {len(REGIONS)} object comparisons to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("figures/edge_ablation/raw_da_review"))
    parser.add_argument("--data-path", type=Path, default=Path("kitti_data"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lines = Path("splits/eigen_benchmark/test_files.txt").read_text().splitlines()
    infer(args.output, lines, args.data_path, args.refresh)
    render(args.output, lines, args.data_path)


if __name__ == "__main__":
    main()
