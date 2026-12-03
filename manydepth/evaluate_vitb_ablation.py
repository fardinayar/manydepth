#!/usr/bin/env python3
"""Score a finished matched ViT-B pair against frozen DA-Large boundaries."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/manydepth_matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np

from config import TrainConfig, load_yaml_with_extends
from evaluate_depth_edges import image_path, save_csv
from evaluate_teacher_boundary_f1 import NAMES, render, score_frame, summarize


def pair_configurations(root, phase, with_head=None, without_head=None):
    if bool(with_head) != bool(without_head):
        raise ValueError("Supply both head config arguments together")
    files = {"with_head": with_head, "without_head": without_head}
    configurations = {name: TrainConfig.from_dict(load_yaml_with_extends(
        root/(files[name] or f"configs/ablations/vitb_head/{phase}_{name}.yaml"))[0])
        for name in NAMES}
    first = configurations["with_head"].to_dict()
    second = configurations["without_head"].to_dict()
    allowed = {"model_name", "log_dir", "use_cls_scale_shift"}
    different = {k for k in first if first[k] != second[k]}
    if different-allowed:
        raise ValueError("Head pair configurations differ: "+", ".join(sorted(different-allowed)))
    if not first['use_cls_scale_shift'] or second['use_cls_scale_shift']:
        raise ValueError("Expected with-head and without-head configurations")
    return configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["lowres", "highres"], required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--with-head-config")
    parser.add_argument("--without-head-config")
    parser.add_argument("--output")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        raise ValueError("Evaluation must inherit the queue's single-GPU mask")
    import torch
    import networks
    from scripts.utils_scripts import load_image, setup_models

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one allowed CUDA GPU")
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    out = root/args.output if args.output else root/"outs/vitb_head_ablation"/"boundary_metrics"/args.phase
    (out/"predictions").mkdir(parents=True, exist_ok=True)
    (out/"predictions/.gitignore").write_text("*.npz\n")
    configurations = pair_configurations(root, args.phase, args.with_head_config, args.without_head_config)
    model_paths = {name: Path(c.log_dir)/c.model_name/"models"/f"weights_{c.num_epochs-1}"
                   for name, c in configurations.items()}
    h, w = configurations["with_head"].height, configurations["with_head"].width
    if (configurations["without_head"].height, configurations["without_head"].width) != (h, w):
        raise ValueError("Evaluation resolution mismatch")
    settings = {"phase": args.phase, "height": h, "width": w, "reference": "raw frozen DA V2-Large",
                "checkpoints": {n: str(p) for n, p in model_paths.items()},
                "protocol": "docs/LARGE_REFERENCE_BOUNDARY_F1.md", "gpu_uuid": args.gpu_uuid}
    settings_path = out/"settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Boundary evaluation settings changed")
    settings_path.write_text(json.dumps(settings, indent=2)+"\n")
    lines = Path("splits/eigen_benchmark/test_files.txt").read_text().splitlines()
    lidar = []
    for path in sorted(Path("splits/eigen_benchmark").glob("gt_depths_part*.npz")):
        with np.load(path, allow_pickle=True, encoding="latin1") as data:
            lidar.extend(data["data"])
    if len(lidar) != len(lines):
        raise ValueError("Test split and calibration depths differ in length")
    models = {}
    for name in NAMES:
        with contextlib.redirect_stdout(io.StringIO()):
            encoder, decoder, actual_h, actual_w = setup_models(
                str(model_paths[name]), "vitb", h, w, torch.device("cuda"))
        if (actual_h, actual_w) != (h, w):
            raise ValueError("Saved model resolution differs from the paired plan")
        models[name] = (encoder, decoder)
    teacher = None
    rows = []
    previous = Path("figures/edge_ablation/large_reference_f1/predictions")
    for i, line in enumerate(lines):
        path = out/"predictions"/f"{i:06d}.npz"
        if path.exists():
            with np.load(path) as data:
                predictions = {name: data[name] for name in ["large_raw"]+NAMES}
        else:
            image = load_image(str(image_path(Path("kitti_data"), line)), h, w).cuda()
            predictions = {}
            if args.phase == "lowres" and (previous/path.name).is_file():
                with np.load(previous/path.name) as data:
                    if data["large_raw"].shape == (h, w):
                        predictions["large_raw"] = data["large_raw"]
            with torch.inference_mode():
                if "large_raw" not in predictions:
                    if teacher is None:
                        from networks.depth_anything_v2.dpt import DepthAnythingV2
                        teacher = DepthAnythingV2(encoder="vitl", features=256,
                                                  out_channels=[256, 512, 1024, 1024])
                        teacher.load_state_dict(torch.load("checkpoints/depth_anything_v2_vitl.pth",
                                                           map_location="cpu", weights_only=True))
                        teacher.cuda().eval()
                    features = teacher.pretrained.get_intermediate_layers(
                        image, teacher.intermediate_layer_idx["vitl"], return_class_token=True)
                    prediction, _ = teacher.depth_head(features, h//14, w//14)
                    predictions["large_raw"] = prediction[0, 0].cpu().numpy().copy()
                for name in NAMES:
                    encoder, decoder = models[name]
                    prediction, _ = decoder(encoder(image))
                    predictions[name] = prediction[0, 0].cpu().numpy().copy()
            np.savez_compressed(path, **predictions)
        metrics, _ = score_frame(predictions, lidar[i])
        for name in NAMES:
            rows.append({"model": name, "index": i, "sequence": line.split()[0], **metrics[name]})
        if i % 25 == 0 or i == len(lines)-1:
            save_csv(out/"per_sample.csv", rows)
            print(f"{args.phase} boundary metrics: {i+1}/{len(lines)}", flush=True)
    summarize(rows, out, settings)
    render(out, lines, lidar, Path("kitti_data"), [0, 217, 434, 651])
    print(f"Finished boundary comparison: {out}", flush=True)


if __name__ == "__main__":
    main()
