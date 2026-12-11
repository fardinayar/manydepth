"""Build the five-method KITTI comparison from the archived 20-frame predictions."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import matplotlib.patheffects as effects
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
CACHE = ROOT / "figures/qualitative_7models_random20"
SPLIT = ROOT / "splits/eigen_benchmark"
FIGURE = ROOT / "paper_extracted/imgs/qualitative_depth_regions.pdf"
MODELS = {
    "prodepth": "ProDepth",
    "depth_anything": "Depth Anything V2\n(ViT-L)",
    "metric3d": "Metric3D V2",
    "ours_vitl": "Ours (ViT-L)",
    "ours": "Ours (ViT-B)",
}
RELATIVE = {"prodepth", "depth_anything"}
# All rectangles are native-image coordinates (x0, y0, x1, y1); the end is exclusive.
# The display crop includes the surrounding scene. The smaller rectangle provides the score.
SCENES = (
    (338, "Brick wall behind a parked car", (735, 91, 1223, 335), (879, 146, 1062, 167)),
    (446, "Foreground motorcycles", (748, 104, 1242, 351), (1105, 238, 1236, 293)),
    (474, "Shadowed building façade", (750, 57, 1238, 301), (924, 138, 1049, 193)),
    (83, "White van in a high-contrast street", (282, 84, 770, 328), (479, 161, 518, 188)),
)


def verified_bytes(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input fingerprint mismatch for {path}")


def affine_fit(disparity, ground_truth, calibration):
    source = disparity[calibration].astype(np.float64)
    target = 1 / ground_truth[calibration].astype(np.float64)
    centered = source - source.mean()
    scale = np.dot(centered, target - target.mean()) / np.dot(centered, centered)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid inverse-depth affine fit")
    return float(scale), float(target.mean() - scale * source.mean())


def depth_from_disparity(disparity):
    return 1 / np.maximum(disparity, 1 / 80)


def outlined_box(axis, region, crop):
    x0, y0, x1, y1 = region
    box = Rectangle((x0 - crop[0] - .5, y0 - crop[1] - .5), x1 - x0, y1 - y0,
                    fill=False, edgecolor="#50e1df", linewidth=.72)
    box.set_path_effects([effects.withStroke(linewidth=1.55, foreground="#122b32")])
    axis.add_patch(box)


def main():
    configuration = json.loads((CACHE / "config.json").read_text())
    samples = {sample["split_index"]: sample for sample in configuration["samples"]}
    splits = (SPLIT / "test_files.txt").read_text().splitlines()
    metadata = {model: {entry["id"]: entry for entry in json.loads(
        (CACHE / "predictions" / model / "metadata.json").read_text())["samples"]}
        for model in MODELS}
    ground_truth = []
    for part in sorted(SPLIT.glob("gt_depths_part*.npz")):
        with np.load(part, allow_pickle=True, encoding="latin1") as archive:
            ground_truth.extend(archive["data"])
    if len(ground_truth) != len(splits) or len(splits) != 652:
        raise ValueError("Unexpected KITTI Eigen benchmark size")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "font.size": 7, "text.color": "#161b22"})
    figure = plt.figure(figsize=(7.16, 4.0), facecolor="white")
    style = {"cmap": "magma_r", "norm": LogNorm(vmin=3, vmax=80)}
    left, panel_width, spacing = .014, .155, .008
    for i, label in enumerate(("RGB", *MODELS.values())):
        figure.text(left + i * (panel_width + spacing) + panel_width / 2, .965,
                    label, ha="center", va="center", linespacing=1.05, weight="bold", size=7.8)

    rows = []
    for j, (index, label, crop, region) in enumerate(SCENES):
        sample = samples[index]
        if sample["split_line"] != splits[index]:
            raise ValueError(f"Test split order mismatch for {index}")
        rgb_path = ROOT / sample["rgb"]
        verified_bytes(rgb_path, sample["rgb_sha256"])
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        gt = ground_truth[index]
        if gt.shape != rgb.shape[:2]:
            raise ValueError(f"RGB and LiDAR map sizes differ for {index}")
        x0, y0, x1, y1 = region
        cx0, cy0, cx1, cy1 = crop
        if not (0 <= cx0 <= x0 < x1 <= cx1 <= gt.shape[1] and
                0 <= cy0 <= y0 < y1 <= cy1 <= gt.shape[0]):
            raise ValueError(f"Invalid score region or display crop for {index}")
        in_crop = np.s_[cy0:cy1, cx0:cx1]
        valid = np.isfinite(gt) & (gt > 1e-3) & (gt < 80)
        calibration = valid.copy()
        calibration[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = False
        scoring = np.zeros_like(valid)
        scoring[y0:y1, x0:x1] = valid[y0:y1, x0:x1]
        actual = gt[scoring]
        figure_y = .735 - .215 * j
        figure.text(left, figure_y + .154, f"({chr(97 + j)})  {label}",
                    weight="bold", va="bottom", size=8)

        panels = [(rgb[in_crop], f"LiDAR {np.median(actual):.1f} m")]
        for model in MODELS:
            cached = CACHE / "predictions" / model / (sample["id"] + ".npy")
            verified_bytes(cached, metadata[model][sample["id"]]["prediction_sha256"])
            disparity = cv2.resize(np.load(cached, allow_pickle=False), gt.shape[::-1],
                                   interpolation=cv2.INTER_LINEAR)
            scale, shift = affine_fit(disparity, gt, calibration)
            aligned_depth = depth_from_disparity(scale * disparity + shift)
            fitted = model in RELATIVE
            shown = aligned_depth if fitted else depth_from_disparity(disparity)
            median = float(np.median(shown[scoring]))
            absrel_pct = float(100 * np.mean(np.abs(shown[scoring] - actual) / actual))
            aligned_absrel_pct = float(100 * np.mean(np.abs(aligned_depth[scoring] - actual) / actual))
            rows.append({"frame": index, "split_line": splits[index], "region": label,
                         "roi_xyxy": ",".join(map(str, region)), "crop_xyxy": ",".join(map(str, crop)),
                         "model": model, "depth_protocol": "affine_outside_roi" if fitted else "direct_metric",
                         "lidar_pixels": int(actual.size), "calibration_pixels": int(calibration.sum()),
                         "lidar_median_m": float(np.median(actual)), "predicted_median_m": median,
                         "absrel_percent": absrel_pct, "affine_absrel_percent": aligned_absrel_pct,
                         "affine_scale": scale, "affine_shift": shift})
            panels.append((shown[in_crop], f"{median:.1f} m  ·  {absrel_pct:.1f}%"))

        for i, (data, numbers) in enumerate(panels):
            panel_left = left + i * (panel_width + spacing)
            axis = figure.add_axes((panel_left, figure_y, panel_width, .145))
            axis.imshow(data, interpolation="nearest", **(style if i else {}))
            outlined_box(axis, region, crop)
            axis.set_axis_off()
            figure.text(panel_left + panel_width / 2, figure_y - .007, numbers,
                        ha="center", va="top", size=7.2)

    cax = figure.add_axes((.352, .042, .365, .012))
    mapper = ScalarMappable(**style)
    color = figure.colorbar(mapper, cax=cax, orientation="horizontal", ticks=(3, 5, 10, 20, 40, 80))
    color.minorticks_off()
    color.ax.set_xticklabels(("3", "5", "10", "20", "40", "80"))
    color.ax.tick_params(length=2, pad=1.5, labelsize=6.8)
    color.outline.set_visible(False)
    figure.text(.336, .048, "Depth (m)", ha="right", va="center", size=7.2)

    with (OUTPUT / "regional_depth.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=425)
    figure.savefig(OUTPUT / "preview.png", dpi=360)
    plt.close(figure)


if __name__ == "__main__":
    main()
