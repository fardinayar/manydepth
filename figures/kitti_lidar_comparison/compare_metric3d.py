"""Compare an adapted Depth Anything V2 backbone and Metric3D V2 on KITTI."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from reconstruct import (
    CACHE, SPLIT, eligible_clips, plt, reconstruct_clip, summarize_distances,
    voxel_centroids,
)

OUTPUT = Path(__file__).parent


def load_cached_model(model, lines, clips):
    manifest = json.loads((OUTPUT / f"{model}_inputs.json").read_text())
    cache = Path(manifest["output_dir"]) / "predictions" / model
    provenance = json.loads((cache / "input_manifest.json").read_text())
    metadata = json.loads((cache / "metadata.json").read_text())
    if provenance["samples"] != manifest["samples"] or provenance["spec"] != manifest["models"][model]:
        raise ValueError(f"{model} predictions do not match the clip manifest")
    expected = {i for clip in clips.values() for _, i in clip}
    arrays = {}
    for sample in manifest["samples"]:
        idx = sample["split_index"]
        if idx in arrays or sample["split_line"] != lines[idx]:
            raise ValueError(f"Invalid frame identifier in {model} cache")
        arrays[idx] = np.load(cache / f'{sample["id"]}.npy', allow_pickle=False)
    if set(arrays) != expected or {x["id"] for x in metadata["samples"]} != {
            x["id"] for x in manifest["samples"]}:
        raise ValueError(f"Incomplete {model} predictions")
    return arrays, provenance, metadata


def plot_comparison(panels, adapted_label, filename):
    colors = ("#176787", "#db6028", "#6248a0")
    titles = ("LiDAR reference", adapted_label, "Metric3D V2 ViT-L")
    fig, axes = plt.subplots(len(panels), 3, figsize=(13.6, 3.2 * len(panels)), layout="constrained")
    for row, (drive, reference, models, origins, medians) in enumerate(panels):
        for col, cloud in enumerate((reference, *models)):
            xy = voxel_centroids(cloud)[:, :2]
            ax = axes[row, col]
            ax.scatter(*xy.T, s=1.5, color=colors[col], alpha=.66, linewidths=0, rasterized=True)
            ax.plot(*origins[:, :2].T, "k.-", markersize=3, linewidth=.8, zorder=5)
            ax.set(xlim=(-5, 70), ylim=(-20, 20), aspect="equal")
            ax.set_axisbelow(True)
            ax.grid(alpha=.21, linewidth=.6)
            for spine in ax.spines.values():
                spine.set_color("#b8bec2")
            if col:
                ax.text(.98, .03, f"Paired median: {medians[col - 1]:.2f} m",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                        bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none"})
        date, name = drive.split("/")
        axes[row, 0].set_ylabel(f"{date} / {name.split('_')[-2]}\nLateral (m)")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontweight="bold", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Forward (m)")
    fig.suptitle("Held-out KITTI · fixed GPS/IMU poses · no rescaling or fitted registration", fontsize=14)
    fig.savefig(OUTPUT / f"{filename}.png", dpi=200)
    fig.savefig(OUTPUT / f"{filename}.pdf", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapted", choices=("vitb", "vitl"), default="vitb")
    args = parser.parse_args()
    lines = SPLIT.read_text().splitlines()
    clips = eligible_clips(lines)
    original = json.loads((OUTPUT / "metrics.json").read_text())
    if {c["drive"]: c["frames"] for c in original["clips"]} != {
            d: [f for f, _ in frames] for d, frames in clips.items()}:
        raise ValueError("Clip selection changed from the original comparison")
    metric3d, metric3d_source, metadata = load_cached_model("metric3d", lines, clips)
    adapted_name = f"adapted_{args.adapted}"
    if args.adapted == "vitb":
        adapted = np.load(CACHE, mmap_mode="r")
        adapted_info = {"input_hw": [378, 1246], "prediction": str(CACHE)}
        stem, adapted_label = "metric3d", "Adapted ViT-B"
    else:
        adapted, adapted_source, adapted_metadata = load_cached_model(adapted_name, lines, clips)
        adapted_info = {
            "input_hw": adapted_metadata["input_hw"],
            "preprocessing": adapted_metadata["preprocessing"],
            "checkpoint_sha256": adapted_source["checkpoints"],
            "base_checkpoint_sha256": adapted_source["base_checkpoint_sha256"],
            "saved_config_sha256": adapted_source["saved_config_sha256"],
        }
        stem, adapted_label = "vitl_metric3d", "Adapted ViT-L"
    models = (adapted_name, "metric3d_vitl")
    errors = {model: [] for model in models}
    rows, panels = [], []
    shown = {c["drive"] for c in original["clips"] if c["shown"]}
    for drive, frames in clips.items():
        dense_maps, medians = [], []
        for name, predictions in zip(models, (adapted, metric3d)):
            ref, paired, dense, origins, z, pred_z = reconstruct_clip(
                drive, frames, predictions, resize_depth=name == "metric3d_vitl")
            if name == adapted_name:
                reference = ref
            else:
                np.testing.assert_array_equal(ref, reference)
            metrics = summarize_distances(ref, paired, z, pred_z)
            errors[name].append(np.linalg.norm(paired - ref, axis=1))
            rows.append({"drive": drive, "model": name, **metrics})
            dense_maps.append(dense)
            medians.append(metrics["paired_median_m"])
        print(drive, medians, flush=True)
        if drive in shown:
            panels.append((drive, reference, dense_maps, origins, medians))
    summary = {}
    for name, values in errors.items():
        pooled = np.concatenate(values)
        per_clip = [row for row in rows if row["model"] == name]
        summary[name] = {
            "paired_returns": int(pooled.size),
            "pooled_paired_median_m": float(np.median(pooled)),
            "pooled_paired_p90_m": float(np.percentile(pooled, 90)),
            "pooled_paired_rmse_m": float(np.sqrt(np.mean(pooled ** 2))),
            "mean_clip_symmetric_nearest_neighbor_m": float(np.mean([
                row["symmetric_mean_nearest_neighbor_m"] for row in per_clip])),
        }
    for key in ("pooled_paired_median_m", "pooled_paired_p90_m"):
        if args.adapted == "vitb":
            np.testing.assert_allclose(summary[adapted_name][key], original[key], atol=1e-10)
        else:
            previous = json.loads((OUTPUT / "metric3d_comparison.json").read_text())
            np.testing.assert_allclose(
                summary["metric3d_vitl"][key], previous["summary"]["metric3d_vitl"][key], atol=1e-10)
    report = {
        "protocol": original["protocol"], "selection": original["selection"],
        "limitations": original["limitations"], "frames": sum(map(len, clips.values())),
        "metric3d": {"checkpoint_sha256": metric3d_source["checkpoints"], "input_hw": metadata["input_hw"],
                     "preprocessing": metadata["preprocessing"], "camera": metadata["camera"],
                     "postprocessing": "Bilinear resize of metric depth and the release's 300 m cap"},
        adapted_name: adapted_info,
        "summary": summary,
    }
    (OUTPUT / f"{stem}_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    with (OUTPUT / f"{stem}_per_clip.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot_comparison(panels, adapted_label, f"lidar_{stem}_comparison")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
