"""Compare direct metric depth on a KITTI turn with supplied poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import cm, colors
from scipy.spatial import cKDTree

from figures.kitti_lidar_comparison.reconstruct import (
    plt, reconstruct_clip, summarize_distances, voxel_centroids,
)

OUT = Path(__file__).parent
MODELS = ("adapted_vitl", "metric3d")
LABELS = ("LiDAR reference", "Ours · adapted ViT-L", "Metric3D V2 · ViT-L")
CORNER_RADIUS = 24.0
ROUTE_RADIUS = 45.0
HEIGHT_INTERVAL = (-2.5, 5.0)
PLAN_HEIGHT_MAX = 1.5


def read_predictions(manifest, model):
    directory = Path(manifest["output_dir"]) / "predictions" / model
    meta = json.loads((directory / "metadata.json").read_text())
    signature = json.loads((directory / "input_manifest.json").read_text())
    if signature["samples"] != manifest["samples"] or signature["spec"] != manifest["models"][model]:
        raise ValueError(f"Cached {model} inputs differ from the frozen selection")
    if {row["id"] for row in meta["samples"]} != {row["id"] for row in manifest["samples"]}:
        raise ValueError(f"{model} did not predict every frame")
    arrays = {row["frame"]: np.load(directory / f'{row["id"]}.npy', allow_pickle=False)
              for row in manifest["samples"]}
    info = {
        "input_hw": meta["input_hw"], "preprocessing": meta["preprocessing"],
        "weights_sha256": signature["checkpoints"],
    }
    return arrays, info


def view_basis(azimuth, elevation):
    az, el = np.deg2rad([azimuth, elevation])
    horizontal = np.array([-np.sin(az), np.cos(az), 0])
    toward_viewer = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.stack([horizontal, np.cross(toward_viewer, horizontal), toward_viewer])


def within_radius(points, origins, radius):
    return cKDTree(np.atleast_2d(origins)[:, :2]).query(points[:, :2])[0] <= radius


def draw_view(ax, projected, heights, trajectory, extent, norm, cmap):
    order = np.argsort(projected[:, 2])
    ax.scatter(projected[order, 0], projected[order, 1], c=heights[order],
               s=1.3, cmap=cmap, norm=norm, alpha=.85, linewidths=0, rasterized=True)
    ax.plot(*trajectory.T, color="white", linewidth=3.0, zorder=5)
    ax.plot(*trajectory.T, color="#193e70", linewidth=1.55, zorder=6)
    ax.scatter(*trajectory[0], s=23, facecolors="#193e70",
               edgecolors="white", linewidths=.7, zorder=7)
    ax.annotate("", xy=trajectory[-1], xytext=trajectory[-3],
                arrowprops={"arrowstyle": "-|>", "color": "#193e70", "lw": 1.4}, zorder=7)
    x0, x1, y0, y1 = extent
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    ax.set_facecolor("#f1f4f6")
    for spine in ax.spines.values():
        spine.set_color("#bbc4ca")
    bar_x = x0 + .045 * (x1 - x0)
    bar_y = y0 + .055 * (y1 - y0)
    ax.plot([bar_x, bar_x + 10], [bar_y, bar_y], color="#18272f", linewidth=2, zorder=9)
    ax.text(bar_x + 5, bar_y + .014 * (y1 - y0), "10 m", ha="center", va="bottom",
            fontsize=8, color="#18272f", zorder=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})


def plot_turn(clouds, origins, selection, extended=False):
    route_center = origins.mean(axis=0)
    turn_side = np.sign(selection["yaw_change_degrees"])
    views = (
        ("Overhead · low surfaces", view_basis(0, 90), origins, ROUTE_RADIUS, route_center),
        ("Oblique · full turn", view_basis(135 * turn_side, 34), origins, ROUTE_RADIUS, route_center),
    )
    if not extended:
        bend = origins[selection["turn_center_sample"]]
        views += (("Low oblique · turn detail", view_basis(-120 * turn_side, 22), bend, CORNER_RADIUS, bend),)
    fig, axes = plt.subplots(len(views), 3, figsize=(13.3, 7.4 if extended else 12.1))
    fig.subplots_adjust(left=.08, right=.97, top=.86 if extended else .88,
                        bottom=.13 if extended else .10, wspace=.09,
                        hspace=.08 if extended else .15)
    norm = colors.Normalize(*HEIGHT_INTERVAL)
    cmap = "viridis"
    for row, (name, basis, centers, radius, center) in enumerate(views):
        selected = []
        for points in clouds:
            mask = within_radius(points, centers, radius)
            # The overhead row emphasizes the street and low objects. The
            # oblique rows show the full height range with the same color scale.
            if row == 0:
                mask &= points[:, 2] <= PLAN_HEIGHT_MAX
            selected.append(voxel_centroids(points[mask]))
        projected = [(points - center) @ basis.T for points in selected]
        route = ((origins - center) @ basis.T)[:, :2]
        # Share panel extents chosen using the reference and the supplied poses.
        reference_bounds = projected[0][:, :2]
        if not extended:
            reference_bounds = np.percentile(reference_bounds, [1, 99], axis=0)
        route_mask = within_radius(origins, centers, radius)
        bounds = np.vstack([reference_bounds, route[route_mask]])
        lo, hi = bounds.min(axis=0), bounds.max(axis=0)
        margin = .055 * np.max(hi - lo)
        extent = (lo[0] - margin, hi[0] + margin, lo[1] - margin, hi[1] + margin)
        for col, (coords, points) in enumerate(zip(projected, selected)):
            draw_view(axes[row, col], coords, points[:, 2], route, extent, norm, cmap)
            if row == 0:
                axes[row, col].set_title(LABELS[col], fontsize=13, fontweight="bold")
        axes[row, 0].text(-.055, .50, name, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="right", fontsize=11, fontweight="bold")
    direction = "left" if turn_side > 0 else "right"
    drive = selection["drive"].split("/")[-1].split("_")[-2]
    title = f"KITTI drive {drive} · {abs(selection['yaw_change_degrees']):.0f}° {direction} turn"
    fig.suptitle(title, fontsize=19, fontweight="bold", y=.973)
    subtitle = (f"{len(origins)} sampled frames · {selection['path_length_m']:.0f} m in "
                f"{selection['duration_seconds']:.1f} s · supplied GPS/IMU poses" if extended else
                f"{len(origins)} frames · every fifth frame · {selection['path_length_m']:.0f} m traveled · supplied GPS/IMU poses")
    fig.text(.525, .912 if extended else .934, subtitle, ha="center", fontsize=11, color="#354451")
    cax = fig.add_axes([.32, .073 if extended else .044, .39, .012])
    colorbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    colorbar.set_label("Height relative to the first IMU pose (m)", fontsize=9)
    basename = "turn_comparison_extended" if extended else "turn_comparison"
    fig.savefig(OUT / (basename + ".png"), dpi=180, facecolor="white")
    fig.savefig(OUT / (basename + ".pdf"), dpi=220, facecolor="white")
    plt.close(fig)


def main(extended=False):
    manifest = json.loads((OUT / ("extended_inputs.json" if extended else "inputs.json")).read_text())
    selection = manifest["selection"]
    frames = selection["frames"]
    if frames != [row["frame"] for row in manifest["samples"]] or np.any(np.diff(frames) != 5):
        raise ValueError("The turn must use the selected frames with a stride of five")
    positions = [(frame, frame) for frame in frames]
    reference, clouds, scores, sources = None, [], {}, {}
    for name in MODELS:
        predictions, sources[name] = read_predictions(manifest, name)
        ref, compared, dense, origins, gt, pred = reconstruct_clip(
            selection["drive"], positions, predictions, resize_depth=name == "metric3d")
        if reference is None:
            reference = ref
        else:
            np.testing.assert_array_equal(reference, ref)
        scores[name] = {"entire_clip": summarize_distances(ref, compared, gt, pred)}
        if not extended:
            corner = within_radius(ref, origins[selection["turn_center_sample"]], CORNER_RADIUS)
            scores[name]["turn_detail"] = summarize_distances(ref[corner], compared[corner], gt[corner], pred[corner])
        clouds.append(dense)
        print(name, json.dumps(scores[name]), flush=True)
    results = {
        "selection": selection, "models": sources, "metrics": scores,
        "protocol": "Direct metric depth and the same supplied GPS/IMU poses for all views. "
                    "LiDAR comparisons use the same visible LiDAR returns for both models. "
                    "No fitting to LiDAR or rescaling. The display maps use regular image-grid sampling.",
        "view_limits": (("Both perspectives show the full trajectory and a 45 m corridor around it. " if extended else
                         "45 m around the supplied trajectory, with a 24 m detail region centered "
                         "on the pose at the midpoint of the heading change. ") +
                        "Shared view limits are set by LiDAR and the poses. "
                        "Overhead views show low surfaces only, at or below 1.5 m relative to the first IMU pose."),
    }
    metrics_file = "extended_metrics.json" if extended else "metrics.json"
    (OUT / metrics_file).write_text(json.dumps(results, indent=2) + "\n")
    plot_turn([reference, *clouds], origins, selection, extended=extended)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Render full maps for the longer turn")
    main(parser.parse_args().extended)
