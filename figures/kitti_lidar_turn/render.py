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
CAMERA_RANGE_M = 35.0
DISTANCE_MAX_M = 2.0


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


def draw_view(ax, projected, values, trajectory, extent, norm, cmap, *, scale_bar=True):
    order = np.argsort(projected[:, 2])
    ax.scatter(projected[order, 0], projected[order, 1], c=values[order],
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
    if not scale_bar:
        return
    bar_x = x0 + .045 * (x1 - x0)
    bar_y = y0 + .055 * (y1 - y0)
    ax.plot([bar_x, bar_x + 10], [bar_y, bar_y], color="#18272f", linewidth=2, zorder=9)
    ax.text(bar_x + 5, bar_y + .014 * (y1 - y0), "10 m", ha="center", va="bottom",
            fontsize=8, color="#18272f", zorder=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})


def project_view(clouds, origins, basis, centers, radius, center, *, low_surfaces):
    selected = []
    for points in clouds:
        mask = within_radius(points, centers, radius)
        if low_surfaces:
            mask &= points[:, 2] <= PLAN_HEIGHT_MAX
        selected.append(voxel_centroids(points[mask]))
    projected = [(points - center) @ basis.T for points in selected]
    route = ((origins - center) @ basis.T)[:, :2]
    # Set shared panel extents using LiDAR and the supplied poses.
    route_mask = within_radius(origins, centers, radius)
    bounds = np.vstack([np.percentile(projected[0][:, :2], [1, 99], axis=0), route[route_mask]])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    margin = .055 * np.max(hi - lo)
    extent = (lo[0] - margin, hi[0] + margin, lo[1] - margin, hi[1] + margin)
    return selected, projected, route, extent


def plot_extended(clouds, origins):
    selected, projected, route, extent = project_view(
        clouds, origins, view_basis(0, 90), origins, ROUTE_RADIUS, origins.mean(axis=0),
        low_surfaces=True,
    )
    lidar_tree = cKDTree(clouds[0])
    height_norm, height_cmap = colors.Normalize(*HEIGHT_INTERVAL), "viridis"
    distance_norm = colors.Normalize(0, DISTANCE_MAX_M)
    distance_cmap = colors.ListedColormap(plt.get_cmap("magma")(np.linspace(.12, .92, 256)))
    styles = [(height_norm, height_cmap), (distance_norm, distance_cmap), (distance_norm, distance_cmap)]
    values = [selected[0][:, 2], *(lidar_tree.query(points)[0] for points in selected[1:])]

    panel_width, gap, bottom = 3.7, .09, .54
    x0, x1, y0, y1 = extent
    panel_height = panel_width * (y1 - y0) / (x1 - x0)
    width = 3 * panel_width + 2 * gap
    height = bottom + panel_height + .30
    fig = plt.figure(figsize=(width, height))
    for col, (coords, point_values, style) in enumerate(zip(projected, values, styles, strict=True)):
        left = col * (panel_width + gap)
        axis = fig.add_axes((left / width, bottom / height, panel_width / width, panel_height / height))
        draw_view(axis, coords, point_values, route, extent, *style, scale_bar=False)
        axis.set_title(LABELS[col], fontsize=12, fontweight="bold", pad=4)

    for left, length, norm, cmap, ticks, label, extension in (
        (.30, panel_width - .60, height_norm, height_cmap, [-2, 0, 2, 4, 5],
         "LiDAR height relative to first IMU pose (m)", "neither"),
        (panel_width + gap + .66, 2 * panel_width + gap - 1.32, distance_norm, distance_cmap,
         [0, .5, 1, 1.5, DISTANCE_MAX_M], "Distance to nearest LiDAR return (m)", "max"),
    ):
        cax = fig.add_axes((left / width, .34 / height, length / width, .075 / height))
        bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           orientation="horizontal", ticks=ticks, extend=extension)
        bar.ax.tick_params(labelsize=8, length=2.5, pad=2)
        bar.set_label(label, fontsize=9, labelpad=3)
    fig.savefig(OUT / "turn_comparison_extended.png", dpi=180, facecolor="white",
                bbox_inches="tight", pad_inches=.055)
    fig.savefig(OUT / "turn_comparison_extended.pdf", dpi=220, facecolor="white",
                bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def plot_turn(clouds, origins, selection):
    route_center = origins.mean(axis=0)
    turn_side = np.sign(selection["yaw_change_degrees"])
    bend = origins[selection["turn_center_sample"]]
    views = (
        ("Overhead · low surfaces", view_basis(0, 90), origins, ROUTE_RADIUS, route_center),
        ("Oblique · full turn", view_basis(135 * turn_side, 34), origins, ROUTE_RADIUS, route_center),
        ("Low oblique · turn detail", view_basis(-120 * turn_side, 22), bend, CORNER_RADIUS, bend),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13.3, 12.1))
    fig.subplots_adjust(left=.08, right=.97, top=.88, bottom=.10, wspace=.09, hspace=.15)
    norm = colors.Normalize(*HEIGHT_INTERVAL)
    cmap = "viridis"
    for row, (name, basis, centers, radius, center) in enumerate(views):
        selected, projected, route, extent = project_view(
            clouds, origins, basis, centers, radius, center, low_surfaces=(row == 0),
        )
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
    subtitle = f"{len(origins)} frames · every fifth frame · {selection['path_length_m']:.0f} m traveled · supplied GPS/IMU poses"
    fig.text(.525, .934, subtitle, ha="center", fontsize=11, color="#354451")
    cax = fig.add_axes([.32, .044, .39, .012])
    colorbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    colorbar.set_label("Height relative to the first IMU pose (m)", fontsize=9)
    fig.savefig(OUT / "turn_comparison.png", dpi=180, facecolor="white")
    fig.savefig(OUT / "turn_comparison.pdf", dpi=220, facecolor="white")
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
            selection["drive"], positions, predictions, resize_depth=name == "metric3d",
            camera_range_m=CAMERA_RANGE_M if extended else None)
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
        "view_limits": (("The overhead views show the full trajectory within a 45 m corridor. " if extended else
                         "45 m around the supplied trajectory, with a 24 m detail region centered "
                         "on the pose at the midpoint of the heading change. ") +
                        "Shared view limits are set by LiDAR and the poses. "
                        "Overhead views show low surfaces only, at or below 1.5 m relative to the first IMU pose."),
    }
    if extended:
        results["map_display"] = {
            "per_frame_camera_range_m": CAMERA_RANGE_M,
            "range_filter": "Reject LiDAR and dense predicted points beyond the Euclidean range from each camera. "
                            "Paired errors retain the model predictions on every eligible LiDAR ray.",
            "reference_point_color": "Height relative to the first IMU pose in meters",
            "model_point_color": "3D distance to the nearest retained return in the full fused LiDAR cloud in meters",
            "distance_color_scale_m": [0, DISTANCE_MAX_M],
        }
    metrics_file = "extended_metrics.json" if extended else "metrics.json"
    (OUT / metrics_file).write_text(json.dumps(results, indent=2) + "\n")
    if extended:
        plot_extended([reference, *clouds], origins)
    else:
        plot_turn([reference, *clouds], origins, selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Render full maps for the longer turn")
    main(parser.parse_args().extended)
