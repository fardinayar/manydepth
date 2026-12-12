"""Compare direct Table 2 ViT-B depth to raw KITTI LiDAR in a fixed-pose local map."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("kitti_data")
SPLIT = Path("splits/eigen_benchmark/test_files.txt")
CACHE = Path("outs/vitb_table2/vitb_table2_highres_seed1/models/weights_4/multi_eigen_benchmark_split.npy")
FRAMES_PER_CLIP = 6
MAX_FRAME_SPAN = 35
MIN_Z, MAX_Z = 2.0, 80.0
VOXEL_M = 0.20
DENSE_STRIDE = 6


def read_calibration(path):
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split(":", 1)
        try:
            result[key] = np.array([float(x) for x in value.split()])
        except ValueError:
            continue
    return result


def transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.reshape(3, 3)
    matrix[:3, 3] = translation
    return matrix


def apply_transform(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def camera_geometry(date):
    directory = ROOT / date
    camera = read_calibration(directory / "calib_cam_to_cam.txt")
    lidar = read_calibration(directory / "calib_velo_to_cam.txt")
    imu = read_calibration(directory / "calib_imu_to_velo.txt")
    projection = camera["P_rect_02"].reshape(3, 4)
    intrinsic = projection[:, :3]
    rectified = transform(camera["R_rect_00"], np.zeros(3))
    left = transform(np.eye(3), np.linalg.solve(intrinsic, projection[:, 3]))
    camera_from_lidar = left @ rectified @ transform(lidar["R"], lidar["T"])
    lidar_from_imu = transform(imu["R"], imu["T"])
    imu_from_lidar = np.linalg.inv(lidar_from_imu)
    return intrinsic, camera_from_lidar, imu_from_lidar


def imu_pose(packet, latitude_scale):
    lat, lon, alt, roll, pitch, yaw = packet[:6]
    sin_r, sin_p, sin_y = np.sin([roll, pitch, yaw])
    cos_r, cos_p, cos_y = np.cos([roll, pitch, yaw])
    rx = np.array([[1, 0, 0], [0, cos_r, -sin_r], [0, sin_r, cos_r]])
    ry = np.array([[cos_p, 0, sin_p], [0, 1, 0], [-sin_p, 0, cos_p]])
    rz = np.array([[cos_y, -sin_y, 0], [sin_y, cos_y, 0], [0, 0, 1]])
    radius = 6378137.0
    translation = np.array([
        radius * latitude_scale * np.deg2rad(lon),
        radius * latitude_scale * np.log(np.tan(np.pi / 4 + np.deg2rad(lat) / 2)),
        alt,
    ])
    return transform(rz @ ry @ rx, translation)


def eligible_clips(lines):
    sequences = defaultdict(list)
    for idx, line in enumerate(lines):
        drive, frame, camera = line.split()
        if camera in ("l", "2"):
            sequences[drive].append((int(frame), idx))
    clips = {}
    for drive, frames in sorted(sequences.items()):
        frames.sort()
        windows = []
        for start in range(len(frames) - FRAMES_PER_CLIP + 1):
            window = frames[start:start + FRAMES_PER_CLIP]
            if window[-1][0] - window[0][0] <= MAX_FRAME_SPAN:
                windows.append(window)
        if windows:
            clips[drive] = windows[len(windows) // 2]
    return clips


def unproject(pixels, z, intrinsic):
    homogeneous = np.column_stack([pixels, np.ones(len(pixels))])
    rays = homogeneous @ np.linalg.inv(intrinsic).T
    return rays * z[:, None]


def points_for_frame(drive, frame, disparity, intrinsic, camera_from_lidar, resize_depth=False, *,
                     camera_range_m=None):
    stem = f"{frame:010d}"
    directory = ROOT / drive
    with (directory / "image_02" / "data" / f"{stem}.png").open("rb") as image:
        header = image.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG for {drive} {frame}")
    w, h = np.frombuffer(header[16:24], dtype=">u4").astype(int)
    lidar = np.fromfile(directory / "velodyne_points" / "data" / f"{stem}.bin",
                        dtype="<f4").reshape(-1, 4)[:, :3]
    camera_xyz = apply_transform(camera_from_lidar, lidar)
    within = (camera_xyz[:, 2] >= MIN_Z) & (camera_xyz[:, 2] < MAX_Z)
    if camera_range_m is not None:
        within &= np.linalg.norm(camera_xyz, axis=1) <= camera_range_m
    camera_xyz, lidar = camera_xyz[within], lidar[within]
    projected = camera_xyz @ intrinsic.T
    uv = projected[:, :2] / projected[:, 2, None]
    visible = ((uv[:, 0] >= 0) & (uv[:, 0] < w - 1)
               & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
    camera_xyz, lidar, uv = camera_xyz[visible], lidar[visible], uv[visible]
    # Keep the closest return when two returns hit the same image pixel.
    pixel = np.floor(uv).astype(int)
    nearest_first = np.argsort(camera_xyz[:, 2], kind="stable")
    _, keep = np.unique((pixel[:, 1] * w + pixel[:, 0])[nearest_first], return_index=True)
    indices = nearest_first[keep]
    camera_xyz, lidar, uv = camera_xyz[indices], lidar[indices], uv[indices]
    # Metric3D's release upsamples metric depth. Our cached Table 2 scores
    # use the repository's disparity resize before inversion.
    native = np.reciprocal(disparity) if resize_depth else disparity
    prediction = cv2.resize(native, (w, h), interpolation=cv2.INTER_LINEAR)
    if resize_depth:
        np.minimum(prediction, 300.0, out=prediction)
    uv_float = uv.astype(np.float32)
    sampled = cv2.remap(prediction, uv_float[:, 0, None], uv_float[:, 1, None],
                        cv2.INTER_LINEAR).ravel()
    if not np.all(np.isfinite(sampled) & (sampled > 0)):
        raise ValueError(f"Invalid prediction for {drive} {frame}")
    # Use the LiDAR ray with the predicted camera Z at that pixel. This retains
    # common visibility and samples both maps at the same image locations.
    pred_z = sampled.astype(np.float64)
    if not resize_depth:
        pred_z = np.reciprocal(pred_z)
    reconstructed = unproject(uv, pred_z, intrinsic)
    # Separately build the display map from a regular image grid, with no
    # LiDAR sampling. The paired overlay still uses common camera rays.
    y, x = np.mgrid[:h:DENSE_STRIDE, :w:DENSE_STRIDE]
    dense_z = prediction[y, x].astype(np.float64)
    if not resize_depth:
        dense_z = np.reciprocal(dense_z)
    dense_mask = np.isfinite(dense_z) & (dense_z >= MIN_Z) & (dense_z < MAX_Z)
    dense_pixels = np.column_stack([x[dense_mask], y[dense_mask]])
    dense = unproject(dense_pixels, dense_z[dense_mask], intrinsic)
    if camera_range_m is not None:
        dense = dense[np.linalg.norm(dense, axis=1) <= camera_range_m]
    return lidar, reconstructed, dense, camera_xyz[:, 2], pred_z


def voxel_centroids(points):
    ids = np.floor(points / VOXEL_M).astype(np.int32)
    _, inverse, counts = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inverse, weights=points[:, dim]) for dim in range(3)])
    return sums / counts[:, None]


def summarize_distances(reference, estimate, gt_z, pred_z):
    errors = np.linalg.norm(estimate - reference, axis=1)
    reference_voxels = voxel_centroids(reference)
    estimate_voxels = voxel_centroids(estimate)
    a = cKDTree(reference_voxels).query(estimate_voxels)[0]
    b = cKDTree(estimate_voxels).query(reference_voxels)[0]
    return {
        "paired_returns": len(errors),
        "paired_median_m": float(np.median(errors)),
        "paired_p90_m": float(np.percentile(errors, 90)),
        "paired_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "symmetric_mean_nearest_neighbor_m": float((a.mean() + b.mean()) / 2),
        "camera_z_absrel": float(np.mean(np.abs(pred_z - gt_z) / gt_z)),
    }


def reconstruct_clip(drive, frames, predictions, resize_depth=False, *, camera_range_m=None):
    intrinsic, cam_from_lidar, imu_from_lidar = camera_geometry(drive.split("/")[0])
    imu_from_cam = imu_from_lidar @ np.linalg.inv(cam_from_lidar)
    directory = ROOT / drive / "oxts" / "data"
    packets = [np.loadtxt(directory / f"{frame:010d}.txt") for frame, _ in frames]
    latitude_scale = np.cos(np.deg2rad(packets[0][0]))
    poses = [imu_pose(packet, latitude_scale) for packet in packets]
    local_from_world = np.linalg.inv(poses[0])
    local_from_imu = [local_from_world @ pose for pose in poses]
    np.testing.assert_allclose(local_from_imu[0], np.eye(4), atol=1e-8)
    reference, estimate, dense_maps, gt_z, pred_z = [], [], [], [], []
    for (frame, idx), pose in zip(frames, local_from_imu):
        lidar, pred, dense, z, pred_depth = points_for_frame(
            drive, frame, predictions[idx], intrinsic, cam_from_lidar, resize_depth,
            camera_range_m=camera_range_m)
        # Validate the calibration chain: the same LiDAR point maps to the same
        # world point whether transformed through the camera or through LiDAR.
        posed_ref = apply_transform(pose @ imu_from_lidar, lidar)
        via_cam = apply_transform(pose @ imu_from_cam, apply_transform(cam_from_lidar, lidar))
        np.testing.assert_allclose(posed_ref, via_cam, atol=1e-8)
        reference.append(posed_ref)
        estimate.append(apply_transform(pose @ imu_from_cam, pred))
        dense_maps.append(apply_transform(pose @ imu_from_cam, dense))
        gt_z.append(z)
        pred_z.append(pred_depth)
    ref, est = np.concatenate(reference), np.concatenate(estimate)
    z, pred_depth = np.concatenate(gt_z), np.concatenate(pred_z)
    origins = np.stack([pose[:3, 3] for pose in local_from_imu])
    return ref, est, np.concatenate(dense_maps), origins, z, pred_depth


def plot_maps(clips, out):
    blue, orange = "#176787", "#db6028"
    fig, axes = plt.subplots(len(clips), 3, figsize=(13.6, 3.2 * len(clips)), layout="constrained")
    for row, (drive, ref, est, dense, origins, metrics) in enumerate(clips):
        reference, estimate = voxel_centroids(ref), voxel_centroids(est)
        dense = voxel_centroids(dense)
        axes[row, 0].scatter(*reference[:, :2].T, s=1.5, c=blue, alpha=.68, linewidths=0, rasterized=True)
        axes[row, 1].scatter(*dense[:, :2].T, s=1.5, c=orange, alpha=.68, linewidths=0, rasterized=True)
        axes[row, 2].scatter(*estimate[:, :2].T, s=2, c=orange, alpha=.39, linewidths=0, rasterized=True)
        axes[row, 2].scatter(*reference[:, :2].T, s=1.3, c=blue, alpha=.52, linewidths=0, rasterized=True)
        for ax in axes[row]:
            ax.plot(*origins[:, :2].T, "k.-", markersize=3, linewidth=.8, zorder=5)
            ax.set(xlim=(-5, 70), ylim=(-20, 20), aspect="equal")
            ax.set_axisbelow(True)
            ax.grid(alpha=.21, linewidth=.6)
            for spine in ax.spines.values():
                spine.set_color("#b8bec2")
        date, name = drive.split("/")
        number = name.split("_")[-2]
        axes[row, 0].set_ylabel(f"{date} / {number}\nLateral (m)")
        axes[row, 2].text(.98, .03, f"Paired median: {metrics['paired_median_m']:.2f} m",
                          transform=axes[row, 2].transAxes, ha="right", va="bottom", fontsize=9,
                          bbox={"facecolor": "white", "alpha": .92, "edgecolor": "none"})
    for ax, title in zip(axes[0], ("LiDAR reference", "Direct ViT-B reconstruction", "Overlay at common rays")):
        ax.set_title(title, fontweight="bold", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Forward (m)")
    fig.suptitle("Held-out KITTI · fixed GPS/IMU poses · no rescaling or fitted registration", fontsize=14)
    fig.savefig(out / "lidar_comparison.png", dpi=200)
    fig.savefig(out / "lidar_comparison.pdf", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    lines = SPLIT.read_text().splitlines()
    predictions = np.load(CACHE, mmap_mode="r")
    if predictions.shape != (len(lines), 378, 1246):
        raise ValueError(f"Unexpected prediction dimensions: {predictions.shape}")
    clips = eligible_clips(lines)
    if len(clips) < 3:
        raise ValueError("Too few eligible held-out clips")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    shown = set(np.linspace(0, len(clips) - 1, 3, dtype=int))
    results, plotted, total_errors = [], [], []
    for idx, (drive, frames) in enumerate(clips.items()):
        ref, est, dense, origins, z, pred_z = reconstruct_clip(drive, frames, predictions)
        metrics = summarize_distances(ref, est, z, pred_z)
        metrics.update(drive=drive, frames=[f for f, _ in frames], shown=idx in shown)
        results.append(metrics)
        total_errors.append(np.linalg.norm(est - ref, axis=1))
        if idx in shown:
            plotted.append((drive, ref, est, dense, origins, metrics))
        print(drive, metrics["frames"], metrics["paired_median_m"], flush=True)
    pooled = np.concatenate(total_errors)
    settings = {
        "prediction": str(CACHE), "split": str(SPLIT),
        "selection": "Middle eligible six-frame window per held-out left-camera drive; maximum span 35 frame IDs. Figure shows the first, middle, and last drives in sorted order.",
        "protocol": "Camera-visible nearest LiDAR return per image pixel; predicted Z sampled at the same ray. Same supplied GPS/IMU poses and camera, LiDAR, and IMU calibration for both maps. No pose estimation, fitted transform, or depth rescaling.",
        "lidar_camera_z_range_m": [MIN_Z, MAX_Z], "voxel_size_m": VOXEL_M,
        "dense_display_pixel_stride": DENSE_STRIDE,
        "limitations": "Visible LiDAR support only; dynamic objects are included. Six sampled frames per clip; this does not evaluate a pose estimator or full mapping pipeline.",
        "clips": results,
        "pooled_paired_median_m": float(np.median(pooled)),
        "pooled_paired_p90_m": float(np.percentile(pooled, 90)),
    }
    (out / "metrics.json").write_text(json.dumps(settings, indent=2) + "\n")
    with (out / "per_clip.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    plot_maps(plotted, out)


if __name__ == "__main__":
    main()
