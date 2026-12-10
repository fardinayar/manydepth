"""Select a held-out 90-degree KITTI turn using only the supplied trajectory."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from figures.kitti_lidar_comparison.reconstruct import ROOT, SPLIT, camera_geometry, imu_pose

OUT = Path(__file__).parent
STRIDE = 5
COUNT = 25


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_windows(drive):
    directory = ROOT / drive
    kinds = ("image_02/data", "oxts/data", "velodyne_points/data")
    common = set.intersection(*[
        {int(p.stem) for p in (directory / kind).iterdir() if p.stem.isdecimal()}
        for kind in kinds
    ])
    frames = list(range(0, max(common) + 1, STRIDE))
    if len(frames) < COUNT:
        return []
    packets = np.full((len(frames), 6), np.nan)
    for i, frame in enumerate(frames):
        if frame in common:
            packet = directory / "oxts/data" / f"{frame:010d}.txt"
            packets[i] = np.fromstring(packet.read_text(), sep=" ")[:6]
    valid = np.isfinite(packets).all(axis=1)
    scale = np.cos(np.deg2rad(packets[valid][0, 0]))
    positions = np.full((len(frames), 2), np.nan)
    positions[valid] = [imu_pose(packet, scale)[:2, 3] for packet in packets[valid]]
    out = []
    for start in range(len(frames) - COUNT + 1):
        stop = start + COUNT
        if not valid[start:stop].all():
            continue
        yaw = np.rad2deg(np.unwrap(packets[start:stop, 5]))
        steps = np.diff(yaw)
        turn = float(yaw[-1] - yaw[0])
        path = positions[start:stop]
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        # Avoid a stationary heading change, multiple opposite turns, and
        # windows that show only the beginning or end of the turn.
        middle = int(np.argmin(np.abs(yaw - (yaw[0] + turn / 2))))
        if not (40 <= abs(turn) <= 115 and 25 <= length <= 115 and 6 <= middle <= 18):
            continue
        if abs(turn) < .75 * np.abs(steps).sum() or max(abs(yaw[4] - yaw[0]), abs(yaw[-1] - yaw[-5])) > 20:
            continue
        score = abs(abs(turn) - 90) + .6 * abs(middle - 12) + .03 * abs(length - 65)
        out.append((score, drive, frames[start:stop], turn, length, middle))
    return sorted(out)[:1]


def main():
    test = {line.split()[0] for line in SPLIT.read_text().splitlines()}
    train = {line.split()[0] for line in Path("splits/eigen_zhou/train_files.txt").read_text().splitlines()}
    if test & train:
        raise ValueError("A candidate drive overlaps the adaptation training set")
    with ThreadPoolExecutor(max_workers=20) as pool:
        candidates = sorted(candidate for hits in pool.map(candidate_windows, sorted(test))
                            for candidate in hits)
    if not candidates:
        raise ValueError("No eligible held-out turning clip")
    for score, drive, frames, turn, length, middle in candidates:
        print(f"{drive} {frames[0]}–{frames[-1]}: heading {turn:.1f}°, length {length:.1f} m, score {score:.2f}", flush=True)
    _, drive, frames, yaw, length, middle = candidates[0]
    timestamps = (ROOT / drive / "image_02/timestamps.txt").read_text().splitlines()
    start, end = [datetime.fromisoformat(timestamps[i]) for i in (frames[0], frames[-1])]
    selection = {
        "drive": drive, "frames": frames, "frame_interval": STRIDE,
        "duration_seconds": (end - start).total_seconds(),
        "yaw_change_degrees": yaw, "path_length_m": length, "turn_center_sample": middle,
        "selection": "Before inference, search eligible held-out drives for 25 images every fifth frame. "
                     "Among windows with 40–115° consistent heading change, 25–115 m travel, and "
                     "approach and exit segments, minimize deviation from a 90° turn near the window center.",
        "eligible_drives": len(candidates),
    }
    intrinsic, _, _ = camera_geometry(drive.split("/")[0])
    samples = []
    for idx in frames:
        rgb = ROOT / drive / "image_02" / "data" / f"{idx:010d}.png"
        samples.append({
            "id": f"frame_{idx:04d}", "frame": idx, "rgb": str(rgb),
            "rgb_sha256": hash_file(rgb), "fx": float(intrinsic[0, 0]),
        })
    source = Path("figures/kitti_lidar_comparison")
    adapted = json.loads((source / "adapted_vitl_inputs.json").read_text())["models"]
    metric3d = json.loads((source / "metric3d_inputs.json").read_text())["models"]
    manifest = {"selection": selection, "output_dir": "outs/kitti_lidar_turn",
                "samples": samples, "models": {**adapted, **metric3d}}
    (OUT / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
