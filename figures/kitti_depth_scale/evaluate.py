"""Plot direct ViT-B depth divided by projected LiDAR depth along a KITTI drive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from figures.kitti_lidar_comparison.reconstruct import (
    ROOT, SPLIT, camera_geometry, imu_pose, points_for_frame,
)

DRIVE = "2011_10_03/2011_10_03_drive_0027_sync"
CHECKPOINT = Path("outs/vitb_table2/vitb_table2_highres_seed1/models/weights_4")
HEIGHT, WIDTH = 378, 1246
FRAME_STRIDE = 10


def evaluate(device_name, batch_size):
    import torch
    from manydepth.scripts.utils_scripts import load_image, setup_models

    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    test = {line.split()[0] for line in SPLIT.read_text().splitlines()}
    train = {line.split()[0] for line in Path("splits/eigen_zhou/train_files.txt").read_text().splitlines()}
    if DRIVE not in test or DRIVE in train:
        raise ValueError("Expected a held-out KITTI drive")
    directory = ROOT / DRIVE
    timestamps = [datetime.fromisoformat(t) for t in (directory / "image_02/timestamps.txt").read_text().splitlines()]
    frame_count = len(timestamps)
    frames = sorted(set(range(0, frame_count, FRAME_STRIDE)) | {frame_count - 1})
    intrinsic, camera_from_lidar, _ = camera_geometry(DRIVE.split("/")[0])
    device = torch.device(device_name)
    encoder, decoder, h, w = setup_models(str(CHECKPOINT), "vitb", HEIGHT, WIDTH, device)
    if (h, w) != (HEIGHT, WIDTH):
        raise ValueError(f"Unexpected checkpoint size {h}×{w}")

    def packet(frame):
        path = directory / "oxts/data" / f"{frame:010d}.txt"
        return np.fromstring(path.read_text(), sep=" ")[:6]

    def image(frame):
        path = directory / "image_02/data" / f"{frame:010d}.png"
        return load_image(str(path), HEIGHT, WIDTH)

    def ratios(item):
        frame, disparity = item
        _, _, _, lidar_z, predicted_z = points_for_frame(
            DRIVE, frame, disparity, intrinsic, camera_from_lidar,
        )
        if lidar_z.size < 100:
            raise ValueError(f"Too few projected returns at frame {frame}")
        quartiles = np.quantile(predicted_z / lidar_z, (.25, .5, .75))
        return frame, len(lidar_z), quartiles

    temp = OUTPUT / "per_frame.tmp"
    with ThreadPoolExecutor(max_workers=8) as pool:
        # Inference never sees the GPS/IMU poses. They provide the distance axis.
        packets = list(pool.map(packet, range(frame_count)))
        latitude_scale = np.cos(np.deg2rad(packets[0][0]))
        positions = np.array([imu_pose(p, latitude_scale)[:2, 3] for p in packets])
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
        with temp.open("w", newline="") as handle, torch.inference_mode():
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("frame", "elapsed_s", "distance_m", "paired_lidar_returns",
                             "ratio_q25", "ratio_median", "ratio_q75"))
            for start in range(0, len(frames), batch_size):
                batch = frames[start:start + batch_size]
                images = torch.cat(list(pool.map(image, batch))).to(device)
                prediction, _ = decoder(encoder(images))
                disparities = prediction[:, 0].float().clamp_min(1 / 300).cpu().numpy()
                for frame, count, quartiles in pool.map(ratios, zip(batch, disparities, strict=True)):
                    elapsed = (timestamps[frame] - timestamps[0]).total_seconds()
                    writer.writerow((frame, elapsed, distance[frame], count, *quartiles))
                handle.flush()
                if start == 0 or start % 80 == 0 or start + len(batch) == len(frames):
                    print(f"Scored {start + len(batch)}/{len(frames)} sampled frames", flush=True)
    temp.replace(OUTPUT / "per_frame.csv")


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    with (OUTPUT / "per_frame.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    distance, low, median, high = (np.array([float(r[k]) for r in rows]) for k in
                                   ("distance_m", "ratio_q25", "ratio_median", "ratio_q75"))
    duration = float(rows[-1]["elapsed_s"])
    minutes, seconds = divmod(round(duration), 60)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    fig.subplots_adjust(left=.10, right=.973, top=.75, bottom=.16)
    fig.text(.10, .935, "Predicted / LiDAR depth along a KITTI drive", weight="bold", fontsize=15)
    fig.text(.10, .87, f"ViT-B  •  KITTI {DRIVE.split('/')[0]} drive 0027  •  "
                      f"{distance[-1] / 1000:.2f} km in {minutes}:{seconds:02d}  •  {len(rows)} sampled frames",
             color="#485465", fontsize=9.2)
    band = ax.fill_between(distance / 1000, low, high, color="#69a5d8", alpha=.26,
                           linewidth=0, label="Middle 50% of point ratios")
    ref = ax.axhline(1, color="#464d55", linestyle="--", linewidth=1.2, label="Exact scale (1×)")
    line, = ax.plot(distance / 1000, median, color="#185d96", linewidth=1.35,
                    label="Median point ratio per frame")
    ax.legend(handles=[line, band, ref], loc="lower left", bbox_to_anchor=(-.012, 1.01),
              ncols=3, frameon=False, fontsize=8.8)
    ax.set(xlabel="Distance traveled (km)", ylabel="Predicted depth / LiDAR depth",
           xlim=(0, distance[-1] / 1000))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.grid(axis="y", alpha=.22, linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT / "depth_ratio.pdf")
    fig.savefig(OUTPUT / "depth_ratio.png", dpi=240)
    plt.close(fig)

    p05, p50, p95 = np.quantile(median, (.05, .5, .95))
    print(f"{len(rows)} frames, {distance[-1]:.1f} m, {duration:.1f} s")
    print(f"Frame median ratios (5th, 50th, 95th percentiles) {p05:.5f}, {p50:.5f}, {p95:.5f}")
    print(f"Fraction of frame medians within ±10% of 1×: {np.mean(np.abs(median - 1) <= .1):.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        evaluate(args.device, args.batch_size)
    plot()
