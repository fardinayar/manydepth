#!/usr/bin/env python3
"""Score a finished matched ViT-B pair against frozen DA-Large boundaries."""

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

from config import TrainConfig, load_yaml_with_extends
from evaluate_depth_edges import image_path, save_csv
from evaluate_teacher_boundary_f1 import NAMES, render, score_frame, summarize


def summarize_suite(plan_path):
    """Aggregate completed paired configurations without pooling training seeds."""
    plan = json.loads(Path(plan_path).read_text())
    configurations = {**plan.get('reference_configs', {}), **plan['resolved_configs']}
    metrics = ['abs_rel', 'sq_rel', 'rmse', 'rmse_log', 'delta1', 'delta2', 'delta3']
    result = {'seeds': plan['total_seeds'], 'aggregation': 'Mean and sample SD across per-run image means (ddof=1)',
              'groups': {}, 'boundary_runs': [], 'boundary_summary': {}}
    if len(plan['total_seeds']) == 1:
        result['aggregation'] = 'Single training seed; per-run image means; training-seed sample SD unavailable'
    rows = []
    for name, paths in plan['summary_groups'].items():
        runs = []
        for path in paths:
            c = configurations[path]
            folder = Path(c['log_dir'])/c['model_name']/'models'/f"weights_{c['num_epochs']-1}"
            run = {'seed': c['pytorch_random_seed'], 'checkpoint': str(folder)}
            for mode, suffix in [('unscaled', 'metric_errors'), ('median_scaled', 'errors')]:
                values = np.load(folder/f'multi_eigen_benchmark_{suffix}.npy')
                if values.shape != (652, 7) or not np.isfinite(values).all():
                    raise ValueError(f'Incomplete evaluation at {folder}')
                run[mode] = dict(zip(metrics, map(float, values.mean(0))))
            runs.append(run)
        if [r['seed'] for r in runs] != plan['total_seeds']:
            raise ValueError('Summary groups must follow the complete paired seed order')
        group = {'runs': runs}
        row = {'variant': name, 'seeds': len(runs)}
        for mode in ('unscaled', 'median_scaled'):
            values = np.array([[r[mode][m] for m in metrics] for r in runs])
            std = list(map(float, values.std(0, ddof=1))) if len(runs) > 1 else [None]*len(metrics)
            group[mode] = {'mean': dict(zip(metrics, map(float, values.mean(0)))),
                           'sample_std': dict(zip(metrics, std))}
            for statistic in ('mean', 'sample_std'):
                row.update({f'{mode}_{m}_{statistic}': v for m, v in group[mode][statistic].items()})
        result['groups'][name] = group
        rows.append(row)
    for pair in plan.get('boundary_pairs', []):
        report = json.loads((Path(pair['output'])/'report.json').read_text())
        if report['paired_images'] != 652:
            raise ValueError('Incomplete boundary evaluation')
        result['boundary_runs'].append({'pair': pair['id'], 'differences': report['patch_ssi_minus_global_ssi']})
    if result['boundary_runs']:
        for metric in result['boundary_runs'][0]['differences']:
            values = np.array([r['differences'][metric]['mean'] for r in result['boundary_runs']])*100
            result['boundary_summary'][metric] = {'mean_gain_pp': float(values.mean()),
                                                   'sample_std_gain_pp': float(values.std(ddof=1)) if len(values) > 1 else None}
    component_rows = []
    for comparison in plan.get('component_comparisons', []):
        before = result['groups'][comparison['before']]['runs']
        after = result['groups'][comparison['after']]['runs']
        for mode in ('unscaled', 'median_scaled'):
            for metric in metrics:
                changes = np.array([b[mode][metric]-a[mode][metric] for a, b in zip(before, after)])
                component_rows.append({'component': comparison['component'], 'before': comparison['before'],
                                       'after': comparison['after'], 'mode': mode, 'metric': metric,
                                       'mean_change': float(changes.mean()),
                                       'sample_std_change': float(changes.std(ddof=1)) if len(changes) > 1 else None})
    if component_rows:
        result['component_changes'] = component_rows
        result['incremental_order'] = plan.get('incremental_order')
    out = Path(plan['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    (out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (out/'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    if component_rows:
        with (out/'component_changes.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(component_rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(component_rows)
    print(f'Finished {len(rows)}-way, {len(plan["total_seeds"])}-seed summary: {out}', flush=True)
    return result


def pair_configurations(root, phase, with_head=None, without_head=None, comparison="head"):
    if bool(with_head) != bool(without_head):
        raise ValueError("Supply both head config arguments together")
    names = NAMES if comparison == "head" else ["patch_ssi", "global_ssi"]
    if comparison not in {"head", "ssi_scope"}:
        raise ValueError("Unknown comparison: "+comparison)
    if comparison == "ssi_scope" and not with_head:
        raise ValueError("SSI scope comparison requires both explicit configs")
    files = dict(zip(names, (with_head, without_head)))
    configurations = {name: TrainConfig.from_dict(load_yaml_with_extends(
        root/(files[name] or f"configs/ablations/vitb_head/{phase}_{name}.yaml"))[0])
        for name in names}
    first = configurations[names[0]].to_dict()
    second = configurations[names[1]].to_dict()
    allowed = {"model_name", "log_dir", "use_cls_scale_shift" if comparison == "head" else "consistency_patch_size"}
    different = {k for k in first if first[k] != second[k]}
    if different-allowed:
        raise ValueError("Head pair configurations differ: "+", ".join(sorted(different-allowed)))
    if comparison == "head":
        if not first['use_cls_scale_shift'] or second['use_cls_scale_shift']:
            raise ValueError("Expected with-head and without-head configurations")
    else:
        if first['consistency_patch_size'] != [32, 32] or second['consistency_patch_size'] != [first['height'], first['width']]:
            raise ValueError("Expected local 32x32 SSI versus one full-image SSI window")
        if any(c['no_consistency_loss'] or c['consistency_global_ssi'] or not c['use_cls_scale_shift']
               for c in (first, second)):
            raise ValueError("SSI comparison must keep the head and use only the selected SSI window")
    return configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["lowres", "highres"])
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--summarize-suite")
    parser.add_argument("--first-config", "--with-head-config", dest="first_config")
    parser.add_argument("--second-config", "--without-head-config", dest="second_config")
    parser.add_argument("--comparison", choices=["head", "ssi_scope"], default="head")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.summarize_suite:
        summarize_suite(args.summarize_suite)
        return
    if args.phase is None or args.gpu_uuid is None:
        parser.error('Boundary evaluation requires --phase and --gpu-uuid')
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
    configurations = pair_configurations(root, args.phase, args.first_config, args.second_config, args.comparison)
    names = list(configurations)
    model_paths = {name: Path(c.log_dir)/c.model_name/"models"/f"weights_{c.num_epochs-1}"
                   for name, c in configurations.items()}
    h, w = configurations[names[0]].height, configurations[names[0]].width
    if (configurations[names[1]].height, configurations[names[1]].width) != (h, w):
        raise ValueError("Evaluation resolution mismatch")
    settings = {"phase": args.phase, "height": h, "width": w, "reference": "raw frozen DA V2-Large",
                "checkpoints": {n: str(p) for n, p in model_paths.items()},
                "protocol": "docs/LARGE_REFERENCE_BOUNDARY_F1.md", "gpu_uuid": args.gpu_uuid}
    if args.comparison != "head":
        settings['comparison'] = args.comparison
        settings['ssi_windows'] = {n: c.consistency_patch_size for n, c in configurations.items()}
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
    for name in names:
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
                predictions = {name: data[name] for name in ["large_raw"]+names}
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
                for name in names:
                    encoder, decoder = models[name]
                    prediction, _ = decoder(encoder(image))
                    predictions[name] = prediction[0, 0].cpu().numpy().copy()
            np.savez_compressed(path, **predictions)
        metrics, _ = score_frame(predictions, lidar[i], names=names)
        for name in names:
            rows.append({"model": name, "index": i, "sequence": line.split()[0], **metrics[name]})
        if i % 25 == 0 or i == len(lines)-1:
            save_csv(out/"per_sample.csv", rows)
            print(f"{args.phase} boundary metrics: {i+1}/{len(lines)}", flush=True)
    summarize(rows, out, settings, names=names)
    titles = ["Patch SSI (32x32)", "Whole-image SSI"] if args.comparison == "ssi_scope" else None
    render(out, lines, lidar, Path("kitti_data"), [0, 217, 434, 651], names=names, titles=titles)
    print(f"Finished boundary comparison: {out}", flush=True)


if __name__ == "__main__":
    main()
