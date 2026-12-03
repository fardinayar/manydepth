#!/usr/bin/env python3
"""Run the fixed-seed ViT-B head ablation sequentially on physical GPU 0 or 1.

Both configurations are checked with real initialization and a training
minibatch before any full training starts. A mismatch stops the queue. Status,
configuration manifests, initialization audits, and logs persist under outs.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

if __package__:
    from .config import TrainConfig, load_yaml_with_extends
else:
    from config import TrainConfig, load_yaml_with_extends

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"configs/ablations/vitb_head/plan.json"
OUT = ROOT/"outs/vitb_head_ablation"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def configuration(path):
    return TrainConfig.from_dict(load_yaml_with_extends(ROOT/path)[0])


def validate_plan():
    paths = json.loads(PLAN.read_text())["configs"]
    if len(paths) != 2:
        raise ValueError("Expected exactly one fixed-seed low-resolution pair")
    configs = [configuration(p) for p in paths]
    pairs = []
    for a, b in zip(configs[::2], configs[1::2]):
        x, y = a.to_dict(), b.to_dict()
        differences = {k for k in x if x[k] != y[k]}
        if differences != {"model_name", "use_cls_scale_shift"}:
            raise ValueError(f"Configuration mismatch: {sorted(differences)}")
        if not a.use_cls_scale_shift or b.use_cls_scale_shift:
            raise ValueError("Each with-head run must precede its without-head counterpart")
        for opt in [a, b]:
            if not opt.isolate_cls_head_rng or opt.train_cls_token is not True:
                raise ValueError("Shared initialization/CLS trainability controls must be enabled")
            if opt.dataloader_seed != 1 or opt.pytorch_random_seed != 1:
                raise ValueError("This plan uses exactly one fixed seed, 1")
            if opt.batch_size*opt.gradient_accumulation_steps != 12:
                raise ValueError("Effective batch size must remain 12")
            if opt.no_cuda or opt.depth_anything_encoder != "vitb":
                raise ValueError("Expected ViT-B CUDA training")
            if (opt.height, opt.width) != (182, 630):
                raise ValueError("Only the requested 182x630 low-resolution experiment is allowed")
        pairs.append({"with_head": a.model_name, "without_head": b.model_name,
                      "height": a.height, "width": a.width,
                      "only_config_differences": sorted(differences)})
    for relative in ["checkpoints/depth_anything_v2_vitb.pth", "checkpoints/pose_R18.pth",
                     "checkpoints/pose_encoder_R18.pth", "splits/eigen_zhou/train_files.txt",
                     "splits/eigen_zhou/val_files.txt"]:
        if not (ROOT/relative).is_file():
            raise FileNotFoundError(relative)
    return paths, configs, pairs


def gpu_selection(index):
    if index not in [0, 1]:
        raise ValueError("Only physical GPUs 0 and 1 are permitted; GPU 2 is excluded")
    command = ["nvidia-smi", "--id=0,1",
               "--query-gpu=index,name,uuid,memory.total,memory.free", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    cards = {}
    for row in csv.reader(result.stdout.splitlines()):
        i, name, uuid, total, free = [x.strip() for x in row]
        cards[int(i)] = {"physical_index": int(i), "name": name, "uuid": uuid,
                         "total_mib": int(total), "free_mib": int(free)}
    if set(cards) != {0, 1}:
        raise ValueError("Could not verify both allowed physical GPUs")
    if (cards[0]["name"], cards[0]["total_mib"]) != (cards[1]["name"], cards[1]["total_mib"]):
        raise ValueError(f"GPUs 0 and 1 do not match; ask the user: {cards}")
    if cards[index]["free_mib"] < 20000:
        raise ValueError(f"Selected GPU {index} has less than 20 GiB free; ask the user")
    return cards, cards[index]


def sources_fingerprint(paths):
    files = list((ROOT/"manydepth").rglob("*.py"))
    files += list((ROOT/"configs/ablations/vitb_head").glob("*"))
    files += [ROOT/"configs/base.yaml", ROOT/"splits/eigen_zhou/train_files.txt",
              ROOT/"splits/eigen_zhou/val_files.txt"]
    digest = hashlib.sha256()
    for p in sorted(set(files)):
        if p.is_file():
            digest.update(str(p.relative_to(ROOT)).encode())
            digest.update(p.read_bytes())
    return digest.hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def initialization_audit(trainer):
    import torch
    shared = {}
    parameters = {}
    named = {id(p): f"{name}.{key}" for name, model in trainer.models.items()
             for key, p in model.named_parameters()}
    for name, model in trainer.models.items():
        digest = hashlib.sha256()
        for key, value in sorted(model.state_dict().items()):
            if name == "depth" and key.startswith("cls_scale_shift."):
                continue
            digest.update(key.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        shared[name] = digest.hexdigest()
    for group in trainer.model_optimizer.param_groups:
        for p in group["params"]:
            name = named[id(p)]
            if name.startswith("depth.cls_scale_shift."):
                continue
            parameters[name] = {"requires_grad": p.requires_grad, "lr": group["lr"],
                                "shape": list(p.shape)}
    if trainer.train_loader.generator is None or trainer.val_loader.generator is None:
        raise ValueError("Data order is not isolated from model initialization")
    generator = trainer.train_loader.generator
    state = generator.get_state()
    order = list(trainer.train_loader.sampler)
    generator.set_state(state)
    return {"shared_model_sha256": shared, "shared_optimizer_parameters": parameters,
            "train_generator_sha256": tensor_hash(state),
            "first_epoch_sampler_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
            "first_sampler_indices": order[:24],
            "cpu_rng_sha256": tensor_hash(torch.get_rng_state()),
            "cuda_rng_sha256": tensor_hash(torch.cuda.get_rng_state(0))}


def check_matching(a, b, description):
    different = [k for k in a if a[k] != b.get(k)]
    if different:
        raise ValueError(f"{description} mismatch in {different}; training stopped, ask the user")


def train_child(path, prepare, physical_gpu, uuid):
    import gc
    import random
    import numpy as np
    import torch
    from trainer_mda import Trainer

    if physical_gpu not in [0, 1] or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("GPU mask does not match the permitted physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Exactly one permitted CUDA device must be visible")
    properties = torch.cuda.get_device_properties(0)
    actual_uuid = str(getattr(properties, "uuid", uuid))
    if actual_uuid not in {uuid, uuid.removeprefix("GPU-")}:
        raise ValueError(f"CUDA UUID mismatch: expected {uuid}, got {actual_uuid}")
    opt = configuration(path)
    seed = opt.pytorch_random_seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"GPU physical={physical_gpu}, logical=0, UUID={uuid}, model={opt.model_name}", flush=True)
    trainer = Trainer(opt)
    audit = initialization_audit(trainer)
    phase = "lowres" if opt.height == 182 else "highres"
    variant = "with_head" if opt.use_cls_scale_shift else "without_head"
    audit_path = OUT/"audits"/f"{phase}_{variant}.json"
    peer_path = OUT/"audits"/f"{phase}_{'without_head' if opt.use_cls_scale_shift else 'with_head'}.json"
    if audit_path.exists():
        check_matching(audit, json.loads(audit_path.read_text())["initialization"], "Repeat initialization")
    if peer_path.exists():
        check_matching(audit, json.loads(peer_path.read_text())["initialization"], "Paired initialization")
    record = {"config": path, "physical_gpu": physical_gpu, "gpu_uuid": uuid,
              "initialization": audit}
    if prepare:
        iterator = iter(trainer.train_loader)
        batch = next(iterator)
        batch_hash = {repr(k): tensor_hash(v) for k, v in batch.items()}
        record["first_batch_sha256"] = batch_hash
        if peer_path.exists():
            check_matching(batch_hash, json.loads(peer_path.read_text())["first_batch_sha256"], "Paired first training batch")
        outputs, losses, mono_losses = trainer.process_batch(batch, is_train=True)
        if not torch.isfinite(losses["loss"]):
            raise ValueError("Non-finite preflight training loss")
        losses["loss"].backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for m in trainer.models.values() for p in m.parameters()):
            raise ValueError("Non-finite preflight gradients")
        record.update({"first_batch_loss": float(losses["loss"].detach()),
                       "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
                       "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20})
        write_json(audit_path, record)
        print(f"PREFLIGHT PASS: {opt.model_name}, loss={record['first_batch_loss']:.6f}, "
              f"peak={record['gpu_peak_reserved_mib']:.0f} MiB", flush=True)
        if hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        if hasattr(trainer.val_iter, "_shutdown_workers"):
            trainer.val_iter._shutdown_workers()
        for writer in trainer.writers.values():
            writer.close()
        del outputs, losses, mono_losses, batch, iterator, trainer
        gc.collect()
        torch.cuda.empty_cache()
    else:
        if not audit_path.exists() or not peer_path.exists():
            raise ValueError("Both paired preflights must pass before training")
        print("INITIALIZATION MATCH: shared weights, trainability, RNG and sampler", flush=True)
        trainer.train()


def run_queue(gpu):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"logs").mkdir(exist_ok=True)
    lock = (OUT/"queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths, configs, pairs = validate_plan()
    cards, selected = gpu_selection(gpu)
    fingerprint = sources_fingerprint(paths)
    manifest = {"plan": str(PLAN.relative_to(ROOT)), "pairs": pairs,
                "gpu_cards": cards, "selected_gpu": selected,
                "source_sha256": fingerprint, "configs": {p: c.to_dict() for p, c in zip(paths, configs)}}
    manifest_path = OUT/"manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["source_sha256"] != fingerprint:
            raise ValueError("Experiment sources changed since the previous queue; ask the user")
    write_json(manifest_path, manifest)
    status = {"state": "preflight", "physical_gpu": gpu, "gpu_uuid": selected["uuid"],
              "queue_pid": os.getpid(), "total_runs": len(paths), "completed_runs": []}
    status_path = OUT/"status.json"
    if status_path.exists():
        previous_status = json.loads(status_path.read_text())
        status["completed_runs"] = previous_status.get("completed_runs", [])
        status["completed_boundary_evaluations"] = previous_status.get("completed_boundary_evaluations", [])
    else:
        status["completed_boundary_evaluations"] = []
    env = os.environ.copy()
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": selected["uuid"],
                "MPLCONFIGDIR": "/tmp/manydepth_matplotlib", "PYTHONUNBUFFERED": "1"})

    def invoke(path, prepare):
        if sources_fingerprint(paths) != fingerprint:
            raise ValueError("Experiment sources changed; ask the user before continuing")
        _, now = gpu_selection(gpu)
        if now["uuid"] != selected["uuid"]:
            raise ValueError("Selected GPU identity changed; ask the user")
        if shutil.disk_usage(ROOT).free < 15*2**30:
            raise ValueError("Less than 15 GiB disk space remains; ask the user")
        name = configuration(path).model_name
        status.update({"state": "preflight" if prepare else "training", "active_model": name,
                       "updated_at_unix": time.time()})
        write_json(status_path, status)
        log_path = OUT/"logs"/f"{name}.{'preflight' if prepare else 'train'}.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child-config", path,
                   "--gpu", str(gpu), "--gpu-uuid", selected["uuid"]]
        if prepare:
            command.append("--prepare")
        print(f"{status['state'].upper()}: {name}; log={log_path}", flush=True)
        with log_path.open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            status["child_pid"] = process.pid
            write_json(status_path, status)
            code = process.wait()
        if code:
            raise RuntimeError(f"{name} failed with exit {code}; inspect {log_path} and ask the user")

    try:
        for path in paths:
            invoke(path, prepare=True)
        for path, opt in zip(paths, configs):
            final = ROOT/opt.log_dir/opt.model_name/"models"/f"weights_{opt.num_epochs-1}"
            if opt.model_name not in status["completed_runs"]:
                if final.exists():
                    raise ValueError(f"Untracked existing final checkpoint at {final}; ask the user")
                invoke(path, prepare=False)
                if not all((final/f).is_file() for f in ["encoder.pth", "depth.pth", "training_state.pth"]):
                    raise ValueError(f"Missing final checkpoint for {opt.model_name}")
                status["completed_runs"].append(opt.model_name)
                write_json(status_path, status)
            if not opt.use_cls_scale_shift:
                phase = "lowres" if opt.height == 182 else "highres"
                if phase in status["completed_boundary_evaluations"]:
                    continue
                if sources_fingerprint(paths) != fingerprint:
                    raise ValueError("Experiment sources changed; ask the user before evaluating")
                gpu_selection(gpu)
                status.update({"state": "evaluating_boundaries", "active_model": phase})
                write_json(status_path, status)
                command = [sys.executable, "-u", str(ROOT/"manydepth/evaluate_vitb_ablation.py"),
                           "--phase", phase, "--gpu-uuid", selected["uuid"]]
                with (OUT/"logs"/f"{phase}_boundary_eval.log").open("a") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    status["child_pid"] = process.pid
                    write_json(status_path, status)
                    code = process.wait()
                if code:
                    raise RuntimeError(f"{phase} boundary evaluation failed; inspect the log and ask the user")
                status["completed_boundary_evaluations"].append(phase)
                write_json(status_path, status)
        status.update({"state": "complete", "active_model": None, "updated_at_unix": time.time()})
        write_json(status_path, status)
    except Exception as e:
        status.update({"state": "needs_input", "error": str(e), "updated_at_unix": time.time()})
        write_json(status_path, status)
        raise


def adopt_running_queue(gpu):
    """Preserve the active child and replace its controller after it finishes.

    The old controller detects the authorized plan/source change before starting
    its next child. It finishes the current run, records completion, and exits.
    This controller then continues the reduced plan without restarting training.
    """
    paths, configs, pairs = validate_plan()
    status_path = OUT/"status.json"
    manifest_path = OUT/"manifest.json"
    old_manifest = json.loads(manifest_path.read_text())
    old_status = json.loads(status_path.read_text())
    if old_status.get("physical_gpu") != gpu:
        raise ValueError("Running queue GPU differs; ask the user")
    for path, opt in zip(paths, configs):
        if old_manifest["configs"].get(path) != opt.to_dict():
            raise ValueError("Retained training settings changed; ask the user")
    old_pid = old_status["queue_pid"]
    if old_pid == os.getpid():
        raise ValueError("Cannot adopt this controller's own PID")
    request = {"request": "User requested low-resolution case only",
               "retained_configs": paths, "removed_models": [
                   "vitb_highres_with_head", "vitb_highres_without_head"],
               "previous_queue_pid": old_pid, "current_child_pid": old_status.get("child_pid"),
               "handoff_pid": os.getpid(), "requested_at_unix": time.time()}
    write_json(OUT/"lowres_only_request.json", request)
    old_status.update({"total_runs": 2, "scope": "lowres_only", "handoff_pid": os.getpid()})
    write_json(status_path, old_status)
    print(f"Preserving child {request['current_child_pid']}; waiting for controller {old_pid} to finish the active run", flush=True)
    while True:
        try:
            os.kill(old_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(5)
    status = json.loads(status_path.read_text())
    if status.get("state") != "needs_input" or "sources changed" not in status.get("error", "").lower():
        raise ValueError("Original queue did not stop for the expected scope change; inspect status and ask the user")
    if "vitb_lowres_with_head" not in status.get("completed_runs", []):
        raise ValueError("Active training did not complete successfully; ask the user")
    backup = OUT/"manifest.before_lowres_only.json"
    if not backup.exists():
        write_json(backup, old_manifest)
    manifest = dict(old_manifest)
    manifest.update({"pairs": pairs, "configs": {p: c.to_dict() for p, c in zip(paths, configs)},
                     "source_sha256": sources_fingerprint(paths), "authorized_scope_change": request})
    write_json(manifest_path, manifest)
    print("Active run completed. Continuing the authorized low-resolution-only queue.", flush=True)
    run_queue(gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=[0, 1], default=0)
    parser.add_argument("--child-config")
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--detach", action="store_true", help="Start the sequential queue in an isolated tmux session")
    parser.add_argument("--adopt-running", action="store_true", help="Finish the active run and continue the reduced low-resolution plan")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.validate_only:
        _, _, pairs = validate_plan()
        print(json.dumps(pairs, indent=2))
    elif args.detach:
        validate_plan()
        gpu_selection(args.gpu)
        session = "vitb_head_ablation_lowres" if args.adopt_running else "vitb_head_ablation"
        command = ["tmux", "-L", "codex_vitb_ablation", "-f", "/dev/null", "new-session",
                   "-d", "-s", session, "-c", str(ROOT), sys.executable, "-u",
                   str(Path(__file__).resolve()), "--gpu", str(args.gpu)]
        if args.adopt_running:
            command.append("--adopt-running")
        subprocess.run(command, check=True)
        print(f"Started tmux session {session}; status: {OUT/'status.json'}", flush=True)
    elif args.adopt_running:
        adopt_running_queue(args.gpu)
    elif args.child_config:
        _, selected = gpu_selection(args.gpu)
        if args.gpu_uuid != selected["uuid"]:
            raise ValueError("Requested UUID does not match the permitted physical GPU")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
        train_child(args.child_config, args.prepare, args.gpu, args.gpu_uuid)
    else:
        run_queue(args.gpu)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
