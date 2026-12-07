# Copyright Niantic 2021. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the ManyDepth licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

import os
import subprocess
import sys
os.environ["MKL_NUM_THREADS"] = "1"  # noqa F402
os.environ["NUMEXPR_NUM_THREADS"] = "1"  # noqa F402
os.environ["OMP_NUM_THREADS"] = "1"  # noqa F402
os.environ.setdefault("MPLCONFIGDIR", "/tmp/manydepth_matplotlib")

import numpy as np
import time
import random
import math
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

import json

from utils import readlines, sec_to_hm_str
from layers import SSIM, BackprojectDepth, Project3D, transformation_from_parameters, \
    disp_to_depth, get_smooth_loss, gps_scale_loss, gps_scale_loss_weight
import loralib as lora

import datasets, networks
import matplotlib
matplotlib.use("Agg")  # headless backend for batch/PBS (avoids hang when no DISPLAY)
import matplotlib.pyplot as plt
from PIL import Image
from networks.replace_with_lora import (
    replace_linear_with_lora, replace_conv_with_loraconv, encoder_lora_target_substrings,
)
_DEPTH_COLORMAP = plt.get_cmap('plasma', 256)  # for plotting


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class Trainer:
    def __init__(self, options):
        self.opt = options

        self.log_path = os.path.join(self.opt.log_dir, self.opt.model_name)
        self.prediction_output_path = os.path.join("output_preds", self.opt.model_name)

        # checking height and width are multiples of 14
        assert self.opt.height % 14 == 0, "'height' must be a multiple of 14"
        assert self.opt.width % 14 == 0, "'width' must be a multiple of 14"

        self.models = {}
        self.parameters_to_train = []

        self.device = torch.device("cpu" if self.opt.no_cuda else "cuda")

        self.epoch = 0
        self.step = 0
        self.num_scales = len(self.opt.scales)
        self.num_input_frames = len(self.opt.frame_ids)
        self.num_pose_frames = 2
        
        # Gradient accumulation parameters
        self.gradient_accumulation_steps = self.opt.gradient_accumulation_steps
        self.effective_batch_size = self.opt.batch_size * self.gradient_accumulation_steps
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.effective_batch_size}")

        assert self.opt.frame_ids[0] == 0, "frame_ids must start with 0"
        assert len(self.opt.frame_ids) > 1, "frame_ids must have more than 1 frame specified"

        # check the frames we need the dataloader to load
        frames_to_load = self.opt.frame_ids.copy()

        print('Loading frames: {}'.format(frames_to_load))

        # MODEL SETUP
        self.models["encoder"] = networks.ManyDepthAnythingEncoder(
            encoder_name=self.opt.depth_anything_encoder,
            checkpoint_dir=self.opt.depth_anything_checkpoint_dir,
        )
        if not self.opt.no_lora:
            print("Using LoRA in the encoder on: {}".format(self.opt.lora_encoder_targets))
            self.models['encoder'] = replace_linear_with_lora(
                self.models["encoder"], r=self.opt.lora_encoder_rank, lora_alpha=self.opt.lora_encoder_alpha,
                lora_dropout=self.opt.lora_dropout,
                target_names=encoder_lora_target_substrings(self.opt.lora_encoder_targets),
            )
            lora.mark_only_lora_as_trainable(self.models['encoder'])
            activated_pos_params = 0
            activated_pos_tensors = 0
            for name, param in self.models["encoder"].named_parameters():
                if name.endswith("pos_embed"):
                    param.requires_grad = True
                    activated_pos_params += param.numel()
                    activated_pos_tensors += 1
            print(
                "Activated gradient for encoder positional embedding: "
                f"{activated_pos_tensors} tensor(s), {activated_pos_params} parameter(s)"
            )
        else:
            print("Training full encoder parameters without LoRA")
            for param in self.models["encoder"].parameters():
                param.requires_grad = True

        train_cls_token = self.opt.train_cls_token
        if train_cls_token is None:
            train_cls_token = self.opt.use_cls_scale_shift
        if train_cls_token:
            activated_cls_params = 0
            activated_cls_tensors = 0
            for name, param in self.models["encoder"].named_parameters():
                if name.endswith("cls_token"):
                    param.requires_grad = True
                    activated_cls_params += param.numel()
                    activated_cls_tensors += 1
            print(
                "Activated gradient for encoder CLS token: "
                f"{activated_cls_tensors} tensor(s), {activated_cls_params} parameter(s)"
            )

        
        self.models["encoder"].to(self.device)

        model_config = networks.MODEL_CONFIGS[self.opt.depth_anything_encoder]

        self.models["depth"] = networks.ManyDepthAnythingDecoder(
            in_channels=model_config['in_channels'],
            out_channels=model_config['out_channels'],
            features=model_config['features'],
            patch_h=self.opt.height // 14,
            patch_w=self.opt.width // 14,
            use_cls_scale_shift=self.opt.use_cls_scale_shift,
            isolate_cls_head_rng=self.opt.isolate_cls_head_rng,
        )

        depth_anything_path = os.path.join(
            self.opt.depth_anything_checkpoint_dir,
            f'depth_anything_v2_{self.opt.depth_anything_encoder}.pth'
        )
        depthanything_weights = torch.load(depth_anything_path, map_location='cpu')
        depthanything_weights_decoder = {}
        for key, value in depthanything_weights.items():
            if "depth_head" in key:
                depthanything_weights_decoder.update({
                    key.replace('depth_head.', ''): value
                })

        self.models["depth"].load_state_dict(depthanything_weights_decoder, strict=False)
        
        if not self.opt.no_lora:
            print("Using LoRA in the depth decoder")
            self.models['depth'] = replace_conv_with_loraconv(
                self.models["depth"], r=self.opt.lora_decoder_rank, lora_alpha=self.opt.lora_decoder_alpha, lora_dropout=self.opt.lora_dropout
            )
            lora.mark_only_lora_as_trainable(self.models['depth'])
        print("Enable gradient for CLS scale-shift head")

        for name, param in self.models['depth'].named_parameters():
            if 'cls_scale_shift' in name:
                param.requires_grad = True

        self.models["depth"].to(self.device)

        encoder_params = []
        encoder_token_params = []
        for name, param in self.models["encoder"].named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(("cls_token", "pos_embed")):
                encoder_token_params.append(param)
            else:
                encoder_params.append(param)
        if (encoder_params or encoder_token_params) and (
            self.opt.encoder_lr_coef != 0.0 or self.opt.use_cls_scale_shift
        ):
            enc_lr = (
                self.opt.encoder_lr_coef * self.opt.learning_rate
                if self.opt.encoder_lr_coef != 0.0
                else self.opt.learning_rate
            )
            if encoder_params:
                self.parameters_to_train.append({"params": encoder_params, "lr": enc_lr})
            if encoder_token_params:
                encoder_token_lr = enc_lr * self.opt.encoder_token_lr_coef
                self.parameters_to_train.append({
                    "params": encoder_token_params,
                    "lr": encoder_token_lr,
                })
                print(f"Encoder CLS/positional embedding learning rate: {encoder_token_lr}")

        depth_params = []
        for name, param in self.models["depth"].named_parameters():
            if not param.requires_grad:
                continue
            depth_params.append(param)

        if depth_params:
            self.parameters_to_train.append({'params': depth_params, 'lr': self.opt.learning_rate})
        # Print total number of learnable parameters
        n_encoder = sum(p.numel() for p in self.models["encoder"].parameters() if p.requires_grad)
        n_depth   = sum(p.numel() for p in depth_params)
        print(f"Total learnable parameters in encoder: {n_encoder}")
        print(f"Total learnable parameters in depth decoder: {n_depth}")
        encoder, decoder = networks.get_da_encoder_decoder(
            encoder_name=self.opt.depth_anything_encoder,
            checkpoint_dir=self.opt.depth_anything_checkpoint_dir,
        )
        self.models["mono_encoder"] = encoder
        self.models["mono_encoder"].to(self.device).eval()

        self.models["mono_depth"] = decoder
        self.models["mono_depth"].to(self.device).eval()
        

        self.models["pose_encoder"] = \
            networks.ResnetEncoder(self.opt.pose_encoder_num_layers, self.opt.pose_weights_init == "pretrained",
                                    num_input_images=self.num_pose_frames)
        self.models["pose"] = \
            networks.PoseDecoder(self.models["pose_encoder"].num_ch_enc,
                                    num_input_features=1,
                                    num_frames_to_predict_for=2)

        if not self.opt.pose_from_scratch:
            print("Using pretrained pose encoder and decoder")
            pose_suffix = "R{}".format(self.opt.pose_encoder_num_layers)
            pose_encoder_path = os.path.join("checkpoints", "pose_encoder_{}.pth".format(pose_suffix))
            pose_decoder_path = os.path.join("checkpoints", "pose_{}.pth".format(pose_suffix))
            if not os.path.isfile(pose_encoder_path) or not os.path.isfile(pose_decoder_path):
                raise FileNotFoundError(
                    "Pretrained pose checkpoints for {} were not found. "
                    "Expected {} and {}. Set pose_from_scratch=true to train this pose encoder from scratch.".format(
                        pose_suffix, pose_encoder_path, pose_decoder_path
                    )
                )
            pose_encoder_pretrained_weights = torch.load(pose_encoder_path, map_location='cpu')
            self.models["pose_encoder"].load_state_dict(pose_encoder_pretrained_weights, strict=False)
            
            pose_decoder_pretrained_weights = torch.load(pose_decoder_path, map_location='cpu')
            self.models["pose"].load_state_dict(pose_decoder_pretrained_weights, strict=False)

        
        self.models["pose_encoder"].to(self.device)
        self.models["pose"].to(self.device)
        

        self.parameters_to_train.append({'params': self.models["pose_encoder"].parameters(), 'lr': self.opt.learning_rate})
        self.parameters_to_train.append({'params': self.models["pose"].parameters(), 'lr': self.opt.learning_rate})

        print("Training model named:\n  ", self.opt.model_name)
        print("Models and tensorboard events files are saved to:\n  ", self.opt.log_dir)
        print("Training is using:\n  ", self.device)

        # DATA
        datasets_dict = {"kitti": datasets.KITTIRAWDataset,
                         "cityscapes_preprocessed": datasets.CityscapesPreprocessedDataset,
                         "kitti_odom": datasets.KITTIOdomDataset}
        
        if self.opt.dataset not in datasets_dict:
            raise ValueError(
                "Unknown dataset '{}'. Available datasets: {}".format(
                    self.opt.dataset, ", ".join(sorted(datasets_dict))
                )
            )
        self.dataset = datasets_dict[self.opt.dataset]

        fpath = os.path.join("splits", self.opt.split, "{}_files.txt")
        train_filenames = readlines(fpath.format("train"))
        
        
        percent = self.opt.data_percent
        print(f"Using {percent} percent of the training data")
        if percent <= 0.0 or percent > 100.0:
            raise ValueError("data_percent must be in the range (0, 100]")
        if percent < 100.0:
            full_len = len(train_filenames)
            keep = max(1, int(full_len * percent / 100))
            seed = self.opt.pytorch_random_seed if self.opt.pytorch_random_seed is not None else 1
            rng = random.Random(seed)
            train_filenames = list(train_filenames)
            rng.shuffle(train_filenames)
            subset = train_filenames[:keep]
            repeats, remainder = divmod(full_len, keep)
            train_filenames = subset * repeats + subset[:remainder]
        
        val_filenames = readlines(fpath.format("val"))
        img_ext = '.png' if self.opt.png else '.jpg'

        num_train_samples = len(train_filenames)
        num_train_batches = num_train_samples // self.opt.batch_size
        if num_train_batches < 1:
            raise ValueError(
                "Training set has {} samples, which is smaller than batch_size={} with drop_last=True".format(
                    num_train_samples, self.opt.batch_size
                )
            )
        steps_per_epoch = math.ceil(num_train_batches / self.gradient_accumulation_steps)
        self.num_total_steps = steps_per_epoch * self.opt.num_epochs
        print('Total number of steps: ', self.num_total_steps, "Total number of epochs:", self.opt.num_epochs)
        
        self.model_optimizer = optim.AdamW(self.parameters_to_train, self.opt.learning_rate, weight_decay=1e-4)

        # Warmup configuration
        self.warmup_steps = self.opt.warmup_steps
        if self.opt.cosine_min_lr_factor < 0.0 or self.opt.cosine_min_lr_factor > 1.0:
            raise ValueError("cosine_min_lr_factor must be in the range [0, 1]")
        cosine_steps = max(1, self.num_total_steps - self.warmup_steps)
        min_lr_factor = self.opt.cosine_min_lr_factor

        def cosine_lr_factor(step):
            progress = min(float(step) / float(cosine_steps), 1.0)
            return min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        self.model_lr_scheduler = optim.lr_scheduler.LambdaLR(
            self.model_optimizer, lr_lambda=cosine_lr_factor
        )
        print(
            "Using cosine LR scheduler over {} steps with min factor {:.4f}".format(
                cosine_steps, min_lr_factor
            )
        )
        # Store base learning rates for each param group for warmup
        self.base_lrs = [group['lr'] for group in self.model_optimizer.param_groups]
        if self.warmup_steps > 0:
            print(f"Using learning rate warmup for {self.warmup_steps} steps")
            # Start with very small learning rate
            for param_group in self.model_optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * 1e-6
        
        self.g2s = self.opt.g2s

        train_dataset = self.dataset(
            self.opt.data_path, train_filenames, self.opt.height, self.opt.width,
            frames_to_load, 4, is_train=True, img_ext=img_ext, load_gps=self.g2s)
        
        train_generator = val_generator = None
        if self.opt.dataloader_seed is not None:
            train_generator = torch.Generator().manual_seed(self.opt.dataloader_seed)
            val_generator = torch.Generator().manual_seed(self.opt.dataloader_seed + 1)
        self.train_loader = DataLoader(
            train_dataset, self.opt.batch_size, True,
            num_workers=self.opt.num_workers, pin_memory=True, drop_last=True,
            worker_init_fn=seed_worker, generator=train_generator)
        val_dataset = self.dataset(
            self.opt.data_path, val_filenames, self.opt.height, self.opt.width,
            frames_to_load, 4, is_train=False, img_ext=img_ext, load_gps=self.g2s)
        # val() consumes only one minibatch per log step, but its iterator is
        # held persistently on self, so its workers stay resident for the whole
        # run. With num_workers=12 + pin_memory that's ~12 extra worker procs
        # plus non-swappable pinned buffers alongside the 12 train workers,
        # which trips the cgroup memsw OOM. Keep val light.
        val_num_workers = min(self.opt.num_workers, 2)
        self.val_loader = DataLoader(
            val_dataset, self.opt.batch_size, False,
            num_workers=val_num_workers, pin_memory=False, drop_last=False,
            generator=val_generator,
            worker_init_fn=seed_worker if val_generator is not None else None)
        self.val_iter = iter(self.val_loader)

        self.writers = {}
        for mode in ["train", "val"]:
            self.writers[mode] = SummaryWriter(os.path.join(self.log_path, mode))

        self.ssim = SSIM()
        self.ssim.to(self.device)

        self.backproject_depth = {}
        self.project_3d = {}

        for scale in self.opt.scales:
            h = self.opt.height // (2 ** scale)
            w = self.opt.width // (2 ** scale)

            self.backproject_depth[scale] = BackprojectDepth(self.opt.batch_size, h, w)
            self.backproject_depth[scale].to(self.device)

            self.project_3d[scale] = Project3D(self.opt.batch_size, h, w)
            self.project_3d[scale].to(self.device)

        print("Using split:\n  ", self.opt.split)
        print("There are {:d} training items and {:d} validation items\n".format(
            len(train_dataset), len(val_dataset)))
        
        print(f"Total number of steps: {self.num_total_steps}")
        
        if self.opt.load_weights_folder is not None:
            self.load_model()

        if self.opt.mono_weights_folder is not None:
            self.load_mono_model()
        
        
        self.save_opts()

    def g2s_weight(self):
        maximum_steps = self.opt.g2s_weight_factor * ((self.num_total_steps // self.opt.num_epochs))
        if maximum_steps <= 0:
            return 1
        return (self.step / maximum_steps) ** 2 if self.step <= maximum_steps else 1

    def preflight(self):
        """One disposable optimizer step through the normal training entry point."""
        def digest(tensor):
            return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

        model_hashes = {}
        for name, model in self.models.items():
            sha = hashlib.sha256()
            for key, value in sorted(model.state_dict().items()):
                if name == "depth" and key.startswith("cls_scale_shift."):
                    continue
                sha.update(key.encode())
                sha.update(str(value.dtype).encode())
                sha.update(str(tuple(value.shape)).encode())
                sha.update(value.detach().cpu().contiguous().numpy().tobytes())
            model_hashes[name] = sha.hexdigest()
        report = {"config": self.opt.to_dict(), "shared_model_sha256": model_hashes,
                  "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "train_items": len(self.train_loader.dataset),
                  "optimizer_steps": self.num_total_steps}
        iterator = iter(self.train_loader)
        try:
            batch = next(iterator)
            report["first_batch_sha256"] = {repr(k): digest(v) for k, v in batch.items()}
            _, losses, _ = self.process_batch(batch, is_train=True)
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite preflight loss")
            loss.backward()
            trainable = [p for model in self.models.values() for p in model.parameters() if p.requires_grad]
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable):
                raise ValueError("Non-finite preflight gradient")
            if self.opt.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable, self.opt.max_grad_norm)
            self.model_optimizer.step()
            if any(not torch.isfinite(p).all() for p in trainable):
                raise ValueError("Non-finite parameters after preflight optimizer step")
            report.update({"state": "passed", "loss": float(loss.detach()),
                           "gps_loss_variant": self.opt.gps_loss_variant,
                           "gps_filter_low_motion": self.opt.gps_filter_low_motion,
                           "gps_log_residual_clip": self.opt.gps_log_residual_clip,
                           "gps_loss": float(losses.get("g2s_loss", torch.tensor(0.))),
                           "gps_coefficient": float(losses.get("g2s_coefficient", torch.tensor(0.))),
                           "gps_low_motion_ratio": float(losses.get("g2s_low_motion_ratio", torch.tensor(0.))),
                           "gps_log_error_gt5_ratio": float(losses.get("g2s_log_error_gt5_ratio", torch.tensor(0.))),
                           "ssi_patch_size": self.opt.consistency_patch_size,
                           "ssi_raw_loss": float(losses.get("ssi_raw_loss/0", torch.tensor(0.))),
                           "ssi_coefficient": float(losses.get("ssi_coefficient/0", torch.tensor(0.)))})
            if not self.opt.no_cuda:
                report["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
            path = os.path.join(self.log_path, "preflight.json")
            with open(path, "w") as handle:
                json.dump(report, handle, indent=2)
            print(f"PREFLIGHT PASSED: {self.opt.model_name}; loss={report['loss']:.6f}; report={path}", flush=True)
        finally:
            if hasattr(iterator, "_shutdown_workers"):
                iterator._shutdown_workers()
            if hasattr(self.val_iter, "_shutdown_workers"):
                self.val_iter._shutdown_workers()
            for writer in self.writers.values():
                writer.close()
    
    def get_warmup_factor(self):
        """Calculate warmup factor for learning rate
        Returns a factor between 0 and 1 based on current step
        """
        if self.warmup_steps <= 0 or self.step >= self.warmup_steps:
            return 1.0
        return float(self.step) / float(self.warmup_steps)

    def set_train(self):
        """Convert all models to training mode
        """
        for k, m in self.models.items():
            if k not in ['mono_encoder', 'mono_depth']:
                m.train()

    def set_eval(self):
        """Convert all models to testing/evaluation mode
        """
        for m in self.models.values():
            m.eval()

    def train(self):
        """Run the entire training pipeline
        """
        self.start_time = time.time()
        for self.epoch in range(self.epoch, self.opt.num_epochs):
            self.run_epoch()
            if (self.epoch + 1) % self.opt.save_frequency == 0:
                save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
                self.save_model()
                if self.opt.eval_after_each_epoch:
                    self._run_eval_on_test_set(save_folder)
        self.save_opts()  # save final config at end of run

    def run_epoch(self):
        """Run a single epoch of training and validation
        """

        print("Training")
        self.set_train()

        if not self.opt.no_cuda:
            torch.cuda.synchronize()

        # Initialize gradient accumulation variables
        accumulated_loss = 0.0
        accumulated_mono_loss = 0.0
        accumulated_scale = 0.0 if self.g2s else None
        accumulation_count = 0

        num_batches = len(self.train_loader)
        for batch_idx, inputs in enumerate(self.train_loader):

            before_op_time = time.time()

            outputs, losses, mono_losses = self.process_batch(inputs, is_train=True)
            
            # Scale by the actual accumulation window size; the last window can be partial.
            window_start = (batch_idx // self.gradient_accumulation_steps) * self.gradient_accumulation_steps
            window_size = min(self.gradient_accumulation_steps, num_batches - window_start)
            scaled_loss = losses["loss"] / window_size
            scaled_loss.backward()
            
            # Accumulate losses for logging
            accumulated_loss += losses["loss"].item()
            accumulated_mono_loss += mono_losses["loss"].item()
            if self.g2s and "scale" in losses:
                accumulated_scale += losses["scale"].item()
            accumulation_count += 1

            # Only update optimizer and scheduler after accumulating gradients.
            should_step = (
                (batch_idx + 1) % self.gradient_accumulation_steps == 0
                or (batch_idx + 1) == num_batches
            )
            if should_step:
                # Apply gradient clipping if enabled (max_grad_norm > 0)
                if self.opt.max_grad_norm > 0:
                    params = [
                        p
                        for group in self.model_optimizer.param_groups
                        for p in group['params']
                        if p.requires_grad
                    ]
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        params,
                        self.opt.max_grad_norm
                    )
                    # Store gradient norm for logging
                    losses["grad_norm"] = grad_norm
                    # Log gradient norm for monitoring
                    if self.step % self.opt.log_frequency == 0:
                        print(f"Gradient norm (clipped): {grad_norm:.4f}")
                else:
                    # Calculate gradient norm without clipping for monitoring
                    if self.step % self.opt.log_frequency == 0:
                        total_norm = 0
                        for group in self.parameters_to_train:
                            for p in group['params']:
                                if p.grad is not None:
                                    param_norm = p.grad.data.norm(2)
                                    total_norm += param_norm.item() ** 2
                        total_norm = total_norm ** (1. / 2)
                        losses["grad_norm"] = total_norm
                        print(f"Gradient norm (no clipping): {total_norm:.4f}")
                
                self.model_optimizer.step()
                self.model_optimizer.zero_grad()
                
                # Increment step counter only when optimizer updates
                self.step += 1
                
                # Apply warmup or regular scheduler
                if self.warmup_steps > 0 and self.step <= self.warmup_steps:
                    # During warmup: linearly increase LR from near-zero to base LR
                    warmup_factor = self.get_warmup_factor()
                    for i, param_group in enumerate(self.model_optimizer.param_groups):
                        param_group['lr'] = self.base_lrs[i] * warmup_factor
                else:
                    # After warmup: use the regular scheduler
                    self.model_lr_scheduler.step()
                
                duration = time.time() - before_op_time

                # log less frequently after the first 2000 steps to save time & disk space
                log_step = self.step % self.opt.log_frequency == 0

                if log_step:
                    # Use accumulated losses for logging
                    avg_loss = accumulated_loss / max(accumulation_count, 1)
                    avg_mono_loss = accumulated_mono_loss / max(accumulation_count, 1)
                    avg_scale = accumulated_scale / max(accumulation_count, 1) if self.g2s else None
                    
                    if self.g2s:
                        self.log_time(batch_idx, duration, avg_loss, avg_mono_loss, avg_scale)
                    else:
                        self.log_time(batch_idx, duration, avg_loss, avg_mono_loss)

                    # Update losses with averaged values for logging
                    losses["loss"] = torch.tensor(avg_loss, device=losses["loss"].device)
                    mono_losses["loss"] = torch.tensor(avg_mono_loss, device=mono_losses["loss"].device)
                    if self.g2s and avg_scale is not None:
                        losses["scale"] = torch.tensor(avg_scale, device=losses["scale"].device)
                    
                    self.log("train", inputs, outputs, losses, mono_losses)
                    self.val()
                    
                # Reset accumulation variables only after logging
                if log_step:
                    accumulated_loss = 0.0
                    accumulated_mono_loss = 0.0
                    accumulated_scale = 0.0 if self.g2s else None
                    accumulation_count = 0

                if self.opt.save_intermediate_models:
                    self.save_model(save_step=True)

    def process_batch(self, inputs, is_train=False):
        """Pass a minibatch through the network and generate images and losses
        """

        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)

        mono_outputs = {}
        outputs = {}

        pose_pred = self.predict_poses(inputs)

        outputs.update(pose_pred)
        mono_outputs.update(pose_pred)

        # Frozen monocular teacher (single-frame) provides the consistency reference.
        with torch.no_grad():
            input_image = inputs["color_aug_norm", 0, 0]
            patch_h, patch_w = input_image.shape[-2] // 14, input_image.shape[-1] // 14
            feats = self.models["mono_encoder"].get_intermediate_layers(input_image, self.models["mono_encoder"].intermediate_layer_idx, return_class_token=True)
            monodepth, _ = self.models['mono_depth'](feats, patch_h, patch_w)
        monodepth = {("disp", 0): F.relu(monodepth)}
        mono_outputs.update(monodepth)

        self.generate_images_pred(inputs, mono_outputs)
        mono_losses = self.compute_losses(inputs, mono_outputs, is_student=False)

        # expose the teacher disparity/depth to the student outputs for the consistency loss
        for key in list(mono_outputs.keys()):
            _key = list(key)
            if _key[0] in ['depth', 'disp']:
                _key[0] = 'mono_' + key[0]
                _key = tuple(_key)
                outputs[_key] = mono_outputs[key]

        # student (single-frame, LoRA-finetuned) path
        need_encoder_grad = (
            self.opt.encoder_lr_coef != 0.0 or self.opt.use_cls_scale_shift
        )
        if not need_encoder_grad:
            with torch.no_grad():
                features = self.models["encoder"](inputs["color_aug_norm", 0, 0])
        else:
            features = self.models["encoder"](inputs["color_aug_norm", 0, 0])

        depth, _ = self.models["depth"](features)

        depth = F.relu(depth)
        outputs.update({("disp", 0): depth})

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs, is_student=True)

        return outputs, losses, mono_losses

    def predict_poses(self, inputs):
        """Predict poses between input frames for monocular sequences.
        """
        outputs = {}
        if self.num_pose_frames == 2:
            # In this setting, we compute the pose to each source frame via a
            # separate forward pass through the pose network.

            # predict poses for reprojection loss
            # select what features the pose network takes as input
            pose_feats = {f_i: inputs["color_aug", f_i, 0] for f_i in self.opt.frame_ids}
            for f_i in self.opt.frame_ids[1:]:
                if f_i != "s":
                    # To maintain ordering we always pass frames in temporal order
                    if f_i < 0:
                        pose_inputs = [pose_feats[f_i], pose_feats[0]]
                    else:
                        pose_inputs = [pose_feats[0], pose_feats[f_i]]

                    pose_inputs = [self.models["pose_encoder"](torch.cat(pose_inputs, 1))]
                    
                    axisangle, translation = self.models["pose"](pose_inputs)
                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation

                    # Invert the matrix if the frame id is negative
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0], invert=(f_i < 0))
        else:
            raise NotImplementedError

        return outputs

    def val(self):
        """Validate the model on a single minibatch
        """
        self.set_eval()
        try:
            inputs = next(self.val_iter)
        except StopIteration:
            self.val_iter = iter(self.val_loader)
            try:
                inputs = next(self.val_iter)
            except StopIteration:
                self.set_train()
                return

        with torch.no_grad():
            outputs, losses, mono_losses = self.process_batch(inputs)

            self.log("val", inputs, outputs, losses, mono_losses)
            del inputs, outputs, losses

        self.set_train()

    def generate_images_pred(self, inputs, outputs):
        """Generate the warped (reprojected) color images for a minibatch.
        Generated images are saved into the `outputs` dictionary.
        """
        for scale in self.opt.scales:
            disp = outputs[("disp", scale)]

            disp = F.interpolate(
                disp, [self.opt.height, self.opt.width], mode="bilinear", align_corners=False)
            source_scale = 0

            _, depth = disp_to_depth(disp, self.opt.max_depth)

            # TODO
            outputs[("depth", 0, scale)] = depth

            for i, frame_id in enumerate(self.opt.frame_ids[1:]):

                T = outputs[("cam_T_cam", 0, frame_id)]


                cam_points = self.backproject_depth[source_scale](
                    depth, inputs[("inv_K", source_scale)])
                pix_coords = self.project_3d[source_scale](
                    cam_points, inputs[("K", source_scale)], T)

                outputs[("sample", frame_id, scale)] = pix_coords

                outputs[("color", frame_id, scale)] = F.grid_sample(
                    inputs[("color", frame_id, source_scale)],
                    outputs[("sample", frame_id, scale)],
                    padding_mode="border", align_corners=True)

                outputs[("color_identity", frame_id, scale)] = \
                    inputs[("color", frame_id, source_scale)]

    def compute_reprojection_loss(self, pred, target):
        """Computes reprojection loss between a batch of predicted and target images
        """
        abs_diff = torch.abs(target - pred)
        l1_loss = abs_diff.mean(1, True)


        ssim_loss = self.ssim(pred, target).mean(1, True)
        reprojection_loss = 0.85 * ssim_loss + 0.15 * l1_loss

        return reprojection_loss

    @staticmethod
    def compute_loss_masks(reprojection_loss, identity_reprojection_loss):
        """ Compute loss masks for each of standard reprojection and depth hint
        reprojection"""

        if identity_reprojection_loss is None:
            # we are not using automasking - standard reprojection loss applied to all pixels
            reprojection_loss_mask = torch.ones_like(reprojection_loss)

        else:
            # we are using automasking
            all_losses = torch.cat([reprojection_loss, identity_reprojection_loss], dim=1)
            idxs = torch.argmin(all_losses, dim=1, keepdim=True)
            reprojection_loss_mask = (idxs == 0).float()

        return reprojection_loss_mask


    @staticmethod
    def pose_translation_norm(translation):
        """Return one translation magnitude per sample."""
        translation = translation[:, 0].reshape(translation.shape[0], -1)
        if translation.shape[1] != 3:
            raise RuntimeError(
                "Expected pose translation to contain 3 values per sample, got shape {}".format(
                    tuple(translation.shape)
                )
            )
        return torch.norm(translation, dim=1)

    @staticmethod
    def patch_ssi_loss(prediction, target, margin, patch_size=16, variance_threshold=1e-5):
        """The same SSI formula on square patches or one rectangular image window."""
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        patch_h, patch_w = patch_size
        if prediction.ndim != 4 or target.shape != prediction.shape:
            raise ValueError("SSI inputs must have matching [batch, channels, height, width] shapes")
        if min(patch_h, patch_w) < 2 or patch_h > prediction.shape[-2] or patch_w > prediction.shape[-1]:
            raise ValueError("SSI windows must fit the image and have both dimensions >= 2")
        stride = (patch_h // 2, patch_w // 2)
        prediction_patches = F.unfold(prediction, kernel_size=(patch_h, patch_w), stride=stride)
        target_patches = F.unfold(target, kernel_size=(patch_h, patch_w), stride=stride)

        prediction_mean = prediction_patches.mean(dim=1, keepdim=True)
        target_mean = target_patches.mean(dim=1, keepdim=True)
        prediction_var = ((prediction_patches - prediction_mean) ** 2).mean(dim=1, keepdim=True)
        target_var = ((target_patches - target_mean) ** 2).mean(dim=1, keepdim=True)

        prediction_norm = (prediction_patches - prediction_mean) / torch.sqrt(prediction_var + 1e-5)
        target_norm = (target_patches - target_mean) / torch.sqrt(target_var + 1e-5)

        patch_loss = F.relu(torch.abs(prediction_norm - target_norm).mean(dim=1) - float(margin))
        prediction_norm_grid = prediction_norm.reshape(
            prediction.shape[0], prediction.shape[1], patch_h, patch_w, -1)
        target_norm_grid = target_norm.reshape(
            target.shape[0], target.shape[1], patch_h, patch_w, -1)
        grad_x_diff = torch.abs(
            (prediction_norm_grid[:, :, :, 1:, :] - prediction_norm_grid[:, :, :, :-1, :])
            - (target_norm_grid[:, :, :, 1:, :] - target_norm_grid[:, :, :, :-1, :])
        )
        grad_y_diff = torch.abs(
            (prediction_norm_grid[:, :, 1:, :, :] - prediction_norm_grid[:, :, :-1, :, :])
            - (target_norm_grid[:, :, 1:, :, :] - target_norm_grid[:, :, :-1, :, :])
        )
        grad_x_loss = F.relu(grad_x_diff).mean(dim=(1, 2, 3))
        grad_y_loss = F.relu(grad_y_diff).mean(dim=(1, 2, 3))
        patch_loss = patch_loss + 0.5 * (grad_x_loss + grad_y_loss)
        valid_mask = torch.min(prediction_var, target_var).squeeze(1) > variance_threshold
        loss = (patch_loss * valid_mask).sum(dim=-1) / (valid_mask.sum(dim=-1) + 1e-7)

        return loss.mean(), patch_loss

    @staticmethod
    def global_ssi_loss(prediction, target, eps=1e-5):
        """Whole-image scale/shift-invariant L1 loss for global relative disparity supervision.

        Unlike patch_ssi_loss (which normalizes each 32x32 patch independently and thus only
        constrains local shape), this normalizes the full image so global depth ordering and
        cross-patch structure (e.g. far-field layout) are matched to the teacher.
        """
        b = prediction.shape[0]
        pred = prediction.reshape(b, -1)
        tgt = target.reshape(b, -1)
        pred_mean = pred.mean(dim=1, keepdim=True)
        tgt_mean = tgt.mean(dim=1, keepdim=True)
        pred_var = ((pred - pred_mean) ** 2).mean(dim=1, keepdim=True)
        tgt_var = ((tgt - tgt_mean) ** 2).mean(dim=1, keepdim=True)
        pred_norm = (pred - pred_mean) / torch.sqrt(pred_var + eps)
        tgt_norm = (tgt - tgt_mean) / torch.sqrt(tgt_var + eps)
        return torch.abs(pred_norm - tgt_norm).mean(dim=1).mean()

    def compute_losses(self, inputs, outputs, is_student=False):
        """Compute the reprojection, smoothness and proxy supervised losses for a minibatch
        """
        losses = {}
        total_loss = 0

        for scale in self.opt.scales:
            loss = 0
            reprojection_losses = []

            source_scale = 0

            disp = outputs[("disp", scale)]
            color = inputs[("color", 0, scale)]
            target = inputs[("color", 0, source_scale)]

            for frame_id in self.opt.frame_ids[1:]:
                pred = outputs[("color", frame_id, scale)]
                reprojection_losses.append(self.compute_reprojection_loss(pred, target))
            reprojection_losses = torch.cat(reprojection_losses, 1)

            identity_reprojection_losses = []
            for frame_id in self.opt.frame_ids[1:]:
                pred = inputs[("color", frame_id, source_scale)]
                identity_reprojection_losses.append(
                    self.compute_reprojection_loss(pred, target))
            identity_reprojection_losses = torch.cat(identity_reprojection_losses, 1)
            identity_reprojection_loss, _ = torch.min(identity_reprojection_losses, dim=1,
                                                      keepdim=True)

            reprojection_loss, _ = torch.min(reprojection_losses, dim=1, keepdim=True)
            outputs[("reprojection_loss_map", scale)] = reprojection_loss.detach()

            # add random numbers to break ties
            identity_reprojection_loss += torch.randn(identity_reprojection_loss.shape).to(self.device) * 0.00001

            # find minimum losses from [reprojection, identity]
            reprojection_loss_mask = self.compute_loss_masks(
                reprojection_loss,
                identity_reprojection_loss,
            )


            # ------------------------------------------------------------------
            # Optionally ignore the highest-loss pixels among the already valid
            # pixels, and visualize which pixels were ignored.
            # ------------------------------------------------------------------
            if self.opt.ignore_high_low_loss_pixels:
                top_percent = 0.4  # ignore top 20% highest-loss pixels over the full batch

                valid = reprojection_loss_mask > 0
                ignored_high_loss_mask = torch.zeros_like(
                    reprojection_loss_mask, device=reprojection_loss.device
                )

                # Collect ALL valid pixels from the whole batch
                valid_vals = reprojection_loss[valid].detach().view(-1)

                if valid_vals.numel() > 0:
                    n = valid_vals.numel()

                    # Mask high-loss pixels
                    if top_percent > 0.0:
                        high_percentile = 1.0 - top_percent
                        # kthvalue is 1-indexed; pick the (percentile*n)-th smallest as threshold
                        k_high = max(1, min(int(high_percentile * n) + 1, n))
                        high_threshold, _ = torch.kthvalue(valid_vals, k_high)

                        # Mark high-loss pixels across the whole batch using the same threshold
                        high = (reprojection_loss >= high_threshold) & valid
                        ignored_high_loss_mask[high] = 1.0

                    # Remove high-loss pixels from the effective mask
                    reprojection_loss_mask = (
                        reprojection_loss_mask * (1.0 - ignored_high_loss_mask)
                    )

                # Store visualization of ignored pixels (per-scale)
                outputs[("high_loss_mask", scale)] = ignored_high_loss_mask.detach()
            else:
                outputs[("high_loss_mask", scale)] = torch.zeros_like(
                    reprojection_loss_mask, device=reprojection_loss.device
                ).detach()


            # Apply (possibly refined) mask to reprojection loss
            reprojection_loss = reprojection_loss * reprojection_loss_mask
            reprojection_loss = reprojection_loss.sum() / (
                reprojection_loss_mask.sum() + 1e-7
            )



            # consistency loss:
            if is_student and not self.opt.no_consistency_loss:

                patch_h, patch_w = self.opt.consistency_patch_size
                multi_disp = outputs[("disp", scale)]
                mono_disp = outputs[("mono_disp", scale)].detach()

                ssi_loss, patch_ssi_loss = self.patch_ssi_loss(
                    multi_disp,
                    mono_disp,
                    self.opt.consistency_disp_margin,
                    patch_size=(patch_h, patch_w),
                )
                
                # Store patch-wise SSI loss for visualization
                b, _, h, w = multi_disp.shape
                patch_grid_h = (h - patch_h) // (patch_h // 2) + 1
                patch_grid_w = (w - patch_w) // (patch_w // 2) + 1
                patch_ssi_loss_spatial = patch_ssi_loss.view(b, patch_grid_h, patch_grid_w)
                outputs[("ssi_loss", scale)] = patch_ssi_loss_spatial
                
                # Combine losses
                if not self.opt.no_loss_dynamic_weight:
                    ssi_weight = (1-self.g2s_weight()) / 100
                else:
                    ssi_weight = 0.01
                
                consistency_loss = (ssi_weight * ssi_loss)
                losses['ssi_raw_loss/{}'.format(scale)] = ssi_loss.detach()
                losses['ssi_coefficient/{}'.format(scale)] = multi_disp.new_tensor(ssi_weight)

                # Optional whole-image SSI term: constrains global depth ordering and
                # cross-patch (e.g. far-field) structure the patch term cannot see.
                if self.opt.consistency_global_ssi:
                    global_ssi = self.global_ssi_loss(multi_disp, mono_disp)
                    losses['global_ssi_loss/{}'.format(scale)] = global_ssi.detach()
                    consistency_loss = consistency_loss + (
                        ssi_weight * self.opt.consistency_global_ssi_weight * global_ssi
                    )

                losses['consistency_loss/{}'.format(scale)] = consistency_loss
            else:
                consistency_loss = 0

            losses['reproj_loss/{}'.format(scale)] = reprojection_loss

            loss += reprojection_loss + consistency_loss

            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            smooth_loss = get_smooth_loss(norm_disp, color)
            if not is_student:
                loss += self.opt.disparity_smoothness * smooth_loss / (2 ** scale)
            total_loss += loss
            losses["loss/{}".format(scale)] = loss

        

        total_loss /= self.num_scales

        if self.g2s and is_student:
            #TRANSLATIONS
            t12 = self.pose_translation_norm(outputs[("translation", 0, -1)])
            t23 = self.pose_translation_norm(outputs[("translation", 0, 1)])

            pred_t = torch.stack([t12, t23], dim=1)
            gps12 = inputs["gps12"].float().view(-1)
            gps23 = inputs["gps23"].float().view(-1)
            gps_t = torch.stack([gps12, gps23], dim=1).to(
                device=pred_t.device, dtype=pred_t.dtype
            )

            g2s_loss, scale_value, valid_ratio = gps_scale_loss(
                pred_t, gps_t, variant=self.opt.gps_loss_variant,
                filter_low_motion=self.opt.gps_filter_low_motion,
                log_residual_clip=self.opt.gps_log_residual_clip)
            coefficient = gps_scale_loss_weight(
                self.opt.gps_loss_variant, self.epoch, self.opt.num_epochs,
                self.g2s_weight(), fixed=self.opt.no_loss_dynamic_weight)
            losses["scale"] = scale_value
            total_loss += coefficient*g2s_loss
            losses["g2s_loss"] = g2s_loss.detach()
            losses["g2s_valid_ratio"] = valid_ratio
            losses["g2s_coefficient"] = pred_t.new_tensor(coefficient)
            with torch.no_grad():
                moving = gps_t > .05
                selected = moving if self.opt.gps_filter_low_motion else torch.ones_like(moving)
                log_error = torch.log(pred_t.clamp_min(1e-5))-torch.log(gps_t.clamp_min(1e-5))
                losses['g2s_low_motion_ratio'] = (~moving).float().mean()
                losses['g2s_log_error_gt5_ratio'] = ((log_error.abs()>5) & selected).sum()/selected.sum().clamp_min(1)
            
        losses["loss"] = total_loss

        return losses

    def log_time(self, batch_idx, duration, loss, mono_loss, scale=None):
        """Print a logging statement to the terminal."""
        samples_per_sec = self.opt.batch_size / duration
        time_sofar = time.time() - self.start_time
        training_time_left = (
            (self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        )

        print_string = (
            "epoch {:>3} | batch {:>6} | examples/s: {:5.1f} | "
            "loss: {:.5f} | mono_loss: {:.5f} | time elapsed: {} | time left: {}"
        )
        print_data = [
            self.epoch, batch_idx, samples_per_sec, loss, mono_loss,
            sec_to_hm_str(time_sofar), sec_to_hm_str(training_time_left)
        ]

        if scale is not None:
            print_string += " | scale: {}"
            print_data.append(scale)
        
        # Add g2s weight if g2s is enabled
        if self.g2s:
            g2s_w = self.g2s_weight()
            print_string += " | g2s_weight: {:.5f}"
            print_data.append(g2s_w)
            
        # Add gradient accumulation info
        if self.gradient_accumulation_steps > 1:
            print_string += " | eff_batch: {}"
            print_data.append(self.effective_batch_size)
        
        # Add learning rate info (especially useful during warmup)
        current_lr = self.model_optimizer.param_groups[0]['lr']
        print_string += " | lr: {:.2e}"
        print_data.append(current_lr)
        
        # Add warmup status
        if self.warmup_steps > 0 and self.step <= self.warmup_steps:
            print_string += " | warmup: {}/{}"
            print_data.extend([self.step, self.warmup_steps])

        print(print_string.format(*print_data))


    def log(self, mode, inputs, outputs, losses, mono_losses):
        """Write an event to the tensorboard events file
        """
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar("{}".format(l), v, self.step)
        for l, v in mono_losses.items():
            writer.add_scalar("mono_{}".format(l), v, self.step)

        # Log gradient accumulation info
        if mode == "train":
            writer.add_scalar("gradient_accumulation_steps", self.gradient_accumulation_steps, self.step)
            writer.add_scalar("effective_batch_size", self.effective_batch_size, self.step)

        batch_size = inputs[("color", 0, 0)].shape[0]
        for j in range(min(4, batch_size)):  # write a maxmimum of four images
            s = 0  # log only max scale
            for frame_id in self.opt.frame_ids:
                writer.add_image(
                    "color_{}_{}/{}".format(frame_id, s, j),
                    inputs[("color", frame_id, s)][j].data, self.step)
                if s == 0 and frame_id != 0:
                    writer.add_image(
                        "color_pred_{}_{}/{}".format(frame_id, s, j),
                        outputs[("color", frame_id, s)][j].data, self.step)

            disp = colormap(outputs[("disp", s)][j, 0])
            writer.add_image(
                "disp_student_{}/{}".format(s, j),
                disp, self.step)

            disp = colormap(outputs[('mono_disp', s)][j, 0])
            writer.add_image(
                "disp_mono/{}".format(j),
                disp, self.step)

            # Log SSI consistency loss if available (student path only)
            if ("ssi_loss", s) in outputs:
                ssi_loss_img = colormap(outputs[("ssi_loss", s)][j])
                writer.add_image(
                    "ssi_loss_{}/{}".format(s, j),
                    ssi_loss_img, self.step)

            # Log high loss mask visualization
            if ("high_loss_mask", s) in outputs:
                high_loss_mask_img = colormap(outputs[("high_loss_mask", s)][j, 0])
                writer.add_image(
                    "high_loss_mask_{}/{}".format(s, j),
                    high_loss_mask_img, self.step)


        self.save_depth_prediction_images(mode, outputs)

    def save_depth_prediction_images(self, mode, outputs):
        """Save predicted disparity visualizations matching TensorBoard logs."""
        s = 0
        disp_key = ("disp", s)
        if disp_key not in outputs:
            return

        disp = outputs[disp_key]
        num_images = min(4, disp.shape[0])
        os.makedirs(self.prediction_output_path, exist_ok=True)

        for j in range(num_images):
            disp_vis = colormap(disp[j, 0], torch_transpose=False)
            disp_vis = np.clip(disp_vis * 255.0, 0, 255).astype(np.uint8)
            save_path = os.path.join(
                self.prediction_output_path,
                "{}_step_{:08d}_disp_student_{:02d}.png".format(mode, self.step, j),
            )
            Image.fromarray(disp_vis).save(save_path)

    def save_opts(self):
        """Save config to run output dir and to models/ as YAML (config.yaml).
        """
        import yaml
        models_dir = os.path.join(self.log_path, "models")
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        to_save = self.opt.to_dict() if hasattr(self.opt, 'to_dict') else self.opt.__dict__.copy()
        for dest_dir in (models_dir, self.log_path):
            with open(os.path.join(dest_dir, 'config.yaml'), 'w') as f:
                yaml.dump(to_save, f, default_flow_style=False, sort_keys=False)

    def save_model(self, save_step=False):
        """Save model weights to disk
        """
        if save_step:
            save_folder = os.path.join(self.log_path, "models", "weights_{}_{}".format(self.epoch,
                                                                                       self.step))
        else:
            save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))

        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        for model_name, model in self.models.items():
            save_path = os.path.join(save_folder, "{}.pth".format(model_name))
            to_save = model.state_dict()
            if model_name == 'encoder':
                # save the input sizes - these are needed at prediction time
                to_save['height'] = self.opt.height
                to_save['width'] = self.opt.width

            torch.save(to_save, save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("adam"))
        torch.save(self.model_optimizer.state_dict(), save_path)

        save_path = os.path.join(save_folder, "{}.pth".format("scheduler"))
        torch.save(self.model_lr_scheduler.state_dict(), save_path)

        training_state = {
            "epoch": self.epoch,
            "step": self.step,
            "base_lrs": self.base_lrs,
        }
        save_path = os.path.join(save_folder, "{}.pth".format("training_state"))
        torch.save(training_state, save_path)

    def _run_eval_on_test_set(self, save_folder):
        """Run test-set evaluation (evaluate_depth_mda.py) on the given weights folder."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = os.path.join(repo_root, "manydepth", "evaluate_depth_mda.py")
        cmd = [
            sys.executable, "-u", script,
            "--load_weights_folder", save_folder,
            "--data_path", self.opt.data_path,
            "--eval_split", self.opt.eval_split,
            # Cap eval-time host RAM: the parent training process stays fully
            # resident while this subprocess.run blocks, so inheriting the
            # training batch_size/num_workers (e.g. 12/12) trips the cgroup OOM
            # during the first batch prefetch. Eval doesn't need a large batch.
            "--batch_size", "4",
            "--num_workers", "2",
        ]
        print("Running test-set evaluation: {}".format(" ".join(cmd)))
        subprocess.run(cmd, cwd=repo_root, check=True)

    def load_mono_model(self):

        model_list = ['pose_encoder', 'pose', 'mono_encoder', 'mono_depth']
        for n in model_list:
            print('loading {}'.format(n))
            path = os.path.join(self.opt.mono_weights_folder, "{}.pth".format(n))
            model_dict = self.models[n].state_dict()
            pretrained_dict = torch.load(path, map_location=self.device)

            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            self.models[n].load_state_dict(model_dict)

    def load_model(self):
        """Load model(s) from disk
        """
        self.opt.load_weights_folder = os.path.expanduser(self.opt.load_weights_folder)

        assert os.path.isdir(self.opt.load_weights_folder), \
            "Cannot find folder {}".format(self.opt.load_weights_folder)
        print("loading model from folder {}".format(self.opt.load_weights_folder))

        for n in self.opt.models_to_load:
            print("Loading {} weights...".format(n))
            path = os.path.join(self.opt.load_weights_folder, "{}.pth".format(n))
            model_dict = self.models[n].state_dict()
            pretrained_dict = torch.load(path, map_location=self.device)

            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            self.models[n].load_state_dict(model_dict)

        # loading adam state
        optimizer_load_path = os.path.join(self.opt.load_weights_folder, "adam.pth")
        if os.path.isfile(optimizer_load_path):
            try:
                print("Loading Adam weights")
                optimizer_dict = torch.load(optimizer_load_path, map_location=self.device)
                self.model_optimizer.load_state_dict(optimizer_dict)
            except ValueError:
                print("Can't load Adam - using random")
        else:
            print("Cannot find Adam weights so Adam is randomly initialized")

        scheduler_load_path = os.path.join(self.opt.load_weights_folder, "scheduler.pth")
        if os.path.isfile(scheduler_load_path):
            scheduler_dict = torch.load(scheduler_load_path, map_location=self.device)
            if len(scheduler_dict.get("base_lrs", self.base_lrs)) == len(self.base_lrs):
                print("Loading scheduler state")
                self.model_lr_scheduler.load_state_dict(scheduler_dict)
            else:
                print("Can't load scheduler state - optimizer parameter groups changed")

        training_state_path = os.path.join(self.opt.load_weights_folder, "training_state.pth")
        if os.path.isfile(training_state_path):
            print("Loading training state")
            training_state = torch.load(training_state_path, map_location=self.device)
            self.step = int(training_state.get("step", self.step))
            self.epoch = int(training_state.get("epoch", -1)) + 1
            saved_base_lrs = list(training_state.get("base_lrs", self.base_lrs))
            if len(saved_base_lrs) == len(self.base_lrs):
                self.base_lrs = saved_base_lrs
            else:
                print("Can't load base learning rates - optimizer parameter groups changed")
            print("Resuming from epoch {}, global step {}".format(self.epoch, self.step))


def colormap(inputs, normalize=True, torch_transpose=True):
    if isinstance(inputs, torch.Tensor):
        inputs = inputs.detach().cpu().numpy()

    vis = inputs
    if normalize:
        ma = float(vis.max())
        mi = float(vis.min())
        d = ma - mi if ma != mi else 1e5
        vis = (vis - mi) / d

    if vis.ndim == 4:
        vis = vis.transpose([0, 2, 3, 1])
        vis = _DEPTH_COLORMAP(vis)
        vis = vis[:, :, :, 0, :3]
        if torch_transpose:
            vis = vis.transpose(0, 3, 1, 2)
    elif vis.ndim == 3:
        vis = _DEPTH_COLORMAP(vis)
        vis = vis[:, :, :, :3]
        if torch_transpose:
            vis = vis.transpose(0, 3, 1, 2)
    elif vis.ndim == 2:
        vis = _DEPTH_COLORMAP(vis)
        vis = vis[..., :3]
        if torch_transpose:
            vis = vis.transpose(2, 0, 1)

    return vis
