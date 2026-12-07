# Copyright Niantic 2021. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the ManyDepth licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

"""
Dataclass-based config for training and evaluation.
Supports load/save from YAML. Saved run config is config.yaml only.
YAML configs can inherit a base via 'extends: base.yaml' (path relative to the config file).
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

def get_config_schema() -> Tuple[tuple, Dict[str, type]]:
    """Return (field_names, name -> type) for TrainConfig. Used for CLI parsing."""
    from typing import get_type_hints
    hints = get_type_hints(TrainConfig)
    names = tuple(TrainConfig.__dataclass_fields__)
    return names, hints

file_dir = os.path.dirname(os.path.abspath(__file__))


def load_yaml_with_extends(
    path: Union[str, Path],
) -> Tuple[dict, bool]:
    """
    Load a YAML file, resolving 'extends' so the base config is inherited in the file.
    Supports:
      extends: base.yaml
      extends: [base.yaml, other.yaml]   # first is base, then overrides, then this file
    Paths in 'extends' are resolved relative to the current config file's directory.
    Returns (merged_dict, had_extends). The merged dict does not contain the 'extends' key.
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required for YAML config. pip install PyYAML")
    path = os.path.abspath(path)
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    data = dict(data or {})
    if "extends" not in data:
        return (data, False)
    extends = data.pop("extends")
    base_paths = [extends] if isinstance(extends, str) else list(extends)
    cfg_dir = os.path.dirname(path)
    merged = {}
    for bp in base_paths:
        resolved = os.path.normpath(os.path.join(cfg_dir, bp))
        base_dict, _ = load_yaml_with_extends(resolved)
        merged.update(base_dict)
    merged.update(data)
    return (merged, True)


@dataclass
class TrainConfig:
    """
    Flat config for training and evaluation. All options + ablation parameters.
    No defaults: every key must be present in the config (or in a base via extends).
    from_dict raises ValueError if any required key is missing.
    """

    # PATHS
    data_path: str
    log_dir: str

    # TRAINING
    model_name: str
    split: str
    dataset: str
    png: bool
    height: int
    width: int
    disparity_smoothness: float
    scales: List[int]
    max_depth: float
    frame_ids: List[int]

    # OPTIMIZATION
    batch_size: int
    learning_rate: float
    num_epochs: int
    pytorch_random_seed: Optional[int]
    max_grad_norm: float
    warmup_steps: int

    # ABLATION
    pose_weights_init: str
    no_lora: bool
    no_consistency_loss: bool
    no_loss_dynamic_weight: bool
    ignore_high_low_loss_pixels: bool
    consistency_disp_margin: float  # Margin on patch-normalized disparity shape difference
    consistency_patch_size: List[int]  # SSI normalization window [height, width].
    consistency_global_ssi: bool  # Add a whole-image SSI distillation term alongside the patch SSI
    consistency_global_ssi_weight: float  # Weight of the global SSI term, relative to the patch SSI

    # SYSTEM
    no_cuda: bool
    num_workers: int

    # LOADING
    load_weights_folder: Optional[str]
    mono_weights_folder: Optional[str]
    models_to_load: List[str]

    # LOGGING
    log_frequency: int
    save_frequency: int
    save_intermediate_models: bool

    # EVALUATION
    disable_median_scaling: bool
    pred_depth_scale_factor: float
    ext_disp_to_eval: Optional[str]
    eval_split: str
    save_pred_disps: bool
    no_eval: bool
    eval_eigen_to_benchmark: bool
    eval_teacher: bool
    eval_after_each_epoch: bool  # Run test-set evaluation after each save (when save_frequency epochs)

    # DEPTH_ANYTHING
    depth_anything_encoder: str
    depth_anything_checkpoint_dir: str
    encoder_lr_coef: float
    encoder_token_lr_coef: float
    g2s: bool
    gps_loss_variant: str  # robust_log, g2s_original, or g2s_ratio_matched
    gps_filter_low_motion: bool  # Exclude GPS displacement <= 0.05 m.
    gps_log_residual_clip: Optional[float]  # Symmetric log-error bound; None disables clipping.
    g2s_weight_factor: int  # Factor for g2s weight ramp (maximum_steps = factor * total_steps / num_epochs)
    data_percent: float
    pose_from_scratch: bool
    gradient_accumulation_steps: int

    # Ablation: LoRA (encoder/decoder)
    lora_encoder_rank: int
    lora_encoder_alpha: float
    lora_encoder_targets: List[str]  # Which encoder sublayers get LoRA: "mlp", "attention", or both
    lora_decoder_rank: int
    lora_decoder_alpha: float
    lora_dropout: float

    use_cls_scale_shift: bool
    train_cls_token: Optional[bool]  # None preserves the legacy head-dependent policy.
    isolate_cls_head_rng: bool  # Keep shared initialization unchanged when adding the head.
    dataloader_seed: Optional[int]  # Independent train/validation sampling generators.

    # Scheduler
    cosine_min_lr_factor: float

    # Ablation: pose encoder
    pose_encoder_num_layers: int

    def to_dict(self) -> dict:
        """Serialize to a plain dict (JSON-serializable). Tuples as lists."""
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        """
        Build config from dict. Raises ValueError if any required key is missing.
        """
        d = dict(d)
        # Backward compatibility for older saved runs/configs.
        if "pose_weights_init" not in d and "weights_init" in d:
            d["pose_weights_init"] = d.pop("weights_init")
        if "use_cls_scale_shift" not in d:
            d["use_cls_scale_shift"] = False
        d.setdefault("train_cls_token", None)
        d.setdefault("isolate_cls_head_rng", False)
        d.setdefault("dataloader_seed", None)
        d.setdefault("gps_loss_variant", "robust_log")
        d.setdefault("gps_filter_low_motion", d['gps_loss_variant'] != 'g2s_original')
        d.setdefault("gps_log_residual_clip", 5.0 if d['gps_loss_variant'] == 'robust_log' else None)
        if not isinstance(d['gps_filter_low_motion'], bool):
            raise ValueError('gps_filter_low_motion must be a boolean')
        clip = d['gps_log_residual_clip']
        if clip is not None:
            if isinstance(clip, bool) or not isinstance(clip, (int, float)) or not math.isfinite(clip) or clip <= 0:
                raise ValueError('gps_log_residual_clip must be positive and finite, or null')
            d['gps_log_residual_clip'] = float(clip)
        size = d.setdefault("consistency_patch_size", [32, 32])
        if isinstance(size, int):
            size = [size, size]
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 2 for v in size):
            raise ValueError("consistency_patch_size must contain two integer sizes >= 2")
        if all(k in d for k in ("height", "width")) and any(
                v > d[k] for v, k in zip(size, ("height", "width"))):
            raise ValueError("consistency_patch_size must fit inside the input image")
        d["consistency_patch_size"] = list(size)
        if d["gps_loss_variant"] not in {"robust_log", "g2s_original", "g2s_ratio_matched"}:
            raise ValueError("Unknown gps_loss_variant: {!r}".format(d["gps_loss_variant"]))
        if "encoder_token_lr_coef" not in d:
            d["encoder_token_lr_coef"] = 0.1
        if "consistency_global_ssi" not in d:
            d["consistency_global_ssi"] = False
        if "consistency_global_ssi_weight" not in d:
            d["consistency_global_ssi_weight"] = 1.0
        # Backward compatibility: old configs had a single lora_rank/lora_alpha
        # shared by encoder and decoder, and always applied LoRA to encoder MLPs only.
        if "lora_rank" in d:
            legacy_rank = d.pop("lora_rank")
            d.setdefault("lora_encoder_rank", legacy_rank)
            d.setdefault("lora_decoder_rank", legacy_rank)
        if "lora_alpha" in d:
            legacy_alpha = d.pop("lora_alpha")
            d.setdefault("lora_encoder_alpha", legacy_alpha)
            d.setdefault("lora_decoder_alpha", legacy_alpha)
        if "lora_encoder_targets" not in d:
            d["lora_encoder_targets"] = ["mlp"]
        # Drop multi-frame fusion keys that may linger in older saved configs.
        for _legacy in (
            "num_matching_frames", "no_temporal_fusion", "fusion_lr_coef",
            "num_passes", "num_register_tokens", "fusion_neighborhood_size",
            "fusion_num_scales", "fusion_independent_blocks", "fusion_mode",
            "fusion_separate_norms", "fusion_lora_rank", "fusion_lora_alpha",
            "fusion_dropout", "fusion_drop_path",
            "geometry_consistency", "geometry_consistency_weight",
            "geometry_consistency_mask", "geometry_consistency_detach_source",
            "geometry_consistency_max_depth",
        ):
            d.pop(_legacy, None)
        fields = cls.__dataclass_fields__
        missing = [name for name in fields if name not in d]
        if missing:
            raise ValueError(
                "Config is missing required keys: {}. "
                "Ensure your config file (or its base via 'extends') defines every option.".format(
                    ", ".join(sorted(missing))
                )
            )
        if isinstance(d["scales"], (list, tuple)):
            d["scales"] = list(d["scales"])
        if isinstance(d["frame_ids"], (list, tuple)):
            d["frame_ids"] = list(d["frame_ids"])
        if isinstance(d["models_to_load"], (list, tuple)):
            d["models_to_load"] = list(d["models_to_load"])
        if isinstance(d["lora_encoder_targets"], (list, tuple)):
            d["lora_encoder_targets"] = list(d["lora_encoder_targets"])
        kwargs = {name: d[name] for name in fields}
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "TrainConfig":
        """Load config from a YAML file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML config. pip install PyYAML")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data or {})

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TrainConfig":
        """Load config from a JSON file (e.g. saved opt.json or config.json)."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    @classmethod
    def from_saved_run_dir(cls, folder: Union[str, Path]) -> "TrainConfig":
        """Load config from a run dir: config.yaml only (in folder or its parent)."""
        folder = Path(folder)
        yaml_path = folder / "config.yaml"
        if yaml_path.is_file():
            return cls.from_yaml(yaml_path)
        parent = folder.parent / "config.yaml"
        if parent.is_file():
            return cls.from_yaml(parent)
        raise FileNotFoundError("No config.yaml in {} or its parent".format(folder))

    def to_json(self, path: Union[str, Path]) -> None:
        """Save config to JSON."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_yaml(self, path: Union[str, Path]) -> None: 
        """Save config to YAML (used for saved run config)."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML config. pip install PyYAML")
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
