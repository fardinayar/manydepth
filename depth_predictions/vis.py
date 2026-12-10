#!/usr/bin/env python3
"""
Depth prediction visualization script for comparing multiple methods.
Creates side-by-side comparisons of depth maps from different models.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
import os
import glob
from pathlib import Path
import cv2
import argparse
import hashlib
import json
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def repo_path(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path

def load_original_image(sample_id, target_shape=(192, 640)):
    """Load the original target image for a sample and resize to exact target dimensions."""
    image_path = f"../test_data/sample_{sample_id}/target_{sample_id}.png"
    
    if os.path.exists(image_path):
        # Load image using cv2
        image = cv2.imread(image_path)
        if image is not None:
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Resize to exact target shape (width, height) for cv2.resize
            image = cv2.resize(image, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
            print(f"Original image resized to: {image.shape}")
            return image
        else:
            print(f"Warning: Could not load image from {image_path}")
            return None
    else:
        print(f"Warning: Image file not found: {image_path}")
        return None

def load_disparity_data(method, sample_id):
    """Load disparity data for a specific method and sample ID."""
    if method == 'metricdepthv2':
        # MetricDepthV2 doesn't have separate disparity files, convert depth to disparity
        depth_file = f'{method}/{sample_id}.npy'
        if os.path.exists(depth_file):
            depth = np.load(depth_file)
            # Convert depth to disparity (1/depth, handling zeros)
            disparity = np.zeros_like(depth)
            disparity[depth > 0] = 1.0 / depth[depth > 0]
            return disparity
        else:
            print(f"Warning: File not found for {method}: {depth_file}")
            return None
    elif method == 'prodepth':
        file_path = f'{method}/sample_{sample_id}_multi_disparity.npy'
    else:
        file_path = f'{method}/sample_{sample_id}_{method}_disp.npy'
    
    if os.path.exists(file_path):
        return np.load(file_path)
    else:
        print(f"Warning: File not found for {method}: {file_path}")
        return None

def resize_depth_map(depth_map, target_shape=(192, 640)):
    """Resize depth map to target shape using bilinear interpolation."""
    from scipy.ndimage import zoom
    if depth_map is None:
        return None
    
    # Calculate zoom factors
    zoom_factors = (target_shape[0] / depth_map.shape[0], target_shape[1] / depth_map.shape[1])
    
    # Resize using zoom (bilinear interpolation)
    resized = zoom(depth_map, zoom_factors, order=1)
    
    return resized

def affine_align_disparity_to_reference(disparity_maps, reference_method='prodepth'):
    """Affine align all disparity maps to match the reference method's statistics."""
    # Get reference disparity map
    reference_disparity = disparity_maps.get(reference_method)
    
    if reference_disparity is None:
        print(f"Warning: Reference method '{reference_method}' not found, using global normalization")
        return normalize_disparity_unified(disparity_maps)
    
    # Get reference statistics
    ref_mean = reference_disparity.mean()
    ref_std = reference_disparity.std()
    
    print(f"Reference ({reference_method}) statistics: mean={ref_mean:.3f}, std={ref_std:.3f}")
    
    # Affine align all disparity maps to match reference statistics
    aligned_maps = {}
    for method, disparity_map in disparity_maps.items():
        if disparity_map is not None:
            if method == reference_method:
                # Reference method: just normalize to [0, 1] for visualization
                ref_min = reference_disparity.min()
                ref_max = reference_disparity.max()
                normalized = (disparity_map - ref_min) / (ref_max - ref_min)
                normalized = np.clip(normalized, 0, 1)
                aligned_maps[method] = normalized
            else:
                # Other methods: affine transform to match reference statistics
                method_mean = disparity_map.mean()
                method_std = disparity_map.std()
                
                # Avoid division by zero
                if method_std == 0:
                    print(f"Warning: {method} has zero standard deviation, using identity transform")
                    aligned = disparity_map.copy()
                else:
                    # Affine transformation: align mean and std
                    # y = (x - method_mean) * (ref_std / method_std) + ref_mean
                    aligned = (disparity_map - method_mean) * (ref_std / method_std) + ref_mean
                
                # Normalize to [0, 1] for visualization using reference range
                ref_min = reference_disparity.min()
                ref_max = reference_disparity.max()
                normalized = (aligned - ref_min) / (ref_max - ref_min)
                normalized = np.clip(normalized, 0, 1)
                aligned_maps[method] = normalized
                
                print(f"{method}: original mean={method_mean:.3f}, std={method_std:.3f} -> aligned mean={aligned.mean():.3f}, std={aligned.std():.3f}")
        else:
            aligned_maps[method] = None
    
    return aligned_maps, ref_mean, ref_std

def normalize_disparity_unified(disparity_maps):
    """Normalize all disparity maps to the same scale for fair comparison."""
    # Collect all valid disparity maps
    valid_disparities = [d for d in disparity_maps.values() if d is not None]
    
    if not valid_disparities:
        return disparity_maps
    
    # Find global min and max across all methods
    global_min = min(d.min() for d in valid_disparities)
    global_max = max(d.max() for d in valid_disparities)
    
    print(f"Global disparity range: {global_min:.3f} - {global_max:.3f}")
    
    # Normalize all disparity maps to [0, 1] using global range
    normalized_maps = {}
    for method, disparity_map in disparity_maps.items():
        if disparity_map is not None:
            # Normalize to [0, 1] using global range
            normalized = (disparity_map - global_min) / (global_max - global_min)
            normalized = np.clip(normalized, 0, 1)
            normalized_maps[method] = normalized
        else:
            normalized_maps[method] = None
    
    return normalized_maps, global_min, global_max

def create_disparity_comparison(sample_ids, output_dir='comparisons'):
    """Create disparity comparison visualizations for multiple samples."""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Define methods and their display names
    methods = {
        'prodepth': 'ProDepth',
        'metricdepthv2': 'MetricDepthV2', 
        'teacher': 'Depth Anything v2',
        'student': 'Ours'
    }
    
    # Use the same colormap for all methods
    unified_colormap = 'viridis'
    
    for sample_id in sample_ids:
        print(f"Processing sample {sample_id}...")
        
        # Load disparity data for all methods
        disparity_data = {}
        for method in methods.keys():
            disparity_data[method] = load_disparity_data(method, sample_id)
        
        # Check if we have any valid data
        valid_methods = [m for m, d in disparity_data.items() if d is not None]
        if not valid_methods:
            print(f"No valid data found for sample {sample_id}")
            continue
        
        # Resize all disparity maps to 192x640
        print(f"Resizing all disparity maps to 192x640 for sample {sample_id}...")
        for method in valid_methods:
            if disparity_data[method] is not None:
                disparity_data[method] = resize_depth_map(disparity_data[method], target_shape=(192, 640))
        
        # Affine align all disparity maps to match ProDepth as reference
        aligned_data, ref_mean, ref_std = affine_align_disparity_to_reference(disparity_data, reference_method='prodepth')
        
        # Load original image
        original_image = load_original_image(sample_id, target_shape=(192, 640))
        
        # Verify original image dimensions match disparity maps
        if original_image is not None:
            expected_shape = (192, 640)
            if original_image.shape[:2] != expected_shape:
                print(f"Warning: Original image shape {original_image.shape[:2]} doesn't match expected {expected_shape}")
            else:
                print(f"Original image dimensions verified: {original_image.shape[:2]}")
        
        # Create figure with subplots (original image + disparity methods)
        n_methods = len(valid_methods)
        n_total = n_methods + (1 if original_image is not None else 0)
        fig, axes = plt.subplots(n_total, 1, figsize=(12, 3*n_total))
        if n_total == 1:
            axes = [axes]
        
        fig.suptitle(f'Disparity Prediction Comparison - Sample {sample_id}', fontsize=16, fontweight='bold')
        
        # Add original image at the top
        if original_image is not None:
            axes[0].imshow(original_image, aspect='auto')
            axes[0].set_xticks([])
            axes[0].set_yticks([])
            start_idx = 1
        else:
            start_idx = 0
        
        # Add disparity visualizations
        for idx, method in enumerate(valid_methods):
            disparity_aligned = aligned_data[method]
            if disparity_aligned is None:
                continue
            
            ax_idx = start_idx + idx
            # Create disparity visualization
            im = axes[ax_idx].imshow(disparity_aligned, cmap=unified_colormap, 
                                aspect='auto', interpolation='nearest', vmin=0, vmax=1)
            
            # Remove axis ticks for cleaner look
            axes[ax_idx].set_xticks([])
            axes[ax_idx].set_yticks([])
            axes[ax_idx].set_ylabel(methods[method], fontsize=12, fontweight='bold')
        
        # Adjust layout and save
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        output_path = os.path.join(output_dir, f'disparity_comparison_{sample_id}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved comparison for sample {sample_id} to {output_path}")

def create_disparity_grid_comparison(sample_ids, output_dir='comparisons'):
    """Create a grid comparison showing all methods side by side."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    methods = {
        'prodepth': 'ProDepth',
        'metricdepthv2': 'MetricDepthV2', 
        'teacher': 'Depth Anything v2',
        'student': 'Ours'
    }
    
    # Use the same colormap for all methods
    unified_colormap = 'viridis'
    
    for sample_id in sample_ids:
        print(f"Creating grid comparison for sample {sample_id}...")
        
        # Load disparity data
        disparity_data = {}
        for method in methods.keys():
            disparity_data[method] = load_disparity_data(method, sample_id)
        
        valid_methods = [m for m, d in disparity_data.items() if d is not None]
        if not valid_methods:
            continue
        
        # Resize all disparity maps to 192x640
        for method in valid_methods:
            if disparity_data[method] is not None:
                disparity_data[method] = resize_depth_map(disparity_data[method], target_shape=(192, 640))
        
        # Affine align all disparity maps to match ProDepth as reference
        aligned_data, ref_mean, ref_std = affine_align_disparity_to_reference(disparity_data, reference_method='prodepth')
        
        # Load original image
        original_image = load_original_image(sample_id, target_shape=(192, 640))
        
        # Verify original image dimensions match disparity maps
        if original_image is not None:
            expected_shape = (192, 640)
            if original_image.shape[:2] != expected_shape:
                print(f"Warning: Original image shape {original_image.shape[:2]} doesn't match expected {expected_shape}")
            else:
                print(f"Original image dimensions verified: {original_image.shape[:2]}")
        
        # Create 2x3 grid (original image + 4 methods, with one empty slot)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        fig.suptitle(f'Disparity Prediction Grid Comparison - Sample {sample_id}', 
                    fontsize=18, fontweight='bold')
        
        # Add original image in the first position
        if original_image is not None:
            axes[0].imshow(original_image, aspect='auto')
            axes[0].set_xticks([])
            axes[0].set_yticks([])
            start_idx = 1
        else:
            start_idx = 0
        
        # Add disparity visualizations
        for idx, method in enumerate(valid_methods):
            if idx >= 4:  # Only show first 4 methods
                break
                
            disparity_aligned = aligned_data[method]
            if disparity_aligned is None:
                continue
            
            ax_idx = start_idx + idx
            im = axes[ax_idx].imshow(disparity_aligned, cmap=unified_colormap, 
                                aspect='auto', interpolation='nearest', vmin=0, vmax=1)
            
            # Add title
            axes[ax_idx].set_title(f'{methods[method]}', fontsize=12, fontweight='bold')
            axes[ax_idx].set_xticks([])
            axes[ax_idx].set_yticks([])
        
        # Hide unused subplots
        for idx in range(start_idx + len(valid_methods), 6):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.93)
        
        output_path = os.path.join(output_dir, f'disparity_grid_{sample_id}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved grid comparison for sample {sample_id} to {output_path}")

def get_available_samples():
    """Get list of available sample IDs from the data."""
    sample_ids = set()
    
    # Check each method directory
    methods = ['prodepth', 'metricdepthv2', 'teacher', 'student']
    for method in methods:
        if method == 'metricdepthv2':
            files = glob.glob(f'{method}/*.npy')
            for file in files:
                sample_id = os.path.basename(file).replace('.npy', '')
                sample_ids.add(sample_id)
        else:
            files = glob.glob(f'{method}/sample_*_depth.npy')
            for file in files:
                # Extract sample ID from filename
                basename = os.path.basename(file)
                if method == 'prodepth':
                    sample_id = basename.split('_')[1]
                else:
                    sample_id = basename.split('_')[1]
                sample_ids.add(sample_id)
    
    return sorted(list(sample_ids))

def main():
    """Main function to create all visualizations."""
    print("Disparity Prediction Visualization Tool")
    print("=" * 40)
    
    # Get available samples
    sample_ids = get_available_samples()
    print(f"Found {len(sample_ids)} samples: {sample_ids}")
    
    if not sample_ids:
        print("No samples found! Please check your data directories.")
        return
    
    # Create individual comparisons
    print("\nCreating individual comparisons...")
    create_disparity_comparison(sample_ids)
    
    # Create grid comparisons
    print("\nCreating grid comparisons...")
    create_disparity_grid_comparison(sample_ids)
    
    print(f"\nVisualization complete! Check the 'comparisons' directory for results.")
    print(f"Generated visualizations for {len(sample_ids)} samples.")

def load_comparison_config(path):
    config = json.loads(Path(path).read_text())
    ids = [sample['id'] for sample in config['samples']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Sample IDs must be nonempty and unique')
    for sample in config['samples']:
        if not repo_path(sample['rgb']).is_file():
            raise FileNotFoundError(sample['rgb'])
        if file_sha256(repo_path(sample['rgb'])) != sample['rgb_sha256']:
            raise ValueError(f'RGB input changed: {sample["id"]}')
        if sample.get('previous_rgb_sha256') and (
                file_sha256(repo_path(sample['previous_rgb'])) != sample['previous_rgb_sha256']):
            raise ValueError(f'Previous RGB input changed: {sample["id"]}')
    return config


def build_predictor(spec, samples, device):
    """Use official model APIs; each model runs in a separate process.

    Returns a callable yielding native inverse depth and preprocessing metadata.
    No GT, test-time flips, alignment, smoothing or sharpening is used.
    """
    import torch
    from PIL import Image
    kind = spec['kind']
    metadata = {'kind': kind, 'ground_truth_used': False,
                'test_time_augmentation': False}
    if spec.get('vendor'):
        sys.path.insert(0, str(repo_path(spec['vendor'])))
    if kind in ('ours', 'depth_anything'):
        sys.path.insert(0, str(REPO_ROOT / 'manydepth'))
        import networks
        from scripts.utils_scripts import setup_models, load_image, postprocess_depth_output
        from networks.depth_anything_v2.dinov2_layers import attention
        attention.XFORMERS_AVAILABLE = False
        if kind == 'ours':
            encoder, decoder, h, w = setup_models(
                str(repo_path(spec['weights'])), spec['backbone'],
                spec['height'], spec['width'], torch.device('cpu'))
            if (h, w) != (spec['height'], spec['width']):
                raise ValueError('Checkpoint resolution differs from comparison config')
            from config import TrainConfig
            saved = TrainConfig.from_saved_run_dir(str(repo_path(spec['weights'])))
            max_depth = saved.max_depth
            metadata['preprocessing'] = 'PIL LANCZOS, ImageNet normalization'
        else:
            # Official DA V2 transform preserves aspect ratio and rounds to 14.
            from networks.depth_anything_v2.dpt import DepthAnythingV2
            cfg = networks.MODEL_CONFIGS[spec['backbone']]
            model = DepthAnythingV2(encoder=spec['backbone'], features=cfg['features'],
                                   out_channels=cfg['out_channels'])
            model.load_state_dict(torch.load(repo_path(spec['weights']), map_location='cpu',
                                             weights_only=True), strict=True)
            model.to(device).eval()
            metadata['preprocessing'] = 'Official infer_image, aspect-preserving lower-bound resize'
            metadata['short_side'] = spec['input_size']
            def predict(sample):
                image = cv2.imread(str(repo_path(sample['rgb'])))
                x, _ = model.image2tensor(image, spec['input_size'])
                output = model(x.to(device))
                return output.squeeze().float().cpu().numpy(), {'input_hw': list(x.shape[-2:])}
            return predict, metadata
        encoder.to(device).eval()
        decoder.to(device).eval()
        metadata['input_hw'] = [h, w]
        metadata['max_depth_m'] = max_depth
        def predict(sample):
            x = load_image(str(repo_path(sample['rgb'])), h, w).to(device)
            out, _ = decoder(encoder(x))
            disp, _ = postprocess_depth_output(out, max_depth)
            return disp.squeeze().float().cpu().numpy(), {'input_hw': [h, w]}
        return predict, metadata
    if kind in ('manydepth', 'prodepth'):
        import importlib
        package = 'manydepth' if kind == 'manydepth' else 'ProDepth'
        networks = importlib.import_module(package + '.networks')
        layers = importlib.import_module(package + '.layers')
        datasets = importlib.import_module(package + '.datasets')
        folder = repo_path(spec['weights'])
        def load(name):
            return torch.load(folder / name, map_location='cpu', weights_only=False)
        enc_state = load('encoder.pth')
        h, w = int(enc_state['height']), int(enc_state['width'])
        kwargs = dict(num_layers=18, pretrained=False, input_width=w, input_height=h,
                      adaptive_bins=True, min_depth_bin=enc_state['min_depth_bin'],
                      max_depth_bin=enc_state['max_depth_bin'], depth_binning=spec['depth_binning'],
                      num_depth_bins=spec['num_depth_bins'])
        if kind == 'prodepth':
            kwargs['encoder'] = 'lite'
        if kind == 'prodepth':
            # Upstream unconditionally loads an ImageNet training initializer from
            # a placeholder path. The complete released model is loaded strictly
            # immediately below, so that initializer is unnecessary at inference.
            from unittest.mock import patch
            with patch.object(networks.ResnetEncoderMatching, 'load_cv_pretrain', return_value=None), \
                 patch.object(networks.ResnetEncoderMatching, 'load_pretrain', return_value=None):
                encoder = networks.ResnetEncoderMatching(**kwargs)
            metadata['skipped_training_initializer'] = 'load_cv_pretrain/load_pretrain; full checkpoint loaded strictly'
        else:
            encoder = networks.ResnetEncoderMatching(**kwargs)
        # Only non-tensor training metadata may be omitted from the state dict.
        filtered = {k: v for k, v in enc_state.items() if k in encoder.state_dict()}
        encoder.load_state_dict(filtered, strict=True)
        extra = [k for k, v in enc_state.items()
                 if torch.is_tensor(v) and k not in filtered]
        if extra:
            raise ValueError(f'Unexpected encoder tensors: {extra}')
        scales = [0, 1, 2] if kind == 'prodepth' else range(4)
        decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=scales)
        decoder.load_state_dict(load('depth.pth'), strict=True)
        pose_enc = networks.ResnetEncoder(18, False, num_input_images=2)
        pose_dec = networks.PoseDecoder(pose_enc.num_ch_enc, num_input_features=1,
                                       num_frames_to_predict_for=2)
        pose_enc.load_state_dict(load('pose_encoder.pth'), strict=True)
        pose_dec.load_state_dict(load('pose.pth'), strict=True)
        modules = [encoder, decoder, pose_enc, pose_dec]
        if kind == 'prodepth':
            mono_enc = networks.LiteMono(model='lite-mono-8m', drop_path_rate=0.4)
            mono_state = load('mono_encoder.pth')
            mono_enc.load_state_dict({k: v for k, v in mono_state.items()
                                     if k in mono_enc.state_dict()}, strict=True)
            mono_dec = networks.DepthDecoder(mono_enc.num_ch_enc, scales=[0, 1, 2])
            mono_uncert = networks.DepthDecoderUncert(mono_enc.num_ch_enc, scales=[0, 1, 2])
            mono_dec.load_state_dict(load('mono_depth.pth'), strict=True)
            mono_uncert.load_state_dict(load('mono_uncert.pth'), strict=True)
            modules.extend([mono_enc, mono_dec, mono_uncert])
        for module in modules:
            # The official matching encoders override .to() with a legacy method
            # that accepts only the literal 'cuda' and returns None.
            module.cuda()
            module.eval()
        lines = [sample['split_line'] for sample in samples]
        dataset = datasets.KITTIRAWDataset(str(repo_path(spec['data_path'])), lines,
                                           h, w, [0, -1], 4, is_train=False, img_ext='.png')
        dataset.load_depth = False  # Inference never reads LiDAR or depth annotations.
        indices = {sample['id']: i for i, sample in enumerate(samples)}
        metadata.update(input_hw=[h, w], source_frames=[0, -1], strict_checkpoint_load=True,
                        preprocessing='Official KITTI dataset, normalized KITTI intrinsics at scale 2',
                        depth_binning=spec['depth_binning'], num_depth_bins=spec['num_depth_bins'])
        def predict(sample):
            data = dataset[indices[sample['id']]]
            current = data['color', 0, 0][None].to(device)
            previous = data['color', -1, 0][None].to(device)
            axisangle, translation = pose_dec([pose_enc(torch.cat([previous, current], 1))])
            pose = layers.transformation_from_parameters(axisangle[:, 0], translation[:, 0], invert=True)
            args = (current, previous[:, None], pose[:, None],
                    data['K', 2][None].to(device), data['inv_K', 2][None].to(device),
                    enc_state['min_depth_bin'], enc_state['max_depth_bin'])
            if kind == 'prodepth':
                features = mono_enc(current)
                mono = mono_dec(features)['disp', 0]
                uncert = mono_uncert(features)['uncert', 0]
                features = encoder(*args, mono_disp=mono, var=uncert * spec['mono_var_scale'])[0]
            else:
                features = encoder(*args)[0]
            disp = decoder(features)['disp', 0]
            disp, _ = layers.disp_to_depth(disp, 0.1, 100.0)
            return disp.squeeze().float().cpu().numpy(), {'input_hw': [h, w]}
        return predict, metadata
    if kind == 'metric3d':
        import hubconf
        model = hubconf.metric3d_vit_large(pretrain=False)
        state = torch.load(repo_path(spec['weights']), map_location='cpu', weights_only=False)
        incompatible = model.load_state_dict(state['model_state_dict'], strict=False)
        # The official release omits the DINO training-only mask token. The
        # inference path passes no masks; reject any other missing/extra tensor.
        if incompatible.missing_keys != ['depth_model.encoder.mask_token'] or incompatible.unexpected_keys:
            raise ValueError(f'Unexpected Metric3D checkpoint mismatch: {incompatible}')
        model.to(device).eval()
        metadata.update(preprocessing='Official hubconf.py aspect resize/pad/ImageNet transform',
                        input_hw=[616, 1064], checkpoint_missing_training_only=['depth_model.encoder.mask_token'],
                        camera='KITTI P_rect_02 focal length, official canonical-camera conversion')
        def predict(sample):
            rgb = np.asarray(Image.open(repo_path(sample['rgb'])).convert('RGB'))
            original_h, original_w = rgb.shape[:2]
            scale = min(616 / original_h, 1064 / original_w)
            rgb = cv2.resize(rgb, (int(original_w * scale), int(original_h * scale)))
            h, w = rgb.shape[:2]
            top, left = (616 - h) // 2, (1064 - w) // 2
            rgb = cv2.copyMakeBorder(rgb, top, 616-h-top, left, 1064-w-left,
                                     cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53])
            x = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()
            x = ((x - torch.tensor([123.675, 116.28, 103.53])[:, None, None]) /
                 torch.tensor([58.395, 57.12, 57.375])[:, None, None])[None].to(device)
            depth = model.inference({'input': x})[0].squeeze()[top:top+h, left:left+w]
            depth = depth * (sample['fx'] * scale / 1000.0)
            return depth.clamp_min(1e-6).reciprocal().float().cpu().numpy(), {'input_hw': [616, 1064]}
        return predict, metadata
    if kind == 'unidepth':
        from unidepth.models import UniDepthV2
        cfg = json.loads(repo_path(spec['model_config']).read_text())
        cfg['model']['pixel_encoder']['pretrained'] = None
        model = UniDepthV2(cfg)
        model.load_state_dict(torch.load(repo_path(spec['weights']), map_location='cpu',
                                         weights_only=True), strict=True)
        model.resolution_level = spec['resolution_level']
        model.to(device).eval()
        metadata.update(preprocessing='Official UniDepthV2.infer, uint8 RGB, learned camera',
                        resolution_level=spec['resolution_level'], strict_checkpoint_load=True)
        captured = {}
        model.pixel_encoder.register_forward_pre_hook(
            lambda module, args: captured.update(input_hw=list(args[0].shape[-2:])))
        def predict(sample):
            rgb = np.array(Image.open(repo_path(sample['rgb'])).convert('RGB'))
            x = torch.from_numpy(rgb).permute(2, 0, 1).to(device)
            depth = model.infer(x)['depth'].squeeze()
            return depth.clamp_min(1e-6).reciprocal().float().cpu().numpy(), dict(captured)
        return predict, metadata
    if kind == 'depthpro2':
        from depth_pro_2 import create_model_and_transforms
        old_cwd = Path.cwd()
        try:
            os.chdir(repo_path(spec['weights_cwd']))
            model, transform = create_model_and_transforms(spec['preset'], device=device)
        finally:
            os.chdir(old_cwd)
        metadata.update(preprocessing='Official native-resolution RGB transform, independent-image inference',
                        precision='bfloat16 backbone, float32 heads', preset=spec['preset'],
                        camera='KITTI P_rect_02 focal length')
        def predict(sample):
            rgb = np.array(Image.open(repo_path(sample['rgb'])).convert('RGB'))
            prediction = model.infer(transform(rgb), f_px=sample['fx'])
            depth = prediction['depth']
            return depth.reciprocal().float().cpu().numpy(), {'input_hw': list(rgb.shape[:2])}
        return predict, metadata
    raise ValueError(f'Unknown model kind: {kind}')


def infer_comparison(config, model_id, refresh=False):
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU inference requested but CUDA is unavailable')
    spec = config['models'][model_id]
    out = repo_path(config['output_dir']) / 'predictions' / model_id
    out.mkdir(parents=True, exist_ok=True)
    signature = {'spec': spec, 'samples': config['samples'],
                 'runner_sha256': file_sha256(__file__), 'checkpoints': {}}
    weights = repo_path(spec.get('weights', spec.get('weights_cwd', '.')))
    if weights.is_file():
        files = [weights]
    else:
        files = sorted(weights.glob('*.pth')) if spec['kind'] != 'depthpro2' else [
            repo_path(p) for p in spec['checkpoint_files']]
    signature['checkpoints'] = {str(p): file_sha256(p) for p in files}
    if spec.get('model_config'):
        signature['model_config_sha256'] = file_sha256(repo_path(spec['model_config']))
    if spec['kind'] == 'ours':
        from_config = weights / 'config.yaml'
        if not from_config.is_file():
            from_config = weights.parent / 'config.yaml'
        signature['saved_config_sha256'] = file_sha256(from_config)
        signature['base_checkpoint_sha256'] = file_sha256(
            REPO_ROOT / 'checkpoints' / f'depth_anything_v2_{spec["backbone"]}.pth')
    signature_path = out / 'input_manifest.json'
    if signature_path.exists() and not refresh:
        if json.loads(signature_path.read_text()) != signature:
            raise ValueError('Cached model inputs changed; choose a new output directory or --refresh')
        if all((out / (s['id'] + '.npy')).is_file() for s in config['samples']):
            print(f'Using complete verified cache: {model_id}', flush=True)
            return
    signature_path.write_text(json.dumps(signature, indent=2) + '\n')
    predict, metadata = build_predictor(spec, config['samples'], torch.device('cuda:0'))
    metadata.update(model_id=model_id, torch_version=torch.__version__,
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), samples=[])
    with torch.inference_mode():
        for sample in config['samples']:
            prediction, details = predict(sample)
            prediction = np.asarray(prediction, dtype=np.float32)
            if prediction.ndim != 2 or not np.isfinite(prediction).all() or prediction.min() < 0:
                raise ValueError(f'Invalid inverse depth for {model_id}/{sample["id"]}')
            target = out / (sample['id'] + '.npy')
            np.save(target, prediction)
            metadata['samples'].append(dict(id=sample['id'], shape=list(prediction.shape),
                min=float(prediction.min()), max=float(prediction.max()),
                prediction_sha256=file_sha256(target), **details))
            print(f'{model_id}: {len(metadata["samples"])}/{len(config["samples"])} {sample["id"]}', flush=True)
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


def display_inverse_depth(prediction, shape, percentiles):
    """One fixed display rule for every full image; crops reuse the full-image range."""
    prediction = cv2.resize(prediction, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(prediction, percentiles)
    if hi <= lo:
        raise ValueError('Constant predicted map cannot be normalized')
    return np.clip((prediction - lo) / (hi - lo), 0, 1), [float(lo), float(hi)]


def render_comparison(config, model_ids=None):
    """Render complete RGB + model sheets and a local, selectable HTML gallery."""
    import html
    from PIL import Image, ImageDraw, ImageFont
    models = model_ids or list(config['models'])
    out = repo_path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    panel_w, label_h = 1000, 38
    font_path = Path(plt.matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'
    font = ImageFont.truetype(str(font_path), 22)
    small_font = ImageFont.truetype(str(font_path), 17)
    cmap = plt.get_cmap(config['display']['colormap'])
    overview_images, html_rows = [], []
    for sample in config['samples']:
        rgb = np.array(Image.open(repo_path(sample['rgb'])).convert('RGB'))
        panel_h = round(panel_w * rgb.shape[0] / rgb.shape[1])
        panels = [('RGB', rgb)]
        stats[sample['id']] = {}
        for key in models:
            spec = config['models'][key]
            path = out / 'predictions' / key / (sample['id'] + '.npy')
            if not path.is_file():
                raise FileNotFoundError(f'Missing real prediction: {path}')
            normalized, limits = display_inverse_depth(np.load(path), rgb.shape[:2],
                                                       config['display']['percentiles'])
            panels.append((spec['label'], (cmap(normalized)[..., :3] * 255).astype(np.uint8)))
            stats[sample['id']][key] = {'inverse_depth_display_range': limits}
        columns = 3 if len(panels) == 9 else 2
        rows = (len(panels) + columns - 1) // columns
        sheet = Image.new('RGB', (panel_w * columns, (panel_h+label_h) * rows + 80), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), sample['id'] + ' | ' + sample['split_line'], fill='black', font=font)
        for i, (label, pixels) in enumerate(panels):
            x, y = i % columns * panel_w, 44 + i // columns * (panel_h+label_h)
            draw.text((x+12, y+6), label, fill='black', font=font)
            image = Image.fromarray(pixels).resize((panel_w, panel_h), Image.Resampling.BILINEAR)
            sheet.paste(image, (x, y+label_h))
        footer = 'Inverse depth: same per-image 2nd–98th percentile rule for all models. Brighter = nearer. No GT alignment.'
        draw.text((12, sheet.height-30), footer, fill='black', font=small_font)
        sheet.save(out / (sample['id'] + '.png'))
        # Matplotlib's PDF backend embeds the RGB raster losslessly; PIL's PDF
        # writer uses JPEG and can introduce artifacts around depth boundaries.
        fig = plt.figure(figsize=(sheet.width / 180, sheet.height / 180), dpi=180)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.asarray(sheet), interpolation='none')
        ax.axis('off')
        fig.savefig(out / (sample['id'] + '.pdf'), dpi=180)
        plt.close(fig)
        thumb = sheet.copy()
        thumb.thumbnail((640, 480))
        overview_images.append((sample['id'], thumb))
        html_rows.append(f'<section><h2>{html.escape(sample["id"])}</h2>'
            f'<a href="{sample["id"]}.png"><img loading="lazy" src="{sample["id"]}.png"></a>'
            f'<p><a href="{sample["id"]}.pdf">PDF</a> · {html.escape(sample["split_line"])}</p></section>')
    contact_row_h = max(thumb.height for _, thumb in overview_images) + 32
    contact = Image.new('RGB', (640*4, contact_row_h*((len(overview_images)+3)//4)), '#eeeeee')
    draw = ImageDraw.Draw(contact)
    for i, (name, thumb) in enumerate(overview_images):
        x, y = i % 4 * 640, i // 4 * contact_row_h
        draw.text((x+10, y+5), name, fill='black', font=small_font)
        contact.paste(thumb, (x, y+25))
    contact.save(out / 'overview.jpg', quality=94)
    choices = ''.join(f'<label><input type="checkbox" checked value="{html.escape(k)}">'
                      f'{html.escape(config["models"][k]["label"])}</label> ' for k in models)
    page = ('<!doctype html><meta charset="utf-8"><title>KITTI visual comparison</title>'
            '<style>body{font:16px system-ui;margin:24px;background:#eee}img{width:100%;max-width:1600px}'
            'label{display:inline-block;margin:8px}section{background:white;padding:16px;margin:24px 0}'
            'textarea{width:95%;height:80px}</style><h1>KITTI model comparison: 20 random test frames</h1>'
            '<p>All selected frames are included. Independent full-image inverse-depth percentile display; '
            'no GT alignment, smoothing, or sharpening. Model input resolutions differ; see manifest.</p>'
            '<p>Select the models to keep and copy the selection below. Re-render with --models and these IDs.</p>'
            + choices + '<textarea id="selection" readonly></textarea>' + ''.join(html_rows) +
            '<script>function update(){document.querySelector("#selection").value=JSON.stringify('
            '[...document.querySelectorAll("input:checked")].map(x=>x.value))}'
            'document.querySelectorAll("input").forEach(x=>x.onchange=update);update()</script>')
    (out / 'index.html').write_text(page)
    (out / 'display_ranges.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(f'Saved {len(config["samples"])} comparison sheets to {out}', flush=True)


def comparison_cli():
    parser = argparse.ArgumentParser(description='Reusable multi-model qualitative comparison')
    parser.add_argument('--config', required=True, help='JSON manifest with samples and model specs')
    parser.add_argument('--action', choices=['infer', 'render'], required=True)
    parser.add_argument('--model', help='One model ID for inference; isolate model imports per process')
    parser.add_argument('--models', nargs='+', help='Ordered subset to include when rendering')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    config = load_comparison_config(args.config)
    if args.action == 'infer':
        if args.model not in config['models']:
            parser.error('--model must name a model in the config')
        infer_comparison(config, args.model, args.refresh)
    else:
        render_comparison(config, args.models)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        comparison_cli()
    else:
        main()
