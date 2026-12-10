# Copyright Niantic 2021. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the ManyDepth licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

import numpy as np
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gps_scale_loss(predicted_motion, gps_motion, variant="robust_log", eps=1e-5, min_motion=.05,
                   *, filter_low_motion=True, log_residual_clip=5.0):
    """GPS supervision on [batch, previous/next] translation magnitudes.

    g2s_original reproduces the ratio penalty and directional reduction in
    https://github.com/NeurAI-Lab/G2S/blob/main/lossG2S.py . Only a denominator
    floor is added for zero predictions. Its published epoch weight is applied
    separately by gps_scale_loss_weight. The matched variant keeps our mask,
    directional averaging and schedule while using the ratio penalty.
    The log variant's motion gate and residual clipping can be disabled
    independently. Clipping bounds the error; it does not reject frame pairs.
    """
    if predicted_motion.ndim != 2 or predicted_motion.shape[1] != 2:
        raise ValueError("Expected predicted motion shaped [batch, 2]")
    if gps_motion.shape != predicted_motion.shape:
        raise ValueError("GPS and predicted motion shapes must match")
    if log_residual_clip is not None and (not math.isfinite(log_residual_clip) or log_residual_clip <= 0):
        raise ValueError('Log-residual clipping bound must be positive and finite, or None')
    predicted = predicted_motion.clamp_min(eps)
    gps = gps_motion.to(device=predicted.device, dtype=predicted.dtype)
    moving = gps > min_motion
    valid = moving
    if variant == "g2s_original":
        ratio = gps/predicted
        loss = (ratio-1).square().sum(dim=1).mean()
        scale = ratio.detach().mean()
    elif variant in {"robust_log", "g2s_ratio_matched"}:
        safe_gps = gps.clamp_min(eps)
        if variant == "robust_log":
            error = torch.log(predicted)-torch.log(safe_gps)
            if log_residual_clip is not None:
                error = error.clamp(-log_residual_clip, log_residual_clip)
        else:
            error = safe_gps/predicted-1
        valid = moving if filter_low_motion else torch.ones_like(moving)
        if valid.any().item():
            loss = error[valid].square().mean()
            scale = (safe_gps/predicted.detach())[valid].mean()
        else:
            # Keep the zero connected to the prediction graph for standalone
            # finite-gradient checks and training without moving GPS pairs.
            loss = predicted.sum()*0.
            scale = predicted.new_tensor(0.)
    else:
        raise ValueError(f"Unknown GPS loss variant: {variant}")
    return loss, scale, valid.float().mean()


def gps_scale_loss_weight(variant, epoch, num_epochs, curriculum_weight, fixed=False):
    """Effective GPS multiplier; keep the completed robust-log recipe unchanged."""
    if fixed:
        return 1.
    if variant == "g2s_original":
        return math.exp(epoch-num_epochs+1)
    if variant in {"robust_log", "g2s_ratio_matched"}:
        return .5*curriculum_weight
    raise ValueError(f"Unknown GPS loss variant: {variant}")


def disp_to_depth(disp, max_depth):
    min_disp = 1.0 / max_depth
    scaled_disp = disp.clamp_min(min_disp)
    depth = 1.0 / scaled_disp
    return scaled_disp, depth


def transformation_from_parameters(axisangle, translation, invert=False):
    """Convert the network's (axisangle, translation) output into a 4x4 matrix
    """
    R = rot_from_axisangle(axisangle)
    t = translation.clone()

    if invert:
        R = R.transpose(1, 2)
        t *= -1

    T = get_translation_matrix(t)

    if invert:
        M = torch.matmul(R, T)
    else:
        M = torch.matmul(T, R)

    return M


def get_translation_matrix(translation_vector):
    """Convert a translation vector into a 4x4 transformation matrix
    """
    T = torch.zeros(translation_vector.shape[0], 4, 4).to(device=translation_vector.device)

    t = translation_vector.contiguous().view(-1, 3, 1)

    T[:, 0, 0] = 1
    T[:, 1, 1] = 1
    T[:, 2, 2] = 1
    T[:, 3, 3] = 1
    T[:, :3, 3, None] = t

    return T


def rot_from_axisangle(vec):
    """Convert an axisangle rotation into a 4x4 transformation matrix
    (adapted from https://github.com/Wallacoloo/printipi)
    Input 'vec' has to be Bx1x3
    """
    angle = torch.norm(vec, 2, 2, True)
    axis = vec / (angle + 1e-7)

    ca = torch.cos(angle)
    sa = torch.sin(angle)
    C = 1 - ca

    x = axis[..., 0].unsqueeze(1)
    y = axis[..., 1].unsqueeze(1)
    z = axis[..., 2].unsqueeze(1)

    xs = x * sa
    ys = y * sa
    zs = z * sa
    xC = x * C
    yC = y * C
    zC = z * C
    xyC = x * yC
    yzC = y * zC
    zxC = z * xC

    rot = torch.zeros((vec.shape[0], 4, 4)).to(device=vec.device)

    rot[:, 0, 0] = torch.squeeze(x * xC + ca)
    rot[:, 0, 1] = torch.squeeze(xyC - zs)
    rot[:, 0, 2] = torch.squeeze(zxC + ys)
    rot[:, 1, 0] = torch.squeeze(xyC + zs)
    rot[:, 1, 1] = torch.squeeze(y * yC + ca)
    rot[:, 1, 2] = torch.squeeze(yzC - xs)
    rot[:, 2, 0] = torch.squeeze(zxC - ys)
    rot[:, 2, 1] = torch.squeeze(yzC + xs)
    rot[:, 2, 2] = torch.squeeze(z * zC + ca)
    rot[:, 3, 3] = 1

    return rot


class ConvBlock(nn.Module):
    """Layer to perform a convolution followed by ELU
    """

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.conv = Conv3x3(in_channels, out_channels)
        self.nonlin = nn.ELU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.nonlin(out)
        return out


class Conv3x3(nn.Module):
    """Layer to pad and convolve input
    """

    def __init__(self, in_channels, out_channels, use_refl=True):
        super(Conv3x3, self).__init__()

        if use_refl:
            self.pad = nn.ReflectionPad2d(1)
        else:
            self.pad = nn.ZeroPad2d(1)
        self.conv = nn.Conv2d(int(in_channels), int(out_channels), 3)

    def forward(self, x):
        out = self.pad(x)
        out = self.conv(out)
        return out


class BackprojectDepth(nn.Module):
    """Layer to transform a depth image into a point cloud
    """

    def __init__(self, batch_size, height, width):
        super(BackprojectDepth, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width

        meshgrid = np.meshgrid(range(self.width), range(self.height), indexing='xy')
        self.id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
        self.id_coords = nn.Parameter(torch.from_numpy(self.id_coords),
                                      requires_grad=False)

        self.ones = nn.Parameter(torch.ones(self.batch_size, 1, self.height * self.width),
                                 requires_grad=False)

        self.pix_coords = torch.unsqueeze(torch.stack(
            [self.id_coords[0].view(-1), self.id_coords[1].view(-1)], 0), 0)
        self.pix_coords = self.pix_coords.repeat(batch_size, 1, 1)
        self.pix_coords = nn.Parameter(torch.cat([self.pix_coords, self.ones], 1),
                                       requires_grad=False)

    def forward(self, depth, inv_K):
        batch_size = depth.shape[0]
        pix_coords = self.pix_coords[:batch_size]
        ones = self.ones[:batch_size]
        cam_points = torch.matmul(inv_K[:, :3, :3], pix_coords)
        cam_points = depth.view(batch_size, 1, -1) * cam_points
        cam_points = torch.cat([cam_points, ones], 1)

        return cam_points


class Project3D(nn.Module):
    """Layer which projects 3D points into a camera with intrinsics K and at position T
    """

    def __init__(self, batch_size, height, width, eps=1e-7):
        super(Project3D, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.eps = eps

    def forward(self, points, K, T):
        batch_size = points.shape[0]
        P = torch.matmul(K, T)[:, :3, :]

        cam_points = torch.matmul(P, points)

        pix_coords = cam_points[:, :2, :] / (cam_points[:, 2, :].unsqueeze(1) + self.eps)
        pix_coords = pix_coords.view(batch_size, 2, self.height, self.width)
        pix_coords = pix_coords.permute(0, 2, 3, 1)
        pix_coords[..., 0] /= self.width - 1
        pix_coords[..., 1] /= self.height - 1
        pix_coords = (pix_coords - 0.5) * 2
        return pix_coords


def upsample(x):
    """Upsample input tensor by a factor of 2
    """
    return F.interpolate(x, scale_factor=2, mode="nearest")


def get_smooth_loss(disp, img):
    """Computes the smoothness loss for a disparity image
    The color image is used for edge-aware smoothness
    """
    grad_disp_x = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
    grad_disp_y = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])

    grad_img_x = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True)
    grad_img_y = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True)

    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)

    return grad_disp_x.mean() + grad_disp_y.mean()

def get_smooth_disparity_loss(disp1, disp2):
    """Computes the smoothness loss for a disparity image
    The color image is used for edge-aware smoothness
    """
    
    grad_disp1_x = torch.abs(disp1[:, :, :, :-1] - disp1[:, :, :, 1:])
    grad_disp1_y = torch.abs(disp1[:, :, :-1, :] - disp1[:, :, 1:, :])

    grad_disp2_x = torch.abs(disp2[:, :, :, :-1] - disp2[:, :, :, 1:])
    grad_disp2_y = torch.abs(disp2[:, :, :-1, :] - disp2[:, :, 1:, :])

    grad_disp1_x *= torch.exp(-grad_disp2_x)
    grad_disp1_y *= torch.exp(-grad_disp2_y)

    return grad_disp1_x.mean() + grad_disp1_y.mean()


def get_smooth_disparity_loss2(multi_depth, mono_depth):
    # Normalize depths per sample in the batch
    batch_size = multi_depth.shape[0]
    multi_depth_norm = (multi_depth - multi_depth.view(batch_size, -1).mean(dim=1).view(batch_size, 1, 1, 1)) / (multi_depth.view(batch_size, -1).std(dim=1).view(batch_size, 1, 1, 1) + 1e-6)
    mono_depth_norm = (mono_depth - mono_depth.view(batch_size, -1).mean(dim=1).view(batch_size, 1, 1, 1)) / (mono_depth.view(batch_size, -1).std(dim=1).view(batch_size, 1, 1, 1) + 1e-6)

    # Compute gradients
    grad_multi_x = multi_depth_norm[:, :, :, 1:] - multi_depth_norm[:, :, :, :-1]
    grad_multi_y = multi_depth_norm[:, :, 1:, :] - multi_depth_norm[:, :, :-1, :]
    grad_mono_x = mono_depth_norm[:, :, :, 1:] - mono_depth_norm[:, :, :, :-1]
    grad_mono_y = mono_depth_norm[:, :, 1:, :] - mono_depth_norm[:, :, :-1, :]

    # Compute loss
    loss_x = torch.abs(grad_multi_x - grad_mono_x)
    loss_y = torch.abs(grad_multi_y - grad_mono_y)

    # Average over batch and spatial dimensions
    return loss_x.mean() + loss_y.mean()

class SSIM(nn.Module):
    """Layer to compute the SSIM loss between a pair of images
    """

    def __init__(self):
        super(SSIM, self).__init__()
        self.mu_x_pool = nn.AvgPool2d(3, 1)
        self.mu_y_pool = nn.AvgPool2d(3, 1)
        self.sig_x_pool = nn.AvgPool2d(3, 1)
        self.sig_y_pool = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)

        self.refl = nn.ReflectionPad2d(1)

        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x, y):
        x = self.refl(x)
        y = self.refl(y)

        mu_x = self.mu_x_pool(x)
        mu_y = self.mu_y_pool(y)

        sigma_x = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y

        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)

        return torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1)


def compute_depth_errors(gt, pred):
    """Computation of error metrics between predicted and ground truth depths
    """
    thresh = torch.max((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).float().mean()
    a2 = (thresh < 1.25 ** 2).float().mean()
    a3 = (thresh < 1.25 ** 3).float().mean()

    rmse = (gt - pred) ** 2
    rmse = torch.sqrt(rmse.mean())

    rmse_log = (torch.log(gt) - torch.log(pred)) ** 2
    rmse_log = torch.sqrt(rmse_log.mean())

    abs_rel = torch.mean(torch.abs(gt - pred) / gt)

    sq_rel = torch.mean((gt - pred) ** 2 / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3
