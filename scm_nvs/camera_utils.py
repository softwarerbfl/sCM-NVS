# SPDX-License-Identifier: Apache-2.0
# Adapted from FrameCrafter (szqwu/FrameCrafter) and DiffSynth-Studio.
# Modified for the fixed six-camera input, crop and target convention of sCM-NVS.
"""Preprocess the images and cameras in a FrameCrafter scene."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


WIDTH, HEIGHT = 832, 480
N_INPUTS = 6


def _crop_geometry(width, height):
    scale = max(WIDTH / width, HEIGHT / height)
    size = round(width * scale), round(height * scale)
    return scale, size, (size[0] - WIDTH) / 2, (size[1] - HEIGHT) / 2


def _load_image(path):
    with Image.open(path) as image:
        size = image.size
        _, resized, x, y = _crop_geometry(*size)
        image = image.convert("RGB").resize(resized, Image.Resampling.BILINEAR)
        x, y = int(x), int(y)
        crop = image.crop((x, y, x + WIDTH, y + HEIGHT))
        return torch.from_numpy(np.array(crop)).permute(2, 0, 1).contiguous(), size


def _intrinsics_at_model_size(intrinsics, sizes):
    # Keep the continuous crop center even when the resized width is odd.
    result = []
    for k, (w, h) in zip(intrinsics, sizes):
        scale, _, x, y = _crop_geometry(float(w), float(h))
        result.append(
            [
                [k[0, 0] * scale, 0, k[0, 2] * scale - x],
                [0, k[1, 1] * scale, k[1, 2] * scale - y],
                [0, 0, 1],
            ]
        )
    return torch.tensor(result, dtype=torch.float32)


def prepare_raymap(w2c, intrinsics):
    """Express Plücker rays in a target-centered OpenCV coordinate frame."""
    c2w = torch.linalg.inv(w2c)
    rotations, centers = c2w[:, :3, :3], c2w[:, :3, 3]
    align = rotations[-1].T
    centers = (align @ (centers - centers[-1]).unsqueeze(-1)).squeeze(-1)
    centers = centers / centers.norm(dim=-1).mean().clamp_min(1e-12)

    x, y = torch.meshgrid(torch.arange(WIDTH), torch.arange(HEIGHT), indexing="xy")
    pixels = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=-1)
    rays = torch.einsum("nij,hwj->nhwi", intrinsics.inverse(), pixels)
    rays = torch.einsum("nij,nhwj->nhwi", align @ rotations, rays)
    # Match the two normalization passes in the reference camera pipeline.
    directions = F.normalize(F.normalize(rays, dim=-1), dim=-1)
    moments = torch.linalg.cross(centers[:, None, None], directions)
    features = torch.cat([directions, moments], dim=-1).permute(0, 3, 1, 2)
    return F.pixel_unshuffle(features, 8)


def load_scene(images: list[Path], poses_npz: Path):
    """Read six RGB images and seven cameras, with the target camera last."""
    if len(images) != N_INPUTS:
        raise ValueError(f"Expected {N_INPUTS} input images in camera order")
    frames, sizes = zip(*(_load_image(path) for path in images))
    with np.load(poses_npz, allow_pickle=False) as scene:
        poses = np.asarray(scene["w2c_poses"], dtype=np.float32)
        intrinsics = np.asarray(scene["intrinsics"], dtype=np.float64)
        if poses.shape != (7, 4, 4) or intrinsics.shape != (7, 3, 3):
            raise ValueError("Expected w2c_poses (7,4,4) and intrinsics (7,3,3)")
        if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
            raise ValueError("Camera matrices must be finite")
        if not np.allclose(poses[:, 3], [0, 0, 0, 1]) or np.any(
            np.abs(np.linalg.det(poses)) < 1e-8
        ):
            raise ValueError("Expected invertible homogeneous world-to-camera matrices")
        if (intrinsics[:, (0, 1), (0, 1)] <= 0).any() or not np.allclose(
            intrinsics[:, 2], [0, 0, 1]
        ):
            raise ValueError("Use pixel-space focal lengths and the last row [0, 0, 1]")
        if not np.allclose(intrinsics[:, (0, 1), (1, 0)], 0):
            raise ValueError("Only zero-skew pinhole cameras are supported")
        if "num_context" in scene and scene["num_context"].item() != N_INPUTS:
            raise ValueError("num_context must be 6")
        # If orig_wh is omitted the target uses the first image's native size.
        wh = np.asarray(scene["orig_wh"]) if "orig_wh" in scene else np.array([*sizes, sizes[0]])
        if wh.shape != (7, 2) or not np.isfinite(wh).all() or (wh <= 0).any():
            raise ValueError("orig_wh must contain seven positive (width, height) pairs")
        if not np.array_equal(wh[:N_INPUTS], sizes):
            raise ValueError("orig_wh does not match the input images in the specified order")
    k = _intrinsics_at_model_size(intrinsics, wh)
    return torch.stack(frames), prepare_raymap(torch.from_numpy(poses), k)
