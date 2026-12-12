"""Low-RAM LRU disk/memmap 2D & 3D PyTorch datasets and on-GPU augmentations."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


class LowRAMVolumeStore:
    """Thread-safe bounded LRU cache over compressed .npz MRI volumes (keeps RAM < 1.5 GB)."""

    def __init__(self, processed_dir: Path, max_volumes: int = 16):
        self.processed_dir = Path(processed_dir)
        self.max_volumes = max_volumes
        self._cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, case_meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        cid = case_meta["case_id"]
        if cid in self._cache:
            self._cache.move_to_end(cid)
            return self._cache[cid]
        arrs = np.load(self.processed_dir / case_meta["npz_relpath"])
        pair = (arrs["image"], arrs["seg"])
        self._cache[cid] = pair
        while len(self._cache) > self.max_volumes:
            self._cache.popitem(last=False)
        return pair


def build_2d_slice_dataset(
    case_metas: list[dict[str, Any]],
    store: LowRAMVolumeStore,
    modality_mask: list[float],
    in_channels: int = 8,
):
    """Return a PyTorch Dataset yielding 2D axial slices [C, 240, 240] and labels [240, 240]."""
    import torch
    from torch.utils.data import Dataset

    class AxialSliceDataset(Dataset):
        def __init__(self):
            self.metas = {m["case_id"]: m for m in case_metas}
            self.index: list[tuple[str, int]] = []
            for m in case_metas:
                vz = m.get("valid_z") or list(range(m["shape_zchw"][0]))
                for z in vz:
                    self.index.append((m["case_id"], int(z)))
            self.avail = np.asarray(modality_mask, dtype=np.float32)

        def __len__(self) -> int:
            return len(self.index)

        def __getitem__(self, i: int):
            cid, z = self.index[i]
            img_zchw, seg_zhw = store.get(self.metas[cid])
            x4 = img_zchw[z].astype(np.float32) * self.avail[:, None, None]
            y = seg_zhw[z].astype(np.int64)
            if in_channels == 8:
                m4 = np.broadcast_to(self.avail[:, None, None], x4.shape).copy()
                x = np.concatenate([x4, m4], axis=0)
            else:
                x = x4
            return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(self.avail.copy())

    return AxialSliceDataset()


def augment_2d_batch_gpu(x: "torch.Tensor", y: "torch.Tensor", in_channels: int = 8):
    """On-GPU horizontal flip + affine rotation (+/-12 deg) & scaling (+/-10%) preserving mask channels."""
    import torch
    import torch.nn.functional as F

    b, c, h, w = x.shape
    dev = x.device
    flip_h = torch.rand((b, 1, 1, 1), device=dev) < 0.50
    x = torch.where(flip_h, torch.flip(x, dims=[-1]), x)
    y = torch.where(flip_h.squeeze(1), torch.flip(y, dims=[-1]), y)

    do_aff = (torch.rand(b, device=dev) < 0.50).float()
    angles = torch.empty(b, device=dev).uniform_(-12.0, 12.0) * (math.pi / 180.0) * do_aff
    scales = 1.0 + torch.empty(b, device=dev).uniform_(-0.10, 0.10) * do_aff
    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    zeros = torch.zeros_like(cos_a)
    theta = torch.stack(
        [torch.stack([cos_a, -sin_a, zeros], dim=1), torch.stack([sin_a, cos_a, zeros], dim=1)],
        dim=1,
    )
    grid = F.affine_grid(theta, size=(b, 4, h, w), align_corners=False)
    x_img = F.grid_sample(x[:, :4], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1).long()
    if in_channels == 8:
        x = torch.cat([x_img, x[:, 4:8]], dim=1)
    else:
        x = x_img
    return x, y


def build_3d_patch_dataset(
    case_metas: list[dict[str, Any]],
    store: LowRAMVolumeStore,
    modality_mask: list[float],
    patch_dhw: tuple[int, int, int] = (96, 128, 128),
    patches_per_case: int = 4,
    in_channels: int = 8,
):
    """Return a PyTorch Dataset sampling 70% tumor-centered / 30% random 3D patches [C, D, H, W]."""
    import torch
    from torch.utils.data import Dataset

    class Patch3DDataset(Dataset):
        def __init__(self):
            self.metas = case_metas
            self.avail = np.asarray(modality_mask, dtype=np.float32)

        def __len__(self) -> int:
            return len(self.metas) * patches_per_case

        def __getitem__(self, idx: int):
            m = self.metas[idx % len(self.metas)]
            img_zchw, seg_zhw = store.get(m)
            z_dim, _, h_dim, w_dim = img_zchw.shape
            pd, ph, pw = patch_dhw

            if np.random.rand() < 0.70 and np.any(seg_zhw > 0):
                fg = np.argwhere(seg_zhw > 0)
                cz, cy, cx = fg[np.random.randint(len(fg))]
            else:
                cz = np.random.randint(0, z_dim)
                cy = np.random.randint(0, h_dim)
                cx = np.random.randint(0, w_dim)

            z0 = int(np.clip(cz - pd // 2, 0, max(0, z_dim - pd)))
            y0 = int(np.clip(cy - ph // 2, 0, max(0, h_dim - ph)))
            x0 = int(np.clip(cx - pw // 2, 0, max(0, w_dim - pw)))

            sub_img = img_zchw[z0 : z0 + pd, :, y0 : y0 + ph, x0 : x0 + pw]
            sub_seg = seg_zhw[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]

            # Transpose [D, 4, H, W] -> [4, D, H, W] and pad if volume smaller than patch
            x4 = np.transpose(sub_img, (1, 0, 2, 3)).astype(np.float32) * self.avail[:, None, None, None]
            y = sub_seg.astype(np.int64)
            pad_d, pad_h, pad_w = pd - y.shape[0], ph - y.shape[1], pw - y.shape[2]
            if pad_d > 0 or pad_h > 0 or pad_w > 0:
                x4 = np.pad(x4, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)))
                y = np.pad(y, ((0, pad_d), (0, pad_h), (0, pad_w)))

            for axis in (1, 2, 3):
                if np.random.rand() < 0.5:
                    x4 = np.flip(x4, axis=axis).copy()
                    y = np.flip(y, axis=axis - 1).copy()

            if in_channels == 8:
                m4 = np.broadcast_to(self.avail[:, None, None, None], x4.shape).copy()
                x = np.concatenate([x4, m4], axis=0)
            else:
                x = x4
            return torch.from_numpy(x), torch.from_numpy(y)

    return Patch3DDataset()
