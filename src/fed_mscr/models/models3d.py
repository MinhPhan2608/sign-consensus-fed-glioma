"""3D SOTA Segmentation Backbones (MONAI SegResNet, SwinUNETR, and Pretrained BraTS Bundle)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MONAI_BRATS_REPO = "MONAI/brats_mri_segmentation"
MONAI_CH_ORDER = [2, 1, 3, 0]  # Canonical [FLAIR, T1, T1ce, T2] -> MONAI [T1ce, T1, T2, FLAIR]


def build_segresnet_3d(in_channels: int = 8, out_channels: int = 4, init_filters: int = 16) -> nn.Module:
    """Build 8-channel 3D SegResNet (4.70M parameters) for Stage 4 benchmarking."""
    from monai.networks.nets import SegResNet

    return SegResNet(
        spatial_dims=3,
        init_filters=init_filters,
        in_channels=in_channels,
        out_channels=out_channels,
        dropout_prob=0.2,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
    )


def build_swinunetr_3d(
    in_channels: int = 8,
    out_channels: int = 4,
    feature_size: int = 24,
    patch_size_dhw: tuple[int, int, int] = (96, 128, 128),
) -> nn.Module:
    """Build 8-channel 3D SwinUNETR (15.71M parameters) for Stage 4 benchmarking."""
    from monai.networks.nets import SwinUNETR

    try:
        return SwinUNETR(
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=True,
        )
    except TypeError:
        return SwinUNETR(
            img_size=patch_size_dhw,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=True,
        )


def load_monai_pretrained_brats_segresnet3d(
    device: torch.device | str = "cpu",
    repo_id: str = MONAI_BRATS_REPO,
) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """Download and strictly load official pretrained 4-channel 3D BraTS SegResNet from MONAI."""
    from huggingface_hub import hf_hub_download
    from monai.networks.nets import SegResNet

    ckpt_fp = hf_hub_download(repo_id=repo_id, filename="models/model.pt", repo_type="model")
    net_cfg = {
        "spatial_dims": 3,
        "init_filters": 16,
        "in_channels": 4,
        "out_channels": 3,
        "dropout_prob": 0.2,
        "blocks_down": (1, 2, 2, 4),
        "blocks_up": (1, 1, 1),
    }
    try:
        inf_fp = hf_hub_download(repo_id=repo_id, filename="configs/inference.json", repo_type="model")
        inf_j = json.loads(Path(inf_fp).read_text(encoding="utf-8"))
        nd = inf_j.get("network_def", {})
        for key in ("spatial_dims", "init_filters", "in_channels", "out_channels", "dropout_prob", "blocks_down", "blocks_up"):
            if key in nd:
                net_cfg[key] = tuple(nd[key]) if isinstance(nd[key], list) else nd[key]
    except Exception:
        pass

    model = SegResNet(**net_cfg).to(device)
    raw_sd = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
        raw_sd = raw_sd["state_dict"]
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in raw_sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    cpu_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return model, cpu_sd


def prep_monai_4ch_xyz(img_zchw: np.ndarray, avail_flair_t1_t1ce_t2: list[float]) -> np.ndarray:
    """Convert canonical [Z, 4, X, Y] (FLAIR, T1, T1ce, T2) to MONAI [4, X, Y, Z] (T1ce, T1, T2, FLAIR) with nonzero z-score."""
    img_m = img_zchw[:, MONAI_CH_ORDER, :, :].astype(np.float32)
    x_cxyz = np.transpose(img_m, (1, 2, 3, 0)).copy()
    av_monai = [float(avail_flair_t1_t1ce_t2[i]) for i in MONAI_CH_ORDER]
    for c in range(4):
        if av_monai[c] < 0.5:
            x_cxyz[c].fill(0.0)
        else:
            nz = x_cxyz[c] > 0.0
            if np.any(nz):
                vals = x_cxyz[c][nz]
                mu, sd = float(vals.mean()), float(vals.std())
                x_cxyz[c][nz] = (vals - mu) / max(sd, 1e-6)
    return x_cxyz


def monai_3ch_logits_to_pred_zhw(logits_3xyz: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert MONAI 3-channel BraTS sigmoid logits [3 (TC, WT, ET), X, Y, Z] into canonical [Z, X, Y] labels {0,1,2,3}."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_3xyz, -20.0, 20.0)))
    tc = probs[0] >= threshold
    wt = probs[1] >= threshold
    et = probs[2] >= threshold
    pred_xyz = np.zeros(wt.shape, dtype=np.uint8)
    pred_xyz[wt] = 3  # ED / OE
    pred_xyz[tc] = 2  # NC
    pred_xyz[et] = 1  # ET
    return np.transpose(pred_xyz, (2, 0, 1))
