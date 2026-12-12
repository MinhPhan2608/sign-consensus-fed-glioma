"""Segmentation losses, 3D connected-component postprocessing, and physical-unit 3D metrics (Dice, HD95, ASSD)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def compute_class_weights_from_counts(counts: np.ndarray) -> np.ndarray:
    """Inverse square-root class frequency weights normalized to mean 1.0."""
    counts = np.asarray(counts, dtype=np.float64)
    freq = counts / max(counts.sum(), 1.0)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(freq, 1e-8))
    return (inv_sqrt / inv_sqrt.mean()).astype(np.float32)


def dice_ce_loss_2d(logits, targets, class_weights=None):
    """Combined 4-class Cross-Entropy + foreground soft Dice loss for 2D segmentation."""
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, targets, weight=class_weights)
    probs = torch.softmax(logits, dim=1)
    tgt_oh = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs[:, 1:] * tgt_oh[:, 1:]).sum(dim=dims)
    denom = probs[:, 1:].sum(dim=dims) + tgt_oh[:, 1:].sum(dim=dims)
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
    return 0.5 * ce + 0.5 * dice_loss


def dice_ce_loss_3d(logits, targets, class_weights=None):
    """Combined 4-class Cross-Entropy + foreground soft Dice loss for 3D segmentation."""
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, targets, weight=class_weights)
    probs = torch.softmax(logits, dim=1)
    tgt_oh = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    inter = (probs[:, 1:] * tgt_oh[:, 1:]).sum(dim=dims)
    denom = probs[:, 1:].sum(dim=dims) + tgt_oh[:, 1:].sum(dim=dims)
    dice_loss = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
    return 0.5 * ce + 0.5 * dice_loss


def ssl_masked_reconstruction_loss(pred, target, avail_orig, mim_mask, fg_mask):
    """Stage 1 self-supervised masked L1 + spatial gradient reconstruction loss."""
    import torch

    ch_valid = avail_orig.view(-1, 4, 1, 1)
    spatial_weight = (3.0 * mim_mask * fg_mask) + (1.0 * (1.0 - mim_mask) * fg_mask) + 0.1 * (1.0 - fg_mask)
    weight = ch_valid * spatial_weight
    l1_loss = (torch.abs(pred - target) * weight).sum() / weight.sum().clamp(min=1.0)

    dx_pred = pred[..., :, 1:] - pred[..., :, :-1]
    dx_tgt = target[..., :, 1:] - target[..., :, :-1]
    dy_pred = pred[..., 1:, :] - pred[..., :-1, :]
    dy_tgt = target[..., 1:, :] - target[..., :-1, :]
    w_dx = ch_valid * fg_mask[..., :, 1:]
    w_dy = ch_valid * fg_mask[..., 1:, :]
    grad_loss = (
        (torch.abs(dx_pred - dx_tgt) * w_dx).sum() / w_dx.sum().clamp(min=1.0)
        + (torch.abs(dy_pred - dy_tgt) * w_dy).sum() / w_dy.sum().clamp(min=1.0)
    ) * 0.5
    return l1_loss + 0.25 * grad_loss


def postprocess_3d_volume(
    pred_zhw: np.ndarray,
    second_lcc_min_voxels: int = 100,
    et_min_voxels: int = 40,
) -> np.ndarray:
    """
    Fast tight-bbox 3D connected-component postprocessing:
      1. Retain largest tumor component plus secondary components >= second_lcc_min_voxels.
      2. Relabel tiny ET (< et_min_voxels) to NC only if a substantial NC core exists;
         otherwise relabel to ED (class 3) to avoid false TC spikes on non-enhancing LGG.
    """
    out = pred_zhw.copy()
    tumor = out > 0
    if not np.any(tumor):
        return out

    coords = np.argwhere(tumor)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    sub = out[z0:z1, y0:y1, x0:x1]
    sub_tumor = sub > 0

    labeled, n_comp = ndimage.label(sub_tumor)
    if n_comp > 1:
        sizes = ndimage.sum(sub_tumor, labeled, index=np.arange(1, n_comp + 1))
        order = np.argsort(sizes)[::-1]
        keep_ids = {int(order[0] + 1)}
        for idx in order[1:]:
            if sizes[idx] >= second_lcc_min_voxels:
                keep_ids.add(int(idx + 1))
        keep_mask = np.isin(labeled, list(keep_ids))
        sub[~keep_mask] = 0

    et_mask = sub == 1
    et_cnt = int(et_mask.sum())
    if 0 < et_cnt < et_min_voxels:
        nc_cnt = int((sub == 2).sum())
        sub[et_mask] = 2 if nc_cnt >= et_min_voxels else 3

    out[z0:z1, y0:y1, x0:x1] = sub
    return out


def compute_binary_surface_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_zyx: tuple[float, float, float],
    compute_surface: bool = True,
    brats_penalty_mm: float = 373.13,
) -> dict[str, float]:
    """
    Compute BraTS binary Dice and exact physical-unit HD95 / ASSD (mm) using a tight 3D
    bounding-box crop around (pred_mask | gt_mask) with 1-voxel padding for 15x-30x speedup.
    Also returns BraTS-penalized `hd95_pen` / `assd_pen` (`373.13 mm` on false-negative or false-positive empty mismatch).
    """
    p_sum = int(pred_mask.sum())
    g_sum = int(gt_mask.sum())
    if p_sum == 0 and g_sum == 0:
        return {"dice": 1.0, "hd95": 0.0, "hd95_pen": 0.0, "assd": 0.0, "assd_pen": 0.0}
    if p_sum == 0 or g_sum == 0:
        return {
            "dice": 0.0,
            "hd95": float("nan"),
            "hd95_pen": brats_penalty_mm if compute_surface else float("nan"),
            "assd": float("nan"),
            "assd_pen": brats_penalty_mm if compute_surface else float("nan"),
        }

    inter = int(np.logical_and(pred_mask, gt_mask).sum())
    dice = float(2.0 * inter / (p_sum + g_sum))
    if not compute_surface:
        return {"dice": dice, "hd95": float("nan"), "hd95_pen": float("nan"), "assd": float("nan"), "assd_pen": float("nan")}

    union = np.logical_or(pred_mask, gt_mask)
    coords = np.argwhere(union)
    z0, y0, x0 = np.maximum(coords.min(axis=0) - 1, 0)
    z1, y1, x1 = np.minimum(coords.max(axis=0) + 2, pred_mask.shape)
    p_crop = pred_mask[z0:z1, y0:y1, x0:x1]
    g_crop = gt_mask[z0:z1, y0:y1, x0:x1]

    struct = ndimage.generate_binary_structure(3, 1)
    p_surf = np.logical_xor(p_crop, ndimage.binary_erosion(p_crop, structure=struct, border_value=0))
    g_surf = np.logical_xor(g_crop, ndimage.binary_erosion(g_crop, structure=struct, border_value=0))
    if not np.any(p_surf):
        p_surf = p_crop
    if not np.any(g_surf):
        g_surf = g_crop

    dt_g = ndimage.distance_transform_edt(~g_surf, sampling=spacing_zyx)
    dt_p = ndimage.distance_transform_edt(~p_surf, sampling=spacing_zyx)
    d_p2g = dt_g[p_surf]
    d_g2p = dt_p[g_surf]
    all_d = np.concatenate([d_p2g, d_g2p])
    hd95 = float(np.percentile(all_d, 95))
    assd = float(all_d.mean())
    return {"dice": dice, "hd95": hd95, "hd95_pen": hd95, "assd": assd, "assd_pen": assd}


def compute_brats_volume_metrics(
    pred_zhw: np.ndarray,
    gt_zhw: np.ndarray,
    spacing_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    compute_surface: bool = True,
) -> dict[str, float]:
    """
    Compute BraTS Standard Dice, Present-Only Subregion Dice, Present-Only Patient Mean
    (Pres-Mean), physical HD95 (mm), and ASSD (mm) for WT, TC, and ET.

    Canonical label encoding: 0=BG, 1=ET, 2=NC/NETC/RC, 3=ED/OE.
      - WT = (label > 0)
      - TC = (label == 1) | (label == 2)
      - ET = (label == 1)
    """
    p_wt, g_wt = pred_zhw > 0, gt_zhw > 0
    p_tc, g_tc = (pred_zhw == 1) | (pred_zhw == 2), (gt_zhw == 1) | (gt_zhw == 2)
    p_et, g_et = pred_zhw == 1, gt_zhw == 1

    m_wt = compute_binary_surface_metrics(p_wt, g_wt, spacing_zyx, compute_surface)
    m_tc = compute_binary_surface_metrics(p_tc, g_tc, spacing_zyx, compute_surface)
    m_et = compute_binary_surface_metrics(p_et, g_et, spacing_zyx, compute_surface)

    gt_wt_v, gt_tc_v, gt_et_v = int(g_wt.sum()), int(g_tc.sum()), int(g_et.sum())
    pres_vals = []
    if gt_wt_v > 0:
        pres_vals.append(m_wt["dice"])
    if gt_tc_v > 0:
        pres_vals.append(m_tc["dice"])
    if gt_et_v > 0:
        pres_vals.append(m_et["dice"])

    hd_vals = [v for v in (m_wt["hd95"], m_tc["hd95"], m_et["hd95"]) if not np.isnan(v)]
    assd_vals = [v for v in (m_wt["assd"], m_tc["assd"], m_et["assd"]) if not np.isnan(v)]

    # Strictly Present-Only boundary metrics (GT > 0 only; excludes 0.0 mm from empty-GT true negatives)
    pres_hd_vals = [
        v for g_v, v in ((gt_wt_v, m_wt["hd95"]), (gt_tc_v, m_tc["hd95"]), (gt_et_v, m_et["hd95"]))
        if g_v > 0 and not np.isnan(v)
    ]
    pres_hd_pen_vals = [
        v for g_v, v in ((gt_wt_v, m_wt["hd95_pen"]), (gt_tc_v, m_tc["hd95_pen"]), (gt_et_v, m_et["hd95_pen"]))
        if g_v > 0 and not np.isnan(v)
    ]
    all_hd_pen_vals = [v for v in (m_wt["hd95_pen"], m_tc["hd95_pen"], m_et["hd95_pen"]) if not np.isnan(v)]
    pres_assd_vals = [
        v for g_v, v in ((gt_wt_v, m_wt["assd"]), (gt_tc_v, m_tc["assd"]), (gt_et_v, m_et["assd"]))
        if g_v > 0 and not np.isnan(v)
    ]

    return {
        "WT_Dice": m_wt["dice"],
        "TC_Dice": m_tc["dice"],
        "ET_Dice": m_et["dice"],
        "Mean_Dice": float(np.mean([m_wt["dice"], m_tc["dice"], m_et["dice"]])),
        "Present_WT_Dice": m_wt["dice"] if gt_wt_v > 0 else float("nan"),
        "Present_TC_Dice": m_tc["dice"] if gt_tc_v > 0 else float("nan"),
        "Present_ET_Dice": m_et["dice"] if gt_et_v > 0 else float("nan"),
        "Present_Mean_Dice": float(np.mean(pres_vals)) if pres_vals else float("nan"),
        "WT_HD95": m_wt["hd95"],
        "TC_HD95": m_tc["hd95"],
        "ET_HD95": m_et["hd95"],
        "Mean_HD95": float(np.mean(hd_vals)) if hd_vals else float("nan"),
        "Mean_HD95_Pen": float(np.mean(all_hd_pen_vals)) if all_hd_pen_vals else float("nan"),
        "Present_Mean_HD95": float(np.mean(pres_hd_vals)) if pres_hd_vals else float("nan"),
        "Present_Mean_HD95_Pen": float(np.mean(pres_hd_pen_vals)) if pres_hd_pen_vals else float("nan"),
        "WT_ASSD": m_wt["assd"],
        "TC_ASSD": m_tc["assd"],
        "ET_ASSD": m_et["assd"],
        "Mean_ASSD": float(np.mean(assd_vals)) if assd_vals else float("nan"),
        "Present_Mean_ASSD": float(np.mean(pres_assd_vals)) if pres_assd_vals else float("nan"),
        "GT_WT_vox": gt_wt_v,
        "GT_TC_vox": gt_tc_v,
        "GT_ET_vox": gt_et_v,
        "Pred_WT_vox": int(p_wt.sum()),
        "Pred_TC_vox": int(p_tc.sum()),
        "Pred_ET_vox": int(p_et.sum()),
    }
