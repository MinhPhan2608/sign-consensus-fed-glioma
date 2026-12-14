"""
Federated server-side aggregation methods for heterogeneous missing-modality MRI adaptation:
  1. FedWeightedAvg
  2. FedProx (local proximal penalty + patient-weighted FedAvg)
  3. Fed_TaskArithmetic
  4. Fed_TIES (uniform magnitude-trimmed sign-consensus merging)
  5. Fed_DARE
  6. Fed_ModConsist (local modality-consistency regularization + patient-weighted FedAvg)
  7. FedAvg_ModDrop (local random modality dropout + patient-weighted FedAvg)
  8. Fed_OPCM_Tuned (denoised EMA-subspace layer-aware OPCM, unconfounded by stem gating)
  9. Fed_MSCR (8-ch modality-aware stem-gated sign-consensus merging)
 10. StemGateOnly (8-ch modality-aware stem gating without body trimming)
 11. FedMEMA_Style (8-ch stem gating + bottleneck cosine anchor regularization)
 12. Fed_MHCM_Proposed (hierarchical Enc/Dec ablation variant)
"""

from __future__ import annotations

import torch


def _is_bn_or_non_float(name: str, tensor: torch.Tensor) -> bool:
    return (not torch.is_floating_point(tensor)) or any(
        tok in name for tok in ("running_mean", "running_var", "num_batches_tracked")
    )


def _apply_stem_gating(
    k: str,
    g_t: torch.Tensor,
    deltas: list[torch.Tensor],
    weights: list[float],
    client_masks: list[list[float]],
    use_sign_consensus: bool = False,
    top_k: float = 0.25,
) -> torch.Tensor | None:
    """
    Modality-Aware 8-Channel Stem Gating:
    For stem.weight [out_ch, 8, 3, 3] and each MRI modality m in {0..3}, aggregate both
    image channel m and paired binary availability mask channel m+4 strictly across active
    hospitals possessing modality m (avail[m] > 0.5).
    When `use_sign_consensus=True`, applies magnitude-trimmed sign-consensus
    over active modality-m clients rather than untrimmed averaging (important for shared T1ce).
    """
    if k != "stem.weight" or g_t.ndim != 4 or g_t.shape[1] != 8:
        return None
    agg_delta = torch.zeros_like(g_t)
    for m in range(4):
        idx_m = [i for i, cm in enumerate(client_masks) if cm[m] > 0.5]
        if not idx_m:
            continue
        w_sum = sum(weights[i] for i in idx_m)
        if w_sum <= 0.0:
            continue
        norm_w_m = [weights[i] / w_sum for i in idx_m]
        if use_sign_consensus and len(idx_m) >= 2:
            d_img = [deltas[i][:, m, :, :] for i in idx_m]
            d_msk = [deltas[i][:, m + 4, :, :] for i in idx_m]
            agg_delta[:, m, :, :] = _sign_consensus_delta(d_img, norm_w_m, top_k=top_k, weighted=True)
            agg_delta[:, m + 4, :, :] = _sign_consensus_delta(d_msk, norm_w_m, top_k=top_k, weighted=True)
        else:
            for i, w_i in zip(idx_m, norm_w_m):
                agg_delta[:, m, :, :] += w_i * deltas[i][:, m, :, :]
                agg_delta[:, m + 4, :, :] += w_i * deltas[i][:, m + 4, :, :]
    return g_t + agg_delta


def _sign_consensus_delta(
    deltas: list[torch.Tensor],
    weights: list[float],
    top_k: float = 0.30,
    weighted: bool = True,
) -> torch.Tensor:
    """Magnitude-trimmed sign-consensus disjoint mean across client task vectors."""
    trimmed = []
    for d in deltas:
        if top_k < 1.0 and d.numel() > 16:
            flat = d.abs().reshape(-1)
            keep_n = max(1, int(flat.numel() * top_k))
            thresh = torch.kthvalue(flat, max(1, flat.numel() - keep_n + 1)).values
            trimmed.append(torch.where(d.abs() >= thresh, d, torch.zeros_like(d)))
        else:
            trimmed.append(d)

    weighted_sum = torch.zeros_like(deltas[0])
    for d_t, w in zip(trimmed, weights):
        weighted_sum += (w if weighted else 1.0) * d_t
    elected_sign = torch.sign(weighted_sum)

    num = torch.zeros_like(deltas[0])
    den = torch.zeros_like(deltas[0])
    for d_t, w in zip(trimmed, weights):
        agree = (torch.sign(d_t) == elected_sign) & (d_t != 0)
        coeff = w if weighted else 1.0
        num += torch.where(agree, coeff * d_t, torch.zeros_like(d_t))
        den += torch.where(agree, torch.full_like(d_t, coeff), torch.zeros_like(d_t))

    return torch.where(den > 0, num / den.clamp(min=1e-12), torch.zeros_like(num))


def aggregate_fedavg(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    preserve_bn_buffers: bool = True,
) -> dict[str, torch.Tensor]:
    """Patient-weighted Federated Averaging (also server step for FedProx & Fed_ModConsist)."""
    out = {}
    for k, g_t in global_sd.items():
        if preserve_bn_buffers and _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        if not torch.is_floating_point(g_t):
            out[k] = g_t.clone()
            continue
        acc = torch.zeros_like(g_t, dtype=torch.float32)
        for sd, w in zip(client_sds, weights):
            acc += w * sd[k].float()
        out[k] = acc.to(g_t.dtype)
    return out


def aggregate_task_arithmetic(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    scale: float = 0.75,
) -> dict[str, torch.Tensor]:
    """Task Arithmetic merging: theta_new = theta_old + scale * sum_k w_k * delta_k."""
    out = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        delta = sum(w * (sd[k].float() - g_f) for sd, w in zip(client_sds, weights))
        out[k] = (g_f + scale * delta).to(g_t.dtype)
    return out


def aggregate_ties(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    top_k: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Federated TIES-Merging: Trim -> Elect Sign -> Disjoint Mean."""
    out = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        deltas = [sd[k].float() - g_f for sd in client_sds]
        agg = _sign_consensus_delta(deltas, weights, top_k=top_k, weighted=True)
        out[k] = (g_f + agg).to(g_t.dtype)
    return out


def aggregate_dare(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    drop_rate: float = 0.25,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Federated DARE: Random Bernoulli delta drop with 1/(1-p) rescaling."""
    keep_p = max(1e-3, 1.0 - drop_rate)
    out = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        acc = torch.zeros_like(g_f)
        for sd, w in zip(client_sds, weights):
            d = sd[k].float() - g_f
            mask = (torch.rand(d.shape, generator=generator, device=d.device) < keep_p).float()
            acc += w * (d * mask / keep_p)
        out[k] = (g_f + acc).to(g_t.dtype)
    return out


def aggregate_mscr(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    client_masks: list[list[float]],
    top_k: float = 0.25,
    stem_gating: bool = True,
    use_sign_consensus: bool = True,
    stem_sign_consensus: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Fed-MSCR (Modality-Aware Stem-Gated Sign-Consensus Merging):
      1. 8-channel modality-aware stem gating on stem.weight (optionally preserving
         sign-consensus trimming on shared-modality stem channels when `stem_sign_consensus=True`).
      2. Uniform magnitude-trimmed sign-consensus merging on body layers.
    """
    out = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        deltas = [sd[k].float() - g_f for sd in client_sds]

        if stem_gating:
            gated = _apply_stem_gating(
                k, g_f, deltas, weights, client_masks,
                use_sign_consensus=(use_sign_consensus and stem_sign_consensus),
                top_k=top_k,
            )
            if gated is not None:
                out[k] = gated.to(g_t.dtype)
                continue

        if use_sign_consensus:
            agg = _sign_consensus_delta(deltas, weights, top_k=top_k, weighted=True)
        else:
            agg = sum(w * d for w, d in zip(weights, deltas))
        out[k] = (g_f + agg).to(g_t.dtype)
    return out


def aggregate_mhcm(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    client_masks: list[list[float]],
    enc_top_k: float = 0.25,
    dec_top_k: float = 0.50,
    mod_gamma: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Hierarchical ablation variant: Enc/Dec top-k split + mild modality-completeness reweighting."""
    eff_w = [w * (max(sum(cm), 1.0) / 4.0) ** mod_gamma for w, cm in zip(weights, client_masks)]
    w_tot = sum(eff_w)
    norm_w = [w / max(w_tot, 1e-12) for w in eff_w]

    out = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        deltas = [sd[k].float() - g_f for sd in client_sds]
        gated = _apply_stem_gating(k, g_f, deltas, weights, client_masks)
        if gated is not None:
            out[k] = gated.to(g_t.dtype)
            continue
        is_dec = k.startswith(("up", "dec", "seg_head", "ssl_head"))
        k_ratio = dec_top_k if is_dec else enc_top_k
        agg = _sign_consensus_delta(deltas, norm_w, top_k=k_ratio, weighted=True)
        out[k] = (g_f + agg).to(g_t.dtype)
    return out


def aggregate_opcm_tuned(
    global_sd: dict[str, torch.Tensor],
    client_sds: list[dict[str, torch.Tensor]],
    weights: list[float],
    client_masks: list[list[float]],
    ema_state: dict[str, torch.Tensor],
    ema_beta: float = 0.50,
    enc_alpha: float = 0.15,
    dec_alpha: float = 0.35,
    denoise_q: float = 0.10,
    svd_device: torch.device | str | None = None,
    use_stem_gating: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Denoised EMA-Subspace Layer-Aware OPCM baseline (unconfounded: `use_stem_gating=False` by default).
    Projects conflicting task-vector components orthogonal to the running SVD subspace.
    """
    out = {}
    new_ema = {}
    for k, g_t in global_sd.items():
        if _is_bn_or_non_float(k, g_t):
            out[k] = g_t.clone()
            continue
        g_f = g_t.float()
        deltas = [sd[k].float() - g_f for sd in client_sds]

        if use_stem_gating:
            gated = _apply_stem_gating(k, g_f, deltas, weights, client_masks)
            if gated is not None:
                out[k] = gated.to(g_t.dtype)
                continue

        agg = sum(w * d for w, d in zip(weights, deltas))
        if denoise_q > 0.0 and agg.numel() > 64:
            thr = torch.quantile(agg.abs().reshape(-1), denoise_q)
            agg = torch.where(agg.abs() >= thr, agg, torch.zeros_like(agg))

        prev_ref = ema_state.get(k)
        is_matrix_like = (agg.ndim >= 2) and (min(agg.shape[0], agg.numel() // agg.shape[0]) >= 4)

        if prev_ref is not None and is_matrix_like:
            dev = torch.device(svd_device) if svd_device is not None else agg.device
            ref_2d = prev_ref.reshape(prev_ref.shape[0], -1).to(dev, dtype=torch.float32)
            agg_2d = agg.reshape(agg.shape[0], -1).to(dev, dtype=torch.float32)
            try:
                u, s, vh = torch.linalg.svd(ref_2d, full_matrices=False)
                energy = torch.cumsum(s ** 2, dim=0) / (s.pow(2).sum().clamp(min=1e-12))
                rank = max(1, int((energy < 0.90).sum().item()) + 1)
                u_r = u[:, :rank]
                proj = u_r @ (u_r.T @ agg_2d)
                # Attenuate only components conflicting in sign with reference subspace
                conflict = (proj * ref_2d) < 0
                alpha = dec_alpha if k.startswith(("up", "dec", "seg_head")) else enc_alpha
                adj_2d = torch.where(conflict, agg_2d - (1.0 - alpha) * proj, agg_2d)
                agg = adj_2d.reshape(agg.shape).to(g_f.device)
            except RuntimeError:
                pass

        new_ema[k] = agg.detach().clone() if prev_ref is None else (
            ema_beta * prev_ref + (1.0 - ema_beta) * agg.detach()
        )
        out[k] = (g_f + agg).to(g_t.dtype)
    return out, new_ema
