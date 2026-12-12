"""2D Federated Training, Evaluation, Local-Only, Scratch, Ablation, Multi-Seed, and Centralized Oracle Engine."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from fed_mscr.config import resolve_canonical_clients, seed_everything
from fed_mscr.data.datasets import LowRAMVolumeStore, augment_2d_batch_gpu, build_2d_slice_dataset
from fed_mscr.fl.aggregators import (
    aggregate_dare,
    aggregate_fedavg,
    aggregate_mhcm,
    aggregate_mscr,
    aggregate_opcm_tuned,
    aggregate_task_arithmetic,
    aggregate_ties,
)
from fed_mscr.losses_metrics import (
    compute_brats_volume_metrics,
    compute_class_weights_from_counts,
    dice_ce_loss_2d,
    postprocess_3d_volume,
)
from fed_mscr.models.denseunet2d import (
    DenseUNet2DFoundation,
    load_pretrained_2d_checkpoint,
    set_batchnorm_eval,
)


def cosine_lr(step_idx: int, total_steps: int, lr_init: float, lr_min: float) -> float:
    """Cosine annealing schedule across federated rounds."""
    prog = min(1.0, max(0.0, float(step_idx) / max(1.0, float(total_steps - 1))))
    return lr_min + 0.5 * (lr_init - lr_min) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def predict_volume_2d(
    model: nn.Module,
    img_zchw: np.ndarray,
    avail_mask: list[float],
    device: torch.device,
    batch_size: int = 24,
    in_channels: int = 8,
    use_amp: bool = True,
) -> np.ndarray:
    """Run full-volume 2D axial inference returning canonical [Z, H, W] uint8 predictions."""
    model.eval()
    z_dim, _, h, w = img_zchw.shape
    av = np.asarray(avail_mask, dtype=np.float32)
    pred = np.zeros((z_dim, h, w), dtype=np.uint8)

    for s in range(0, z_dim, batch_size):
        e = min(z_dim, s + batch_size)
        x4 = img_zchw[s:e].astype(np.float32) * av[None, :, None, None]
        if in_channels == 8:
            m4 = np.broadcast_to(av[None, :, None, None], x4.shape).copy()
            x_np = np.concatenate([x4, m4], axis=1)
        else:
            x_np = x4
        x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            logits = model(x_t)
        pred[s:e] = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
    return pred


def evaluate_2d_split(
    model: nn.Module,
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    split_name: str,
    site_masks: dict[str, list[float]],
    device: torch.device,
    batch_size: int = 24,
    in_channels: int = 8,
    compute_surface: bool = True,
    csv_out: Path | None = None,
    apply_postprocess: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Evaluate a 2D model on val or test across active sites and return patient-pooled summary + per-case rows."""
    sites = resolve_canonical_clients(manifest)
    per_case_rows: list[dict[str, Any]] = []

    for site in sites:
        if site not in site_masks:
            continue
        mask = site_masks[site]
        for m in manifest["sites"][site]["cases"][split_name]:
            img_zchw, seg_zhw = store.get(m)
            raw_pred = predict_volume_2d(model, img_zchw, mask, device, batch_size=batch_size, in_channels=in_channels)
            eval_pred = postprocess_3d_volume(raw_pred) if apply_postprocess else raw_pred
            sp = tuple(float(v) for v in m.get("spacing_zyx", [1.0, 1.0, 1.0]))
            metrics = compute_brats_volume_metrics(eval_pred, seg_zhw, spacing_zyx=sp, compute_surface=compute_surface)
            row = {"site": site, "patient_id": m["patient_id"], "case_id": m["case_id"], **metrics}
            per_case_rows.append(row)

    if csv_out is not None and per_case_rows:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_case_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_case_rows)

    summary = summarize_patient_level(per_case_rows)
    return summary, per_case_rows


def summarize_patient_level(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average multi-timepoint scans per patient first, then pool across patients and per site."""
    by_pt: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pt[(r["site"], r["patient_id"])].append(r)

    metric_keys = [
        "Mean_Dice", "WT_Dice", "TC_Dice", "ET_Dice",
        "Present_Mean_Dice", "Present_TC_Dice", "Present_ET_Dice",
        "Mean_HD95", "Mean_ASSD", "Present_Mean_HD95", "Present_Mean_ASSD",
    ]
    pt_records = []
    for (site, pt), rlist in sorted(by_pt.items()):
        rec: dict[str, Any] = {"site": site, "patient_id": pt}
        for k in metric_keys:
            vals = [float(r[k]) for r in rlist if k in r and not math.isnan(float(r[k]))]
            rec[k] = float(np.mean(vals)) if vals else float("nan")
        pt_records.append(rec)

    out: dict[str, float] = {"Num_Patients": float(len(pt_records))}
    for k in metric_keys:
        vals = [r[k] for r in pt_records if not math.isnan(r[k])]
        out[f"Pooled_Pt_{k}"] = float(np.mean(vals)) if vals else float("nan")

    by_site: dict[str, list[float]] = defaultdict(list)
    for r in pt_records:
        if not math.isnan(r["Mean_Dice"]):
            by_site[r["site"]].append(r["Mean_Dice"])
    for site, vals in sorted(by_site.items()):
        out[f"{site}_Dice"] = float(np.mean(vals))
    return out


def compute_site_class_weights(manifest: dict[str, Any], store: LowRAMVolumeStore, site: str) -> torch.Tensor:
    """Estimate 4-class inverse-sqrt weights strictly on the site's training split."""
    counts = np.zeros(4, dtype=np.float64)
    for m in manifest["sites"][site]["cases"]["train"]:
        _, seg = store.get(m)
        for c in range(4):
            counts[c] += float((seg == c).sum())
    return torch.from_numpy(compute_class_weights_from_counts(counts))


def _train_local_client_epoch(
    model: nn.Module,
    loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    lr_head: float,
    lr_backbone_mult: float,
    weight_decay: float,
    grad_clip: float,
    local_epochs: int,
    max_steps_per_epoch: int,
    freeze_bn: bool,
    in_channels: int,
    prox_mu: float = 0.0,
    global_ref_params: dict[str, torch.Tensor] | None = None,
    cons_weight: float = 0.0,
    grad_accum_steps: int = 1,
    local_mod_drop_prob: float = 0.0,
) -> None:
    """Run local SGD/AdamW updates on a single hospital site (with optional gradient accumulation & local modality dropout)."""
    head_params = list(model.seg_head.parameters())
    head_ids = {id(p) for p in head_params}
    bb_params = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": lr_head * lr_backbone_mult}, {"params": head_params, "lr": lr_head}],
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    cw = class_weights.to(device)
    accum = max(1, int(grad_accum_steps))
    max_micro_steps = max_steps_per_epoch * accum

    for _ in range(local_epochs):
        model.train()
        if freeze_bn:
            set_batchnorm_eval(model)
        opt.zero_grad(set_to_none=True)
        for step, (x, y, avail) in enumerate(loader):
            if step >= max_micro_steps:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x, y = augment_2d_batch_gpu(x, y, in_channels=in_channels)

            if local_mod_drop_prob > 0.0 and in_channels == 8 and torch.rand(1).item() < local_mod_drop_prob:
                present = torch.where(avail[0] > 0.5)[0].tolist()
                if len(present) >= 2:
                    drop_c = present[int(torch.randint(0, len(present), (1,)).item())]
                    x[:, drop_c] = 0.0
                    x[:, drop_c + 4] = 0.0

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = dice_ce_loss_2d(logits, y, class_weights=cw)

                if cons_weight > 0.0 and in_channels == 8:
                    # Randomly drop one available modality for consistency regularization
                    present = torch.where(avail[0] > 0.5)[0].tolist()
                    if len(present) >= 2:
                        drop_c = present[int(torch.randint(0, len(present), (1,)).item())]
                        x_drop = x.clone()
                        x_drop[:, drop_c] = 0.0
                        x_drop[:, drop_c + 4] = 0.0
                        logits_drop = model(x_drop)
                        p_ref = torch.softmax(logits.detach(), dim=1)
                        p_drp = torch.log_softmax(logits_drop, dim=1)
                        loss = loss + cons_weight * F.kl_div(p_drp, p_ref, reduction="batchmean")

                if prox_mu > 0.0 and global_ref_params is not None:
                    prox_pen = 0.0
                    for name, p in model.named_parameters():
                        if name in global_ref_params:
                            prox_pen = prox_pen + ((p - global_ref_params[name].to(device)) ** 2).sum()
                    loss = loss + 0.5 * prox_mu * prox_pen

                loss = loss / accum

            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == max_micro_steps:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)


def run_federated_2d_experiment(
    method_name: str,
    scenario_cfg: dict[str, Any],
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    pretrained_ckpt: Path | None = None,
    in_channels: int = 8,
    freeze_bn: bool = True,
    fedbn: bool = False,
    ablation_overrides: dict[str, Any] | None = None,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """
    Execute a complete 12-round federated adaptation (or scratch) run with per-round validation
    selection, best-checkpoint saving, and single final held-out test evaluation.
    """
    seed_everything(seed)
    fl_cfg = cfg["federated"]
    rounds = int(fl_cfg["rounds"])
    tag = run_tag or method_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{tag}_best.pt"
    test_csv_path = out_dir / f"{tag}_test_per_case.csv"
    hist_csv_path = out_dir / f"{tag}_history.csv"

    clients = resolve_canonical_clients(manifest)
    join_rounds = scenario_cfg["join_rounds"]
    site_masks = scenario_cfg["masks"]
    controlled_lr = bool(scenario_cfg.get("controlled_local_lr", False))

    if pretrained_ckpt is not None and pretrained_ckpt.exists():
        global_model = load_pretrained_2d_checkpoint(pretrained_ckpt, device=device, in_channels=in_channels)
    else:
        global_model = DenseUNet2DFoundation(in_channels=in_channels).to(device)

    global_sd = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    site_loaders = {
        s: DataLoader(
            build_2d_slice_dataset(manifest["sites"][s]["cases"]["train"], store, site_masks[s], in_channels=in_channels),
            batch_size=int(fl_cfg["batch_size"]),
            shuffle=True,
            drop_last=False,
        )
        for s in clients
    }
    site_cw = {s: compute_site_class_weights(manifest, store, s) for s in clients}
    site_n_pts = {s: int(manifest["sites"][s]["num_patients"]["train"]) for s in clients}
    site_bn_cache: dict[str, dict[str, torch.Tensor]] = {}

    hp = dict(fl_cfg["method_hyperparams"].get(method_name, {}))
    if ablation_overrides:
        hp.update(ablation_overrides)

    ema_state: dict[str, torch.Tensor] = {}
    dare_gen = torch.Generator().manual_seed(seed)
    best_val = -1.0
    history_rows = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        active_sites = [s for s in clients if int(join_rounds[s]) <= r]
        tot_pts = sum(site_n_pts[s] for s in active_sites)
        weights = [site_n_pts[s] / max(tot_pts, 1) for s in active_sites]
        active_masks = [site_masks[s] for s in active_sites]

        client_sds: list[dict[str, torch.Tensor]] = []
        ref_params = {k: v.clone() for k, v in global_sd.items() if torch.is_floating_point(v)}

        for s in active_sites:
            local_model = DenseUNet2DFoundation(in_channels=in_channels).to(device)
            sd_init = {k: v.clone() for k, v in global_sd.items()}
            if fedbn and s in site_bn_cache:
                sd_init.update(site_bn_cache[s])
            local_model.load_state_dict(sd_init, strict=True)

            if controlled_lr:
                active_r = r - int(join_rounds[s])
                active_tot = rounds - int(join_rounds[s]) + 1
                lr_h = cosine_lr(active_r, active_tot, float(fl_cfg["lr_head_init"]), float(fl_cfg["lr_head_min"]))
            else:
                lr_h = cosine_lr(r - 1, rounds, float(fl_cfg["lr_head_init"]), float(fl_cfg["lr_head_min"]))

            prox_mu = float(hp.get("prox_mu", 0.0)) if method_name in ("FedProx", "Fed_MHCM_Proposed") else 0.0
            cons_w = float(hp.get("cons_weight", 0.0)) if method_name == "Fed_ModConsist" else 0.0
            mod_drop_p = float(hp.get("local_mod_drop_prob", 0.0)) if method_name == "FedAvg_ModDrop" else 0.0

            _train_local_client_epoch(
                model=local_model,
                loader=site_loaders[s],
                class_weights=site_cw[s],
                device=device,
                lr_head=lr_h,
                lr_backbone_mult=float(fl_cfg["lr_backbone_mult"]),
                weight_decay=float(fl_cfg["weight_decay"]),
                grad_clip=float(fl_cfg["grad_clip"]),
                local_epochs=int(fl_cfg["local_epochs"]),
                max_steps_per_epoch=int(fl_cfg["max_steps_per_epoch"]),
                freeze_bn=freeze_bn,
                in_channels=in_channels,
                prox_mu=prox_mu,
                global_ref_params=ref_params if prox_mu > 0 else None,
                cons_weight=cons_w,
                grad_accum_steps=int(fl_cfg.get("grad_accum_steps", 1)),
                local_mod_drop_prob=mod_drop_p,
            )
            sd_cpu = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
            if fedbn:
                site_bn_cache[s] = {k: v.clone() for k, v in sd_cpu.items() if "bn" in k}
            client_sds.append(sd_cpu)

        # Server aggregation
        if method_name in ("FedWeightedAvg", "FedProx", "Fed_ModConsist", "FedAvg_ModDrop"):
            global_sd = aggregate_fedavg(global_sd, client_sds, weights, preserve_bn_buffers=freeze_bn)
        elif method_name == "Fed_TaskArithmetic":
            global_sd = aggregate_task_arithmetic(global_sd, client_sds, weights, scale=float(hp.get("scale", 0.75)))
        elif method_name == "Fed_TIES":
            global_sd = aggregate_ties(global_sd, client_sds, weights, top_k=float(hp.get("top_k", 0.25)))
        elif method_name == "Fed_DARE":
            global_sd = aggregate_dare(global_sd, client_sds, weights, drop_rate=float(hp.get("drop_rate", 0.25)), generator=dare_gen)
        elif method_name == "Fed_OPCM_Tuned":
            global_sd, ema_state = aggregate_opcm_tuned(
                global_sd, client_sds, weights, active_masks, ema_state,
                ema_beta=float(hp.get("ema_beta", 0.50)),
                enc_alpha=float(hp.get("enc_alpha", 0.15)),
                dec_alpha=float(hp.get("dec_alpha", 0.35)),
                denoise_q=float(hp.get("denoise_q", 0.10)),
                svd_device=device,
                use_stem_gating=bool(hp.get("use_stem_gating", False)),
            )
        elif method_name == "Fed_MSCR":
            global_sd = aggregate_mscr(
                global_sd, client_sds, weights, active_masks,
                top_k=float(hp.get("top_k", 0.25)),
                stem_gating=bool(hp.get("stem_gating", True)),
                use_sign_consensus=bool(hp.get("use_sign_consensus", True)),
                stem_sign_consensus=bool(hp.get("stem_sign_consensus", True)),
            )
        elif method_name == "Fed_MHCM_Proposed":
            global_sd = aggregate_mhcm(
                global_sd, client_sds, weights, active_masks,
                enc_top_k=float(hp.get("enc_top_k", 0.25)),
                dec_top_k=float(hp.get("dec_top_k", 0.50)),
                mod_gamma=float(hp.get("mod_gamma", 0.25)),
            )
        else:
            raise ValueError(f"Unknown aggregation method: {method_name}")

        global_model.load_state_dict(global_sd, strict=True)
        val_summ, _ = evaluate_2d_split(
            global_model, manifest, store, "val", site_masks, device,
            batch_size=int(fl_cfg["eval_batch_size"]), in_channels=in_channels, compute_surface=False,
        )
        sel_metric = str(fl_cfg.get("val_selection_metric", "Pooled_Pt_Present_Mean_Dice"))
        val_score = float(val_summ.get(sel_metric, val_summ["Pooled_Pt_Mean_Dice"]))
        if val_score > best_val:
            best_val = val_score
            torch.save({"round": r, "val_metric": sel_metric, "val_score": best_val, "model_state_dict": global_sd}, best_ckpt_path)

        elapsed = time.time() - t0
        history_rows.append({"round": r, "elapsed_s": round(elapsed, 2), **val_summ})
        print(f"[{tag}] R{r:02d}/{rounds} ({elapsed:.1f}s) | Val {sel_metric}={val_score:.4f} (Best={best_val:.4f}) | Std={val_summ['Pooled_Pt_Mean_Dice']:.4f}")

    with open(hist_csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    best_payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    global_model.load_state_dict(best_payload["model_state_dict"], strict=True)
    test_summ, _ = evaluate_2d_split(
        global_model, manifest, store, "test", site_masks, device,
        batch_size=int(fl_cfg["eval_batch_size"]), in_channels=in_channels, compute_surface=True, csv_out=test_csv_path,
    )
    print(f"[{tag}] FINAL HELD-OUT TEST | Dice={test_summ['Pooled_Pt_Mean_Dice']:.4f} | HD95={test_summ['Pooled_Pt_Mean_HD95']:.2f} mm")
    return test_summ


def run_centralized_oracle(
    oracle_name: str,
    site_masks: dict[str, list[float]],
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    out_dir: Path,
    device: torch.device,
    pretrained_ckpt: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a centralized pooled upper-bound oracle matched in total optimizer steps to 12-round S0 FL."""
    seed_everything(seed)
    fl_cfg = cfg["federated"]
    clients = resolve_canonical_clients(manifest)
    datasets = [build_2d_slice_dataset(manifest["sites"][s]["cases"]["train"], store, site_masks[s], in_channels=8) for s in clients]
    pooled_loader = DataLoader(ConcatDataset(datasets), batch_size=int(fl_cfg["batch_size"]), shuffle=True)

    counts = np.zeros(4, dtype=np.float64)
    for s in clients:
        for m in manifest["sites"][s]["cases"]["train"]:
            _, seg = store.get(m)
            for c in range(4):
                counts[c] += float((seg == c).sum())
    cw = torch.from_numpy(compute_class_weights_from_counts(counts))

    model = load_pretrained_2d_checkpoint(pretrained_ckpt, device=device, in_channels=8)
    best_val = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"{oracle_name}_best.pt"
    rounds = int(fl_cfg["rounds"])
    steps_per_round = len(clients) * int(fl_cfg["local_epochs"]) * int(fl_cfg["max_steps_per_epoch"])

    for r in range(1, rounds + 1):
        lr_h = cosine_lr(r - 1, rounds, float(fl_cfg["lr_head_init"]), float(fl_cfg["lr_head_min"]))
        _train_local_client_epoch(
            model=model,
            loader=pooled_loader,
            class_weights=cw,
            device=device,
            lr_head=lr_h,
            lr_backbone_mult=float(fl_cfg["lr_backbone_mult"]),
            weight_decay=float(fl_cfg["weight_decay"]),
            grad_clip=float(fl_cfg["grad_clip"]),
            local_epochs=1,
            max_steps_per_epoch=steps_per_round,
            freeze_bn=True,
            in_channels=8,
        )
        val_summ, _ = evaluate_2d_split(model, manifest, store, "val", site_masks, device, compute_surface=False)
        if val_summ["Pooled_Pt_Mean_Dice"] > best_val:
            best_val = float(val_summ["Pooled_Pt_Mean_Dice"])
            torch.save({"round": r, "val_dice": best_val, "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, best_ckpt)

    best_payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    test_summ, _ = evaluate_2d_split(
        model, manifest, store, "test", site_masks, device,
        compute_surface=True, csv_out=out_dir / f"{oracle_name}_test_per_case.csv",
    )
    return test_summ
