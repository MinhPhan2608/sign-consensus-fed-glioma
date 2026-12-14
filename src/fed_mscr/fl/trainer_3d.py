"""Stage 4: 3D SOTA Benchmarking, Clinical Thick-Slice Anisotropy Simulation (1/3/5 mm), and Pure-GPU Hardware Profiling."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from fed_mscr.config import resolve_canonical_clients, seed_everything
from fed_mscr.data.datasets import LowRAMVolumeStore, build_3d_patch_dataset
from fed_mscr.fl.aggregators import aggregate_fedavg
from fed_mscr.fl.trainer_2d import predict_volume_2d, summarize_patient_level
from fed_mscr.losses_metrics import (
    compute_brats_volume_metrics,
    compute_class_weights_from_counts,
    dice_ce_loss_3d,
    postprocess_3d_volume,
)
from fed_mscr.models.denseunet2d import DenseUNet2DFoundation
from fed_mscr.models.models3d import (
    build_segresnet_3d,
    build_swinunetr_3d,
    load_monai_pretrained_brats_segresnet3d,
    monai_3ch_logits_to_pred_zhw,
    prep_monai_4ch_xyz,
)


def simulate_thick_slice_volume(
    img_zchw: np.ndarray,
    z_factor: int,
    sigma_scale: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate clinical thick-slice MRI acquisition (z_factor in {1, 3, 5} mm):
      1. Anti-aliased axial Gaussian low-pass filtering along Z (sigma = sigma_scale * z_factor, default 0.45).
      2. Subsample every z_factor-th slice (`img_sub`), plus linear Z-interpolation back to 1 mm
         (`img_interp`) for isotropic 3D sliding-window models.
    """
    if z_factor <= 1:
        return img_zchw, img_zchw

    sigma_z = float(sigma_scale) * float(z_factor)
    img_f = img_zchw.astype(np.float32)
    blurred = ndimage.gaussian_filter1d(img_f, sigma=sigma_z, axis=0)
    idx = np.arange(0, img_zchw.shape[0], z_factor)
    img_sub = blurred[idx].astype(np.float16)

    z_full = np.arange(img_zchw.shape[0], dtype=np.float32)
    img_interp = np.zeros_like(img_f)
    for c in range(img_f.shape[1]):
        flat_sub = img_sub[:, c].astype(np.float32).reshape(len(idx), -1)
        # Vectorized linear interpolation along Z
        hi = np.clip(np.searchsorted(idx, z_full), 1, len(idx) - 1)
        lo = hi - 1
        w = ((z_full - idx[lo]) / np.maximum(idx[hi] - idx[lo], 1e-6))[:, None]
        img_interp[:, c] = ((1.0 - w) * flat_sub[lo] + w * flat_sub[hi]).reshape(img_f.shape[0], img_f.shape[2], img_f.shape[3])
    return img_sub, img_interp.astype(np.float16)


def upsample_2d_thick_pred_to_1mm(pred_sub_zhw: np.ndarray, orig_z: int, z_factor: int) -> np.ndarray:
    """Nearest-neighbor upsample 2D thick-slice predictions back to 1 mm grid for fair evaluation against 1 mm GT."""
    if z_factor <= 1:
        return pred_sub_zhw
    idx = np.arange(0, orig_z, z_factor)
    z_full = np.arange(orig_z)
    nearest = np.argmin(np.abs(z_full[:, None] - idx[None, :]), axis=1)
    return pred_sub_zhw[nearest]


@torch.no_grad()
def predict_volume_3d_8ch(
    model: torch.nn.Module,
    img_zchw: np.ndarray,
    avail_mask: list[float],
    device: torch.device,
    roi_dhw: tuple[int, int, int] = (96, 128, 128),
) -> np.ndarray:
    """Run MONAI sliding-window 3D inference on an 8-channel 3D model."""
    from monai.inferers import sliding_window_inference

    model.eval()
    av = np.asarray(avail_mask, dtype=np.float32)
    x4 = np.transpose(img_zchw.astype(np.float32), (1, 0, 2, 3)) * av[:, None, None, None]
    m4 = np.broadcast_to(av[:, None, None, None], x4.shape).copy()
    x8 = torch.from_numpy(np.concatenate([x4, m4], axis=0)[None]).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = sliding_window_inference(x8, roi_size=roi_dhw, sw_batch_size=1, predictor=model, overlap=0.25)
    return logits[0].argmax(dim=0).cpu().numpy().astype(np.uint8)


@torch.no_grad()
def predict_volume_monai_pretrained_3d(
    model: torch.nn.Module,
    img_zchw: np.ndarray,
    avail_mask: list[float],
    device: torch.device,
    roi_xyz: tuple[int, int, int] = (224, 224, 144),
) -> np.ndarray:
    """Run official MONAI BraTS 4-channel 3D SegResNet sliding-window inference."""
    from monai.inferers import sliding_window_inference

    model.eval()
    x_cxyz = prep_monai_4ch_xyz(img_zchw, avail_mask)
    x_t = torch.from_numpy(x_cxyz[None]).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = sliding_window_inference(x_t, roi_size=roi_xyz, sw_batch_size=1, predictor=model, overlap=0.5)
    return monai_3ch_logits_to_pred_zhw(logits[0].float().cpu().numpy())


def train_3d_sota_federated(
    arch_name: str,
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    site_masks: dict[str, list[float]],
    out_dir: Path,
    device: torch.device,
    clients_subset: list[str] | None = None,
    seed: int = 42,
) -> Path:
    """Train 8-channel 3D SegResNet or 3D SwinUNETR on S0 FedAvg or Local RHUH-GBM."""
    from torch.utils.data import DataLoader

    seed_everything(seed)
    b3d = cfg["benchmark_3d"]
    patch_dhw = tuple(int(v) for v in b3d["patch_size_dhw"])
    rounds = int(b3d["rounds"])
    clients = clients_subset or resolve_canonical_clients(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{arch_name}_best.pt"

    def make_model():
        return build_segresnet_3d(8, 4) if "SegResNet" in arch_name else build_swinunetr_3d(8, 4, patch_size_dhw=patch_dhw)

    global_model = make_model().to(device)
    global_sd = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    micro_bs = 2 if "SegResNet" in arch_name else 1
    grad_accum = 1 if "SegResNet" in arch_name else 2

    loaders = {
        s: DataLoader(
            build_3d_patch_dataset(
                manifest["sites"][s]["cases"]["train"], store, site_masks[s],
                patch_dhw=patch_dhw, patches_per_case=int(b3d["patches_per_patient"]),
            ),
            batch_size=micro_bs,
            shuffle=True,
        )
        for s in clients
    }
    site_n_pts = {s: int(manifest["sites"][s]["num_patients"]["train"]) for s in clients}
    tot_pts = sum(site_n_pts.values())
    weights = [site_n_pts[s] / max(tot_pts, 1) for s in clients]
    cw = torch.tensor([0.15, 1.40, 1.30, 1.15], dtype=torch.float32, device=device)

    for r in range(1, rounds + 1):
        client_sds = []
        for s in clients:
            m = make_model().to(device)
            m.load_state_dict(global_sd, strict=True)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
            m.train()
            for _ in range(int(b3d["local_epochs"])):
                opt.zero_grad(set_to_none=True)
                for step, (x, y) in enumerate(loaders[s], start=1):
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        loss = dice_ce_loss_3d(m(x), y, class_weights=cw) / grad_accum
                    scaler.scale(loss).backward()
                    if step % grad_accum == 0:
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
            client_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        global_sd = aggregate_fedavg(global_sd, client_sds, weights, preserve_bn_buffers=False)
        if r % 3 == 0 or r == rounds:
            torch.save({"round": r, "model_state_dict": global_sd}, ckpt_path)
            print(f"[{arch_name}] Completed round {r}/{rounds}")
    return ckpt_path


def evaluate_thick_slice_benchmark(
    model_name: str,
    model_kind: str,
    model: torch.nn.Module,
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    site_masks: dict[str, list[float]],
    z_factors: list[int],
    device: torch.device,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Evaluate any 2D or 3D model across clinical slice thicknesses (1, 3, 5 mm) on Held-Out Test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for zf in z_factors:
        rows = []
        for site in resolve_canonical_clients(manifest):
            mask = site_masks[site]
            for m in manifest["sites"][site]["cases"]["test"]:
                img_zchw, seg_zhw = store.get(m)
                img_sub, img_interp = simulate_thick_slice_volume(img_zchw, zf)
                if model_kind == "2d":
                    pred_sub = predict_volume_2d(model, img_sub, mask, device, batch_size=24)
                    raw_pred = upsample_2d_thick_pred_to_1mm(pred_sub, img_zchw.shape[0], zf)
                elif model_kind == "3d_monai":
                    raw_pred = predict_volume_monai_pretrained_3d(model, img_interp, mask, device)
                else:
                    raw_pred = predict_volume_3d_8ch(model, img_interp, mask, device)
                post_pred = postprocess_3d_volume(raw_pred)
                sp = tuple(float(v) for v in m.get("spacing_zyx", [1.0, 1.0, 1.0]))
                met = compute_brats_volume_metrics(post_pred, seg_zhw, spacing_zyx=sp, compute_surface=True)
                rows.append({"site": site, "patient_id": m["patient_id"], "case_id": m["case_id"], **met})

        summ = summarize_patient_level(rows)
        summ["Model"] = model_name
        summ["Slice_Thickness_mm"] = zf
        if rows:
            per_case_csv = out_dir / f"{model_name}_z{zf}mm_per_case.csv"
            with open(per_case_csv, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
        summaries.append(summ)
    return summaries


def finetune_monai_brats_fairft(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    store: LowRAMVolumeStore,
    site_masks: dict[str, list[float]],
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> torch.nn.Module:
    """
    Fine-tune the official 4-channel pretrained MONAI BraTS 3D SegResNet under federated S0
    with random modality dropout (default 35%, 768 steps/site, LR=3e-5).
    """
    import torch.nn.functional as F

    seed_everything(seed)
    b3d = cfg["benchmark_3d"]
    ft_cfg = b3d.get("monai_fairft", {})
    rounds = int(ft_cfg.get("rounds", 12))
    steps_per_round = int(ft_cfg.get("steps_per_round_per_site", 64))
    lr = float(ft_cfg.get("lr", 3.0e-5))
    mod_drop = float(ft_cfg.get("modality_dropout_prob", 0.35))
    px, py, pz = [int(v) for v in b3d.get("monai_ft_patch_xyz", [128, 128, 96])]

    out_dir.mkdir(parents=True, exist_ok=True)
    global_model = load_monai_pretrained_brats_segresnet3d(device=device)
    global_sd = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    clients = resolve_canonical_clients(manifest)
    site_n_pts = {s: int(manifest["sites"][s]["num_patients"]["train"]) for s in clients}
    tot_pts = sum(site_n_pts.values())
    weights = [site_n_pts[s] / max(tot_pts, 1) for s in clients]
    rng = np.random.default_rng(seed)

    for r in range(1, rounds + 1):
        client_sds = []
        for s in clients:
            m = load_monai_pretrained_brats_segresnet3d(device=device)
            m.load_state_dict(global_sd, strict=True)
            m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
            cases = manifest["sites"][s]["cases"]["train"]
            base_mask = list(site_masks[s])

            for _ in range(steps_per_round):
                c = cases[int(rng.integers(0, len(cases)))]
                img_zchw, seg_zhw = store.get(c)
                mask = list(base_mask)
                if rng.random() < mod_drop:
                    pres = [i for i, v in enumerate(mask) if v > 0.5]
                    if len(pres) >= 2:
                        mask[int(rng.choice(pres))] = 0.0
                x_cxyz = prep_monai_4ch_xyz(img_zchw, mask)  # [4, X, Y, Z]
                seg_xyz = np.transpose(seg_zhw, (2, 1, 0))
                # Build 3-channel BraTS targets: [TC, WT, ET]
                y3 = np.stack([
                    ((seg_xyz == 1) | (seg_xyz == 2)).astype(np.float32),
                    (seg_xyz > 0).astype(np.float32),
                    (seg_xyz == 1).astype(np.float32),
                ], axis=0)
                sx, sy, sz = x_cxyz.shape[1:]
                x0 = int(rng.integers(0, max(1, sx - px + 1)))
                y0 = int(rng.integers(0, max(1, sy - py + 1)))
                z0 = int(rng.integers(0, max(1, sz - pz + 1)))
                xp = torch.from_numpy(x_cxyz[:, x0 : x0 + px, y0 : y0 + py, z0 : z0 + pz][None]).to(device)
                yp = torch.from_numpy(y3[:, x0 : x0 + px, y0 : y0 + py, z0 : z0 + pz][None]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = m(xp)
                    probs = torch.sigmoid(logits)
                    inter = (probs * yp).sum(dim=(2, 3, 4))
                    denom = probs.sum(dim=(2, 3, 4)) + yp.sum(dim=(2, 3, 4))
                    dice_l = 1.0 - ((2.0 * inter + 1e-5) / (denom + 1e-5)).mean()
                    bce_l = F.binary_cross_entropy_with_logits(logits, yp)
                    loss = 0.5 * dice_l + 0.5 * bce_l
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            client_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        global_sd = aggregate_fedavg(global_sd, client_sds, weights, preserve_bn_buffers=False)
        print(f"[MONAI_3D_FairFT] Completed round {r}/{rounds}")

    ckpt_path = out_dir / "MONAI_3D_FairFT_best.pt"
    torch.save({"round": rounds, "model_state_dict": global_sd}, ckpt_path)
    global_model.load_state_dict(global_sd, strict=True)
    return global_model


def benchmark_pure_gpu_hardware(device: torch.device, out_csv: Path) -> list[dict[str, Any]]:
    """Measure synchronized pure-GPU inference latency and peak VRAM for 2D (bs=1/8/32) vs all 3D models."""
    from monai.inferers import sliding_window_inference

    results = []
    # 2D DenseUNet elastic batch sizes
    m2d = DenseUNet2DFoundation(in_channels=8).to(device).eval()
    for bs in (1, 8, 32):
        row: dict[str, Any] = {"Model": f"2D DenseUNet (bs={bs})", "Params_M": 44.15, "BS_or_SW": bs}
        for zf, n_slices in ((1, 155), (3, 52), (5, 31)):
            x = torch.randn(n_slices, 8, 240, 240, device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                for s in range(0, n_slices, bs):
                    _ = m2d(x[s : s + bs])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            else:
                vram_gb = 0.0
            row[f"Latency_{zf}mm_s"] = round(time.perf_counter() - t0, 3)
            if zf == 1:
                row["Peak_VRAM_GB"] = round(vram_gb, 2)
        results.append(row)
    del m2d

    # 3D models (fixed sw_batch_size=1 floor)
    specs_3d = [
        ("3D SegResNet 8-ch", 4.70, build_segresnet_3d(8, 4), (1, 8, 155, 240, 240), (96, 128, 128), 0.25),
        ("3D SwinUNETR 8-ch", 15.71, build_swinunetr_3d(8, 4), (1, 8, 155, 240, 240), (96, 128, 128), 0.25),
    ]
    for name, params_m, m3d, shape, roi, ov in specs_3d:
        m3d = m3d.to(device).eval()
        x = torch.randn(*shape, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = sliding_window_inference(x, roi_size=roi, sw_batch_size=1, predictor=m3d, overlap=ov)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        else:
            vram_gb = 0.0
        dt = round(time.perf_counter() - t0, 3)
        results.append({
            "Model": name, "Params_M": params_m, "BS_or_SW": 1, "Peak_VRAM_GB": round(vram_gb, 2),
            "Latency_1mm_s": dt, "Latency_3mm_s": dt, "Latency_5mm_s": dt,
        })
        del m3d

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    return results
