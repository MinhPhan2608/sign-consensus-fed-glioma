#!/usr/bin/env python3
"""
Stage 5 Auxiliary Benchmark: Server-Side Aggregation Wall-Clock Latency
Compares FedWeightedAvg, Fed-TIES, Fed-MSCR (Ours), and Fed-OPCM (SVD on CPU and GPU)
across 1 warmup + 10 timed simulated rounds over 3 client state_dicts of DenseUNet2DFoundation (44.15M params).
"""

from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fed_mscr.config import get_repo_root, seed_everything
from fed_mscr.fl.aggregators import (
    aggregate_fedavg,
    aggregate_mscr,
    aggregate_opcm_tuned,
    aggregate_ties,
)
from fed_mscr.models.denseunet2d import DenseUNet2DFoundation


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark server-side aggregation wall-clock latency.")
    parser.add_argument("--rounds", type=int, default=10, help="Number of timed aggregation rounds")
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    import torch

    seed_everything(42)
    repo_root = get_repo_root()
    out_csv = args.out_csv or (repo_root / "results" / "server_aggregation_wallclock.csv")

    model = DenseUNet2DFoundation(in_channels=8)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    global_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    weights = [139 / 234, 71 / 234, 24 / 234]
    masks = [[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0]]

    # Synthesize 3 client state_dicts with realistic delta noise (~1e-3)
    client_sds = []
    for _ in range(3):
        sd_c = {}
        for k, v in global_sd.items():
            if torch.is_floating_point(v) and "running_" not in k:
                sd_c[k] = v + 1e-3 * torch.randn_like(v)
            else:
                sd_c[k] = v.clone()
        client_sds.append(sd_c)

    print(f"[*] Benchmarking server aggregation on DenseUNet2D ({n_params:.2f}M params, 3 clients, {args.rounds} rounds)")

    rows = []

    def _bench(label: str, dev_str: str, fn):
        # 1 warmup round (populates ema_state for Fed-OPCM before timing SVD)
        fn()
        if dev_str == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        times = []
        for _ in range(args.rounds):
            gc.collect()
            t0 = time.perf_counter()
            fn()
            if dev_str == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        mean_s, std_s = float(np.mean(times)), float(np.std(times))
        print(f"  {label:30s} | {dev_str:4s} | {mean_s:.3f} +/- {std_s:.3f} s/round")
        rows.append({
            "Method": label, "Device": dev_str, "Params_M": round(n_params, 2),
            "Rounds": args.rounds, "Mean_Sec": round(mean_s, 4), "Std_Sec": round(std_s, 4),
        })

    _bench("FedWeightedAvg", "cpu", lambda: aggregate_fedavg(global_sd, client_sds, weights))
    _bench("Fed_TIES (k=0.25)", "cpu", lambda: aggregate_ties(global_sd, client_sds, weights, top_k=0.25))
    _bench("Fed_MSCR (Ours, k=0.30)", "cpu", lambda: aggregate_mscr(global_sd, client_sds, weights, masks, top_k=0.30))

    ema_cpu: dict = {}

    def _opcm_cpu():
        nonlocal ema_cpu
        _, ema_cpu = aggregate_opcm_tuned(global_sd, client_sds, weights, masks, ema_cpu, svd_device="cpu")

    _bench("Fed_OPCM_Tuned (SVD, CPU)", "cpu", _opcm_cpu)

    if torch.cuda.is_available():
        ema_gpu: dict = {}

        def _opcm_gpu():
            nonlocal ema_gpu
            _, ema_gpu = aggregate_opcm_tuned(global_sd, client_sds, weights, masks, ema_gpu, svd_device="cuda")

        _bench("Fed_OPCM_Tuned (SVD, GPU)", "cuda", _opcm_gpu)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[+] Saved server benchmark results to {out_csv}")


if __name__ == "__main__":
    main()
