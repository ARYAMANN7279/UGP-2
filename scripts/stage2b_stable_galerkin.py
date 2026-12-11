"""Stage 2b: Numerically unconditional-NaN-free LPV Port-Hamiltonian Galerkin ablations."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22.baselines import PODBasis, fit_pod_basis
from c22.data import CaseKey, CaseTrajectory, build_fluid_mask, get_lro_validation_folds, load_cases_h5, load_grid_and_params
from c22.metrics import compute_2d_divergence_and_vorticity, compute_rollout_metrics, compute_train_velocity_mean
from c22.models import EnergyPreservingLPVGalerkin

GDRIVE_FILES = {
    "Challenge2_2_grid.h5": "131NiJsBFG0HOY8A6FhoFvmltRzabnemo",
    "Challenge2_2_parameters.h5": "1UXdwVMgU33RwEGxOm2si8yJVJ9bVvyi_",
    "Challenge2_2_test_input.h5": "1xR2iNh8CLXpfmtwGCNru1sd1m0sVqUmn",
    "Challenge2_2_train.h5": "1GnRAy_IoJqW0LsMqerIi1DiXq9TqnHzw",
}


def ensure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, fid in GDRIVE_FILES.items():
        dst = data_dir / fname
        if not dst.exists() or dst.stat().st_size < 500:
            subprocess.run(["gdown", f"https://drive.google.com/uc?id={fid}", "-O", str(dst)], check=True)


def eval_preds(val_cases, preds, ux_mean, uy_mean, grid_params, val_start: int) -> Dict:
    X, Y = grid_params["X"], grid_params["Y"]
    dx, dy = float(grid_params["dx"]), float(grid_params["dy"])
    per_case = {}
    for c in val_cases:
        key = (c.alpha_name, c.freq_name)
        ux_est, uy_est = preds[key]
        t0, t1 = val_start + 70, val_start + 200
        m = compute_rollout_metrics(ux_est, uy_est, c.ux[t0:t1], c.uy[t0:t1], ux_mean, uy_mean)
        div_est, _ = compute_2d_divergence_and_vorticity(ux_est, uy_est, dx, dy)
        fluid_mask = build_fluid_mask(X, Y, c.xa[t0:t1], c.ya[t0:t1], body_radius=0.24, border=2)
        per_case[f"{key[0]}_{key[1]}"] = {
            "mean_nmse": m["mean_nmse"],
            "final_nmse": m["final_nmse"],
            "final_amp_ratio": m["final_amp_ratio"],
            "final_phase_cos": m["final_phase_cos"],
            "fluid_div_rms": float(np.sqrt(np.mean(div_est[fluid_mask] ** 2))),
        }
    agg = {k: float(np.mean([v[k] for v in per_case.values()])) for k in next(iter(per_case.values()))}
    return {"aggregate": agg, "per_case": per_case}


def main() -> None:
    t0_all = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    work_dir = Path(os.environ.get("UGP2_WORK_DIR", "/kaggle/working" if Path("/kaggle").exists() else str(ROOT)))
    data_dir = Path(os.environ.get("UGP2_DATA_DIR", "/tmp/c22_data" if Path("/kaggle").exists() else str(work_dir / "data")))
    ensure_data(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Stage 2b running on device:", device, "threads:", torch.get_num_threads())

    grid_params = load_grid_and_params(data_dir)
    train_cases = load_cases_h5(data_dir / "Challenge2_2_train.h5")
    all_keys = sorted(train_cases.keys())
    lro_folds = get_lro_validation_folds(all_keys)
    splits: List[Tuple[str, List[CaseKey], List[CaseKey], int | None, int]] = [
        ("in_sample_future", all_keys, all_keys, 600, 600),
    ] + [
        (fn, [k for k in all_keys if k not in set(vk)], vk, None, 300)
        for fn, vk in lro_folds.items()
    ]

    results = {}
    for split_name, tr_keys, val_keys, tr_end, val_start in splits:
        ts = time.time()
        tr_dict = {k: train_cases[k] for k in tr_keys}
        tr_list = [train_cases[k] for k in tr_keys]
        val_list = [train_cases[k] for k in val_keys]
        ux_mean, uy_mean = compute_train_velocity_mean(tr_dict, t_end=tr_end)
        val_sliced = [
            CaseTrajectory(
                alpha_name=c.alpha_name, freq_name=c.freq_name, alpha0=c.alpha0, freq=c.freq,
                ux=c.ux[val_start : val_start + 70], uy=c.uy[val_start : val_start + 70],
                alpha=c.alpha[val_start : val_start + 200], alphadot=c.alphadot[val_start : val_start + 200],
                xa=c.xa[val_start : val_start + 200], ya=c.ya[val_start : val_start + 200],
            )
            for c in val_list
        ]

        pod_30 = fit_pod_basis(tr_list, n_modes=30, max_time_per_case=tr_end)
        split_res = {}

        for tag, use_quad, use_cubic in [
            ("lpv_ph_ode_r30_linear_split", False, False),
            ("lpv_ph_ode_r30_galerkin_split", True, True),
        ]:
            seed_aggs = []
            seed_per_case = []
            for seed in [2025, 2026, 2027]:
                t_seed = time.time()
                model = EnergyPreservingLPVGalerkin(
                    n_modes=30,
                    n_quad=6,
                    use_quadratic_adv=use_quad,
                    use_cubic_sat=use_cubic,
                    include_quadratic_phi=False,
                    dt=float(grid_params["dt"]),
                    rollout_horizon=55,
                    epochs=120,
                    lr=5e-3,
                    n_substeps=2,
                    seed=seed,
                ).fit(tr_list, max_time_per_case=tr_end, stride=15, batch_size=256, device=device, pod=pod_30)
                preds = {(vc.alpha_name, vc.freq_name): model.rollout(vc, nt_hind=70, nt_fore=130, device=device) for vc in val_sliced}
                ev = eval_preds(val_list, preds, ux_mean, uy_mean, grid_params, val_start)
                seed_aggs.append(ev["aggregate"])
                seed_per_case.append(ev["per_case"])
                print(f"  {split_name}/{tag} seed={seed} ({time.time()-t_seed:.1f}s): {ev['aggregate']}")
            split_res[tag] = {
                "mean": {k: float(np.mean([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
                "std": {k: float(np.std([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
                "seeds": seed_aggs,
                "last_per_case": seed_per_case[-1],
            }

        results[split_name] = split_res
        print(f"[{split_name}] finished in {time.time()-ts:.1f}s")

    out_path = work_dir / "stage2b_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Done all Stage 2b splits in {time.time() - t0_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
