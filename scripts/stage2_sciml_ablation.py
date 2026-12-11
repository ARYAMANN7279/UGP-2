"""Stage 2: Mathematically grounded SciML ablations on Challenge 2.2 LRO splits + full test rollout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22.baselines import DMDcBaseline, PODBasis, fit_pod_basis
from c22.data import (
    CaseKey,
    CaseTrajectory,
    build_fluid_mask,
    get_lro_validation_folds,
    load_cases_h5,
    load_grid_and_params,
)
from c22.metrics import (
    compute_2d_divergence_and_vorticity,
    compute_rollout_metrics,
    compute_train_velocity_mean,
    validate_submission_h5,
    write_submission_h5,
)
from c22.models import AnalyticBilinearDMDc, EnergyPreservingLPVGalerkin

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


def evaluate_predictions(
    val_cases: List[CaseTrajectory],
    preds: Dict[CaseKey, Tuple[np.ndarray, np.ndarray]],
    ux_mean: np.ndarray,
    uy_mean: np.ndarray,
    grid_params: Dict,
    val_start: int,
    nt_hind: int = 70,
    nt_fore: int = 130,
) -> Dict:
    X, Y = grid_params["X"], grid_params["Y"]
    dx, dy = float(grid_params["dx"]), float(grid_params["dy"])
    per_case = {}
    for c in val_cases:
        key = (c.alpha_name, c.freq_name)
        ux_est, uy_est = preds[key]
        t0 = val_start + nt_hind
        t1 = t0 + nt_fore
        ux_true = c.ux[t0:t1]
        uy_true = c.uy[t0:t1]
        m = compute_rollout_metrics(ux_est, uy_est, ux_true, uy_true, ux_mean, uy_mean)

        div_est, _ = compute_2d_divergence_and_vorticity(ux_est, uy_est, dx, dy)
        fluid_mask = build_fluid_mask(X, Y, c.xa[t0:t1], c.ya[t0:t1], body_radius=0.24, border=2)
        div_rms = float(np.sqrt(np.mean(div_est[fluid_mask] ** 2)))
        per_case[f"{key[0]}_{key[1]}"] = {
            "mean_nmse": m["mean_nmse"],
            "final_nmse": m["final_nmse"],
            "final_amp_ratio": m["final_amp_ratio"],
            "final_phase_cos": m["final_phase_cos"],
            "fluid_div_rms": div_rms,
        }
    agg = {
        metric: float(np.mean([v[metric] for v in per_case.values()]))
        for metric in ["mean_nmse", "final_nmse", "final_amp_ratio", "final_phase_cos", "fluid_div_rms"]
    }
    return {"aggregate": agg, "per_case": per_case}


def run_ablation_suite(train_cases: Dict[CaseKey, CaseTrajectory], grid_params: Dict, device: str) -> Dict:
    all_keys = sorted(train_cases.keys())
    lro_folds = get_lro_validation_folds(all_keys)
    splits: List[Tuple[str, List[CaseKey], List[CaseKey], int | None, int]] = [
        ("in_sample_future", all_keys, all_keys, 600, 600),
    ]
    for fold_name, val_keys in lro_folds.items():
        tr_keys = [k for k in all_keys if k not in set(val_keys)]
        splits.append((fold_name, tr_keys, val_keys, None, 300))

    results = {}
    for split_name, tr_keys, val_keys, tr_end, val_start in splits:
        tr_dict = {k: train_cases[k] for k in tr_keys}
        tr_list = [train_cases[k] for k in tr_keys]
        val_list = [train_cases[k] for k in val_keys]
        ux_mean, uy_mean = compute_train_velocity_mean(tr_dict, t_end=tr_end)

        val_sliced = [
            CaseTrajectory(
                alpha_name=c.alpha_name,
                freq_name=c.freq_name,
                alpha0=c.alpha0,
                freq=c.freq,
                ux=c.ux[val_start : val_start + 70],
                uy=c.uy[val_start : val_start + 70],
                alpha=c.alpha[val_start : val_start + 200],
                alphadot=c.alphadot[val_start : val_start + 200],
                xa=c.xa[val_start : val_start + 200],
                ya=c.ya[val_start : val_start + 200],
            )
            for c in val_list
        ]

        split_res = {}
        pod_60 = fit_pod_basis(tr_list, n_modes=60, max_time_per_case=tr_end)
        pod_by_r = {
            r: PODBasis(mean_vec=pod_60.mean_vec, modes=pod_60.modes[:, :r], singular_values=pod_60.singular_values[:r])
            for r in (20, 40, 60)
        }

        # A. Analytic Bilinear / LPV DMDc ablations (r=20 and r=60)
        for tag, r_modes, ridge, cap in [
            ("bilinear_dmdc_r20_cap", 20, 1e-1, 1.002),
            ("bilinear_dmdc_r60_cap", 60, 5e-1, 1.002),
        ]:
            m = AnalyticBilinearDMDc(n_modes=r_modes, ridge=ridge, include_quadratic=True, spectral_cap=cap).fit(
                tr_list, max_time_per_case=tr_end, pod=pod_by_r[r_modes]
            )
            preds = {(vc.alpha_name, vc.freq_name): m.rollout(vc, nt_hind=70, nt_fore=130) for vc in val_sliced}
            split_res[tag] = evaluate_predictions(val_list, preds, ux_mean, uy_mean, grid_params, val_start=val_start)

        # B. Continuous LPV Port-Hamiltonian ODE (linear-in-z J(phi) - R(phi)) vs full Galerkin (+ M(q) + cubic)
        for tag, r_modes, use_quad, use_cubic in [
            ("lpv_ph_ode_r40_linear", 40, False, False),
            ("lpv_ph_ode_r40_galerkin", 40, True, True),
            ("lpv_ph_ode_r60_galerkin", 60, True, True),
        ]:
            seed_aggs = []
            for seed in [2025, 2026, 2027]:
                model = EnergyPreservingLPVGalerkin(
                    n_modes=r_modes,
                    n_quad=8,
                    use_quadratic_adv=use_quad,
                    use_cubic_sat=use_cubic,
                    include_quadratic_phi=True,
                    dt=float(grid_params["dt"]),
                    rollout_horizon=65,
                    epochs=180,
                    lr=4e-3,
                    seed=seed,
                ).fit(tr_list, max_time_per_case=tr_end, stride=10, batch_size=128, device=device, pod=pod_by_r[r_modes])
                preds = {
                    (vc.alpha_name, vc.freq_name): model.rollout(vc, nt_hind=70, nt_fore=130, device=device)
                    for vc in val_sliced
                }
                ev = evaluate_predictions(val_list, preds, ux_mean, uy_mean, grid_params, val_start=val_start)
                seed_aggs.append(ev["aggregate"])
            split_res[tag] = {
                "mean": {k: float(np.mean([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
                "std": {k: float(np.std([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
                "seeds": seed_aggs,
            }

        results[split_name] = split_res
        summary = {k: (v["aggregate"] if "aggregate" in v else v["mean"]) for k, v in split_res.items()}
        print(f"[{split_name}]", json.dumps(summary, indent=2))
    return results


def main() -> None:
    work_dir = Path(os.environ.get("UGP2_WORK_DIR", "/kaggle/working" if Path("/kaggle").exists() else str(ROOT)))
    data_dir = Path(os.environ.get("UGP2_DATA_DIR", "/tmp/c22_data" if Path("/kaggle").exists() else str(work_dir / "data")))
    ensure_data(data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running Stage 2 SciML ablation on device:", device)

    grid_params = load_grid_and_params(data_dir)
    train_cases = load_cases_h5(data_dir / "Challenge2_2_train.h5")

    cv_results = run_ablation_suite(train_cases, grid_params, device=device)
    out_path = work_dir / "stage2_results.json"
    with open(out_path, "w") as f:
        json.dump(cv_results, f, indent=2)
    print("Saved Stage 2 results to", out_path)


if __name__ == "__main__":
    main()
