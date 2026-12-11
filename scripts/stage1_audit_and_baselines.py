"""Stage 1: Kaggle audit of Challenge 2.2 physics, POD spectrum, and baseline CV splits."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22.baselines import DMDcBaseline, PODBasis, PODLSTMBaseline, fit_pod_basis, flatten_case_velocities
from c22.data import (
    CaseKey,
    CaseTrajectory,
    build_fluid_mask,
    compute_body_distance,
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

GDRIVE_FILES = {
    "Challenge2_2_grid.h5": "131NiJsBFG0HOY8A6FhoFvmltRzabnemo",
    "Challenge2_2_parameters.h5": "1UXdwVMgU33RwEGxOm2si8yJVJ9bVvyi_",
    "Challenge2_2_test_input.h5": "1xR2iNh8CLXpfmtwGCNru1sd1m0sVqUmn",
    "Challenge2_2_train.h5": "1GnRAy_IoJqW0LsMqerIi1DiXq9TqnHzw",
}
DMD_REF_ID = "10TIRWODSkaor13H4B9TgfaByLm8Cfl6p"


def ensure_data(data_dir: Path, ref_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    for fname, fid in GDRIVE_FILES.items():
        dst = data_dir / fname
        if not dst.exists() or dst.stat().st_size < 500:
            subprocess.run(["gdown", f"https://drive.google.com/uc?id={fid}", "-O", str(dst)], check=True)
    dmd_dst = ref_dir / "Challenge2_2_test_DMD.h5"
    if not dmd_dst.exists() or dmd_dst.stat().st_size < 1000:
        subprocess.run(["gdown", f"https://drive.google.com/uc?id={DMD_REF_ID}", "-O", str(dmd_dst)], check=True)


def verify_dmd_vs_official(train_cases, test_cases, dmd_ref_path: Path, grid_params: Dict) -> Dict:
    model = DMDcBaseline(n_modes=20, alpha_offset=27.5, ridge=0.0).fit(list(train_cases.values()))
    eigvals = np.linalg.eigvals(model.A)
    rel_diffs = {}
    with h5py.File(dmd_ref_path, "r") as fref:
        for key, case in test_cases.items():
            ux_py, uy_py = model.rollout(case, nt_hind=70, nt_fore=130)
            ux_mat = fref[key[0]][key[1]]["ux"][:]
            uy_mat = fref[key[0]][key[1]]["uy"][:]
            num = np.sum((ux_py - ux_mat) ** 2 + (uy_py - uy_mat) ** 2)
            den = np.sum(ux_mat ** 2 + uy_mat ** 2)
            rel_diffs[f"{key[0]}_{key[1]}"] = float(np.sqrt(num / max(den, 1e-12)))

    vals = list(rel_diffs.values())
    return {
        "max_spectral_radius": float(np.max(np.abs(eigvals))),
        "n_unstable_modes": int(np.sum(np.abs(eigvals) > 1.0)),
        "mean_rel_l2_vs_matlab_dmd": float(np.mean(vals)),
        "max_rel_l2_vs_matlab_dmd": float(np.max(vals)),
        "worst_case": max(rel_diffs.items(), key=lambda kv: kv[1]),
    }


def audit_physics_and_pod(train_cases: Dict[CaseKey, CaseTrajectory], grid_params: Dict) -> Dict:
    X, Y = grid_params["X"], grid_params["Y"]
    dx, dy = float(grid_params["dx"]), float(grid_params["dy"])

    pod = fit_pod_basis(list(train_cases.values()), n_modes=300)
    total_energy = float(np.sum(pod.singular_values ** 2))
    cum_energy = np.cumsum(pod.singular_values ** 2) / total_energy
    pod_table = {
        str(r): {
            "cum_energy_pct": float(cum_energy[r - 1] * 100.0),
            "trunc_nmse": float(1.0 - cum_energy[r - 1]),
        }
        for r in [10, 20, 30, 40, 60, 80, 100, 150, 200, 300]
    }

    div_ratios = {}
    near_body_energy_fracs = {}
    ux_mean, uy_mean = compute_train_velocity_mean(train_cases)
    for key, c in train_cases.items():
        # Sample every 10th frame for speed
        idx = slice(0, None, 10)
        ux_s, uy_s = c.ux[idx], c.uy[idx]
        xa_s, ya_s = c.xa[idx], c.ya[idx]
        div, vort = compute_2d_divergence_and_vorticity(ux_s, uy_s, dx, dy)
        fluid_mask = build_fluid_mask(X, Y, xa_s, ya_s, body_radius=0.24, border=2)
        div_rms = float(np.sqrt(np.mean(div[fluid_mask] ** 2)))
        vort_rms = float(np.sqrt(np.mean(vort[fluid_mask] ** 2)))
        div_ratios[f"{key[0]}_{key[1]}"] = div_rms / max(vort_rms, 1e-12)

        dist = compute_body_distance(X, Y, xa_s, ya_s)
        near_mask = dist <= 0.35
        fluct2 = (ux_s - ux_mean[None]) ** 2 + (uy_s - uy_mean[None]) ** 2
        near_body_energy_fracs[f"{key[0]}_{key[1]}"] = float(fluct2[near_mask].sum() / max(fluct2.sum(), 1e-12))

    return {
        "pod_spectrum": pod_table,
        "div_to_vort_ratio_mean": float(np.mean(list(div_ratios.values()))),
        "div_to_vort_ratio_max": float(np.max(list(div_ratios.values()))),
        "near_body_fluct_energy_frac_mean": float(np.mean(list(near_body_energy_fracs.values()))),
        "near_body_fluct_energy_frac_per_case": near_body_energy_fracs,
    }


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


def run_cv_benchmarks(train_cases: Dict[CaseKey, CaseTrajectory], grid_params: Dict, device: str) -> Dict:
    all_keys = sorted(train_cases.keys())
    lro_folds = get_lro_validation_folds(all_keys)
    splits: List[Tuple[str, List[CaseKey], List[CaseKey], int | None, int]] = [
        # (name, train_keys, val_keys, train_max_t, val_start)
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

        def _slice_val_case(c: CaseTrajectory) -> CaseTrajectory:
            return CaseTrajectory(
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

        val_sliced = [_slice_val_case(c) for c in val_list]
        split_res = {}
        pod_40 = fit_pod_basis(tr_list, n_modes=40, max_time_per_case=tr_end)
        pod_20 = PODBasis(mean_vec=pod_40.mean_vec, modes=pod_40.modes[:, :20], singular_values=pod_40.singular_values[:20])

        # 1. DMDc r=20 (official) and r=40 ridge
        for tag, r_modes, ridge, p_basis in [("dmdc_r20", 20, 0.0, pod_20), ("dmdc_r40_ridge1e-2", 40, 1e-2, pod_40)]:
            m = DMDcBaseline(n_modes=r_modes, alpha_offset=27.5, ridge=ridge).fit(tr_list, max_time_per_case=tr_end, pod=p_basis)
            preds = {(vc.alpha_name, vc.freq_name): m.rollout(vc, nt_hind=70, nt_fore=130) for vc in val_sliced}
            ev = evaluate_predictions(val_list, preds, ux_mean, uy_mean, grid_params, val_start=val_start)
            eigs = np.linalg.eigvals(m.A)
            ev["max_spectral_radius"] = float(np.max(np.abs(eigs)))
            split_res[tag] = ev

        # 2. POD-LSTM r=20 across 3 seeds
        seed_aggs = []
        for seed in [2025, 2026, 2027]:
            lstm = PODLSTMBaseline(n_modes=20, hidden_dim=128, epochs=200, lr=1e-3, seed=seed).fit(
                tr_list, max_time_per_case=tr_end, device=device, pod=pod_20
            )
            preds = {(vc.alpha_name, vc.freq_name): lstm.rollout(vc, nt_hind=70, nt_fore=130, device=device) for vc in val_sliced}
            ev = evaluate_predictions(val_list, preds, ux_mean, uy_mean, grid_params, val_start=val_start)
            seed_aggs.append(ev["aggregate"])
        split_res["pod_lstm_r20_3seed"] = {
            "mean": {k: float(np.mean([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
            "std": {k: float(np.std([s[k] for s in seed_aggs])) for k in seed_aggs[0]},
            "seeds": seed_aggs,
        }
        results[split_name] = split_res
        print(f"[{split_name}] summary:", json.dumps({
            k: (v["aggregate"] if "aggregate" in v else v["mean"]) for k, v in split_res.items()
        }, indent=2))
    return results


def main() -> None:
    work_dir = Path(os.environ.get("UGP2_WORK_DIR", "/kaggle/working" if Path("/kaggle").exists() else str(ROOT)))
    data_dir = Path(os.environ.get("UGP2_DATA_DIR", "/tmp/c22_data" if Path("/kaggle").exists() else str(work_dir / "data")))
    ref_dir = Path(os.environ.get("UGP2_REF_DIR", "/tmp/c22_ref" if Path("/kaggle").exists() else str(work_dir / "ref")))
    ensure_data(data_dir, ref_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running Stage 1 on device:", device)

    grid_params = load_grid_and_params(data_dir)
    train_cases = load_cases_h5(data_dir / "Challenge2_2_train.h5")
    test_cases = load_cases_h5(data_dir / "Challenge2_2_test_input.h5")

    dmd_check = verify_dmd_vs_official(train_cases, test_cases, ref_dir / "Challenge2_2_test_DMD.h5", grid_params)
    print("DMD verification:", json.dumps(dmd_check, indent=2))

    physics_audit = audit_physics_and_pod(train_cases, grid_params)
    print("Physics & POD audit:", json.dumps(physics_audit, indent=2))

    cv_results = run_cv_benchmarks(train_cases, grid_params, device=device)

    out_path = work_dir / "stage1_results.json"
    with open(out_path, "w") as f:
        json.dump({"dmd_check": dmd_check, "physics_audit": physics_audit, "cv_results": cv_results}, f, indent=2)
    print("Saved Stage 1 results to", out_path)


if __name__ == "__main__":
    main()
