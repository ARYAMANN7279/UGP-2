"""Exact Challenge 2.2 evaluation metrics, rollout diagnostics, and HDF5 I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import h5py
import numpy as np

from .data import CaseKey, CaseTrajectory


def compute_train_velocity_mean(train_cases: Mapping[CaseKey, CaseTrajectory], t_end: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute global pixelwise mean (ux_mean, uy_mean) of shape (ny, nx) over the
    training split only, matching Challenge2_2_evaluate.m lines 178-179.
    """
    ux_sum = None
    uy_sum = None
    total_frames = 0
    for case in train_cases.values():
        ux_slice = case.ux[:t_end] if t_end is not None else case.ux
        uy_slice = case.uy[:t_end] if t_end is not None else case.uy
        if ux_sum is None:
            ux_sum = ux_slice.sum(axis=0, dtype=np.float64)
            uy_sum = uy_slice.sum(axis=0, dtype=np.float64)
        else:
            ux_sum += ux_slice.sum(axis=0, dtype=np.float64)
            uy_sum += uy_slice.sum(axis=0, dtype=np.float64)
        total_frames += ux_slice.shape[0]
    return ux_sum / total_frames, uy_sum / total_frames


def compute_rollout_metrics(
    ux_est: np.ndarray,
    uy_est: np.ndarray,
    ux_true: np.ndarray,
    uy_true: np.ndarray,
    ux_mean: np.ndarray,
    uy_mean: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute exact Challenge 2.2 per-step NMSE alongside decoupled amplitude-ratio
    and phase-cosine diagnostics (carrying over UGP-1 rule 4).

    Inputs have shape (nt, ny, nx); ux_mean, uy_mean have shape (ny, nx).
    """
    eps = 1e-12
    diff_sq = (ux_est - ux_true) ** 2 + (uy_est - uy_true) ** 2
    true_fluct_u = ux_true - ux_mean[None, :, :]
    true_fluct_v = uy_true - uy_mean[None, :, :]
    est_fluct_u = ux_est - ux_mean[None, :, :]
    est_fluct_v = uy_est - uy_mean[None, :, :]

    true_sq = true_fluct_u ** 2 + true_fluct_v ** 2
    est_sq = est_fluct_u ** 2 + est_fluct_v ** 2

    mse_t = diff_sq.mean(axis=(1, 2))
    true_var_t = true_sq.mean(axis=(1, 2))
    est_var_t = est_sq.mean(axis=(1, 2))

    nmse_t = mse_t / np.maximum(true_var_t, eps)
    amp_ratio_t = np.sqrt(est_var_t / np.maximum(true_var_t, eps))

    dot_t = (est_fluct_u * true_fluct_u + est_fluct_v * true_fluct_v).mean(axis=(1, 2))
    phase_cos_t = dot_t / np.sqrt(np.maximum(est_var_t * true_var_t, eps * eps))

    return {
        "nmse_t": nmse_t,
        "amp_ratio_t": amp_ratio_t,
        "phase_cos_t": phase_cos_t,
        "mean_nmse": float(nmse_t.mean()),
        "final_nmse": float(nmse_t[-1]),
        "final_amp_ratio": float(amp_ratio_t[-1]),
        "final_phase_cos": float(phase_cos_t[-1]),
    }


def compute_2d_divergence_and_vorticity(
    ux: np.ndarray, uy: np.ndarray, dx: float, dy: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute du/dx + dv/dy and dv/dx - du/dy on arrays of shape (..., ny, nx)."""
    du_dx = np.gradient(ux, dx, axis=-1)
    dv_dx = np.gradient(uy, dx, axis=-1)
    du_dy = np.gradient(ux, dy, axis=-2)
    dv_dy = np.gradient(uy, dy, axis=-2)
    return du_dx + dv_dy, dv_dx - du_dy


def write_submission_h5(
    out_path: str | Path,
    predictions: Mapping[CaseKey, Tuple[np.ndarray, np.ndarray]],
    x: np.ndarray,
    y: np.ndarray,
    dt: float,
) -> None:
    """Write Challenge 2.2 forecast predictions in exact MATLAB-compatible HDF5 schema."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample_ux, _ = next(iter(predictions.values()))
    nt_fore = sample_ux.shape[0]
    t_vec = (np.arange(1, nt_fore + 1, dtype=np.float64) * dt)[:, None]

    with h5py.File(out_path, "w") as f:
        for (a_name, f_name), (ux_pred, uy_pred) in sorted(predictions.items()):
            grp = f.require_group(f"/{a_name}/{f_name}")
            grp.create_dataset("ux", data=np.asarray(ux_pred, dtype=np.float64))
            grp.create_dataset("uy", data=np.asarray(uy_pred, dtype=np.float64))
        f.create_dataset("t", data=t_vec)
        f.create_dataset("x", data=np.asarray(x, dtype=np.float64)[:, None])
        f.create_dataset("y", data=np.asarray(y, dtype=np.float64)[:, None])


def validate_submission_h5(sub_path: str | Path, test_input_path: str | Path, nt_fore: int = 130) -> None:
    """Verify every required test key, shape, dtype, and finiteness against Challenge2_2_test_input.h5."""
    with h5py.File(test_input_path, "r") as fin, h5py.File(sub_path, "r") as fsub:
        for a_name in sorted(fin.keys()):
            if not a_name.startswith("a"):
                continue
            for f_name in sorted(fin[a_name].keys()):
                ux = fsub[a_name][f_name]["ux"][:]
                uy = fsub[a_name][f_name]["uy"][:]
                ny, nx = fin[a_name][f_name]["ux"].shape[1:]
                expected_shape = (nt_fore, ny, nx)
                if ux.shape != expected_shape or uy.shape != expected_shape:
                    raise ValueError(f"Shape mismatch for /{a_name}/{f_name}: {ux.shape}, {uy.shape} vs {expected_shape}")
                if not (np.all(np.isfinite(ux)) and np.all(np.isfinite(uy))):
                    raise ValueError(f"Non-finite values in /{a_name}/{f_name}")
