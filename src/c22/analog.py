"""Analog (periodic-replay) forecaster for seen (alpha0, f_P) conditions.

Find the training window whose pitch kinematics match the query over the whole
200-step horizon and whose velocity matches the 70-frame hindcast best, then
replay what followed it. Uses only training data and the given hindcast. It is
essentially exact when the post-transient wake is phase-locked to the forcing and
has nothing to offer for unseen conditions.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _flat(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return np.concatenate([ux.reshape(len(ux), -1), uy.reshape(len(uy), -1)], axis=1)


def analog_forecast(
    lib_ux: np.ndarray,
    lib_uy: np.ndarray,
    lib_alpha: np.ndarray,
    hind_ux: np.ndarray,
    hind_uy: np.ndarray,
    query_alpha: np.ndarray,
    mean_ux: np.ndarray,
    mean_uy: np.ndarray,
    nt_fore: int = 130,
    kin_tol_deg: float = 1e-2,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, int]]:
    """Return (ux_pred, uy_pred, hindcast_nmse, start) or None if no kinematic match.

    lib_*: training trajectory of the same condition, [T, ny, nx] / [T].
    hind_*: [nt_hind, ny, nx]; query_alpha: [nt_hind + nt_fore] degrees.
    """
    nt_hind = len(hind_ux)
    total = nt_hind + nt_fore
    lib = _flat(lib_ux, lib_uy)
    hist = _flat(hind_ux, hind_uy)
    mean = np.concatenate([mean_ux.ravel(), mean_uy.ravel()])
    denom = ((hist - mean) ** 2).sum(axis=1)

    best_err, best_start = np.inf, -1
    for s in range(0, len(lib) - total + 1):
        if np.max(np.abs(lib_alpha[s : s + total] - query_alpha[:total])) > kin_tol_deg:
            continue
        err = float((((lib[s : s + nt_hind] - hist) ** 2).sum(axis=1) / denom).mean())
        if err < best_err:
            best_err, best_start = err, s
    if best_start < 0:
        return None
    s = best_start
    return lib_ux[s + nt_hind : s + total].copy(), lib_uy[s + nt_hind : s + total].copy(), best_err, s
