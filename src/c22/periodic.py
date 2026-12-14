"""Periodic-extrapolation baseline: continue the hindcast at the pitching frequency."""

from __future__ import annotations

import numpy as np

HIND = 70
FIT = 55  # frames used to fit in the blind self-check; frames FIT..HIND are held out
KMAX = 8


def design(t: np.ndarray, freq: float, k: int) -> np.ndarray:
    w = 2 * np.pi * freq * np.outer(t, np.arange(1, k + 1))
    return np.hstack([np.ones((len(t), 1)), np.cos(w), np.sin(w)])


def periodic_forecast(hind_ux, hind_uy, freq: float, dt: float, mean_ux, mean_uy, nt_fore=130):
    """Harmonic fit per pixel; the harmonic count is chosen from the hindcast alone.

    Returns (ux_pred, uy_pred, check_nmse, k), or None if the hindcast holds less than one pitching period.
    """
    nt, ny, nx = hind_ux.shape
    if freq * dt * nt < 1.0:
        return None
    y = np.hstack([hind_ux.reshape(nt, -1), hind_uy.reshape(nt, -1)])
    mean = np.concatenate([np.ravel(mean_ux), np.ravel(mean_uy)])
    t = np.arange(nt + nt_fore) * dt
    best = None
    for k in range(1, KMAX + 1):
        a = design(t[:FIT], freq, k)
        coef = np.linalg.lstsq(a, y[:FIT], rcond=1e-6)[0]
        err = design(t[FIT:nt], freq, k) @ coef - y[FIT:]
        check = float(np.sum(err**2) / np.sum((y[FIT:] - mean) ** 2))
        if best is None or check < best[0]:
            best = (check, k)
    check, k = best
    coef = np.linalg.lstsq(design(t[:nt], freq, k), y, rcond=1e-6)[0]
    pred = design(t[nt:], freq, k) @ coef
    ux, uy = pred.reshape(nt_fore, 2, ny, nx).swapaxes(0, 1)
    return ux, uy, check, k
