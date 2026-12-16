"""Blow-up guard for hindcast adaptation (Stage 5). NumPy only, so it can be tested without JAX."""

from __future__ import annotations

import numpy as np

GUARD_K = 1.5


def guard_fires(z_hind: np.ndarray, z_fore: np.ndarray, k: float = GUARD_K) -> np.ndarray:
    """Per-seed flags: True where the forecast swings further from the hindcast mean than k x the hindcast did.

    z_hind [T_h, r] (shared by all seeds); z_fore [seeds, T_f, r]."""
    zbar = z_hind.mean(axis=0)
    a_h = np.linalg.norm(z_hind - zbar, axis=-1).max()
    a_f = np.linalg.norm(z_fore - zbar, axis=-1).max(axis=-1)
    # A non-finite forecast is the extreme blow-up: always fire (NaN > x is False, so test it explicitly).
    return ~np.isfinite(a_f) | (a_f > k * a_h)


def guarded(z_hind: np.ndarray, z_plain: np.ndarray, z_adapt: np.ndarray, k: float = GUARD_K):
    """Adapted forecast per seed, replaced by the plain one where the guard fires. Returns (z, fired)."""
    fired = guard_fires(z_hind, z_adapt, k)
    return np.where(fired[:, None, None], z_plain, z_adapt), fired


def finite_seeds(z: np.ndarray) -> np.ndarray:
    """Per-seed flags: True where every value of the forecast is finite. z [seeds, T, r]."""
    return np.isfinite(z).reshape(len(z), -1).all(axis=-1)
