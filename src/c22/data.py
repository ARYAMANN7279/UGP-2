"""HDF5 data loading, geometry masks, and regime-disjoint splits for Challenge 2.2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np


CaseKey = Tuple[str, str]


@dataclass(frozen=True)
class CaseTrajectory:
    """Single pitching-airfoil trajectory loaded in [nt, ny, nx] order."""

    alpha_name: str
    freq_name: str
    alpha0: float
    freq: float
    ux: np.ndarray        # (nt, ny, nx)
    uy: np.ndarray        # (nt, ny, nx)
    alpha: np.ndarray     # (nt_kin,) degrees
    alphadot: np.ndarray  # (nt_kin,) deg/time
    xa: np.ndarray        # (nt_kin, 51)
    ya: np.ndarray        # (nt_kin, 51)


def parse_case_params(a_name: str, f_name: str) -> Tuple[float, float]:
    """Convert HDF5 group names like ('a28', 'f0p25') into numeric (alpha0, f_P)."""
    alpha0 = float(a_name[1:].replace("p", "."))
    freq = float(f_name[1:].replace("p", "."))
    return alpha0, freq


def load_grid_and_params(data_dir: str | Path) -> Dict[str, np.ndarray | float]:
    """Load Challenge 2.2 grid coordinates and non-dimensional simulation parameters."""
    data_dir = Path(data_dir)
    with h5py.File(data_dir / "Challenge2_2_grid.h5", "r") as f:
        x = f["x"][:].ravel().astype(np.float64)
        y = f["y"][:].ravel().astype(np.float64)
    with h5py.File(data_dir / "Challenge2_2_parameters.h5", "r") as f:
        params = {k: float(f[k][:].ravel()[0]) for k in f.keys()}
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    X, Y = np.meshgrid(x, y, indexing="xy")  # shape (ny, nx): X[iy, ix], Y[iy, ix]
    return {"x": x, "y": y, "dx": dx, "dy": dy, "X": X, "Y": Y, **params}


def load_cases_h5(h5_path: str | Path) -> Dict[CaseKey, CaseTrajectory]:
    """Load all /(aXX)/(fYY) trajectories from train or test_input HDF5 files."""
    cases: Dict[CaseKey, CaseTrajectory] = {}
    with h5py.File(h5_path, "r") as f:
        for a_name in sorted(f.keys()):
            if not a_name.startswith("a"):
                continue
            for f_name in sorted(f[a_name].keys()):
                g = f[a_name][f_name]
                a0, fp = parse_case_params(a_name, f_name)
                cases[(a_name, f_name)] = CaseTrajectory(
                    alpha_name=a_name,
                    freq_name=f_name,
                    alpha0=a0,
                    freq=fp,
                    ux=g["ux"][:].astype(np.float64),
                    uy=g["uy"][:].astype(np.float64),
                    alpha=g["alpha"][:].ravel().astype(np.float64),
                    alphadot=g["alphadot"][:].ravel().astype(np.float64),
                    xa=g["xa"][:].astype(np.float64),
                    ya=g["ya"][:].astype(np.float64),
                )
    return cases


def compute_body_distance(X: np.ndarray, Y: np.ndarray, xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance [nt, ny, nx] from each grid cell to the flat-plate markers."""
    # X, Y: (ny, nx); xa, ya: (nt, n_markers)
    dx = X[None, :, :, None] - xa[:, None, None, :]
    dy = Y[None, :, :, None] - ya[:, None, None, :]
    return np.sqrt(np.min(dx * dx + dy * dy, axis=-1))


def build_fluid_mask(
    X: np.ndarray,
    Y: np.ndarray,
    xa: np.ndarray,
    ya: np.ndarray,
    body_radius: float = 0.24,
    border: int = 2,
) -> np.ndarray:
    """Boolean mask [nt, ny, nx] of interior fluid points away from body & open boundaries."""
    dist = compute_body_distance(X, Y, xa, ya)
    mask = dist > body_radius
    if border > 0:
        mask[:, :border, :] = False
        mask[:, -border:, :] = False
        mask[:, :, :border] = False
        mask[:, :, -border:] = False
    return mask


def get_lro_validation_folds(all_train_keys: List[CaseKey]) -> Dict[str, List[CaseKey]]:
    """
    Construct regime-disjoint Leave-Regime-Out (LRO) validation splits mirroring
    all Challenge 2.2 OOD failure modes (lock-in resonance, interpolation, extrapolation).
    """
    train_set = set(all_train_keys)
    folds = {
        # Mirrors f_P in {0.23, 0.27} lock-in near natural shedding f_N ~ 0.24
        "near_resonance_f0p25": [k for k in [("a25", "f0p25"), ("a30", "f0p25")] if k in train_set],
        # Mirrors frequency interpolation (e.g., f_P in {0.15, 0.45})
        "freq_interp": [k for k in [("a25", "f0p2"), ("a30", "f0p2"), ("a25", "f0p35"), ("a30", "f0p35")] if k in train_set],
        # Mirrors frequency extrapolation (f_P = 0.6 > 0.5)
        "freq_extrap_f0p5": [k for k in [("a25", "f0p5"), ("a30", "f0p5")] if k in train_set],
    }
    return folds
