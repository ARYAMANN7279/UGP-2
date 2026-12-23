"""Compare a candidate results file with the current one (Stage 16 adoption check).

For every blind case: whether the forecast is finite, how much it changed (energy of the difference over the current
forecast's fluctuation energy), and the forecast size against the 70 given frames (rms of the temporal fluctuation,
forecast over given, both velocity components), for the candidate and for the current file.

Usage: python scripts/check_low_swap.py NEW_H5 OLD_H5 TEST_INPUT_H5
"""

import sys

import h5py
import numpy as np


def cases(f):
    return [(a, fr) for a in f if a.startswith("a") for fr in f[a]]


def load(f, a, fr):
    return np.stack([np.asarray(f[a][fr]["ux"]), np.asarray(f[a][fr]["uy"])])  # (2, T, ny, nx)


def fluct_rms(u):
    return float(np.sqrt(np.mean((u - u.mean(axis=1, keepdims=True)) ** 2)))


def main() -> None:
    new, old, given = (h5py.File(p, "r") for p in sys.argv[1:4])
    assert sorted(cases(new)) == sorted(cases(old)), "different case lists"
    changed = []
    print(f"{'case':12s} {'finite':>6s} {'change':>8s} {'size new':>9s} {'size old':>9s}")
    for a, fr in sorted(cases(old)):
        un, uo, ug = load(new, a, fr), load(old, a, fr), load(given, a, fr)
        energy = np.mean((uo - uo.mean(axis=1, keepdims=True)) ** 2)
        change = float(np.mean((un - uo) ** 2) / energy)
        if change > 1e-20:
            changed.append(f"{a}_{fr}")
        g = fluct_rms(ug)
        print(f"{a}_{fr:8s} {str(bool(np.isfinite(un).all())):>6s} {change:8.2e} {fluct_rms(un) / g:9.2f} {fluct_rms(uo) / g:9.2f}")
    print("changed cases:", changed)


if __name__ == "__main__":
    main()
