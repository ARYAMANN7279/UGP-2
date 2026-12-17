"""Stage 7 cheap forecasters on the lowfreq_a30 windows (laptop, NumPy only).

A: replay of the same-frequency training run at the other angle, aligned in pitching phase,
   shifted by the difference of the given frames' mean. H: the given frames' mean, held constant."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22.analog import analog_forecast  # noqa: E402
from c22.data import load_cases_h5  # noqa: E402
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean  # noqa: E402

WINDOWS = [100, 130, 170, 230]
HELD = [("a30", "f0p05"), ("a30", "f0p1")]


def main() -> None:
    train = load_cases_h5(ROOT / "challenge_2_2/data/Challenge2_2_train.h5")
    mean = compute_train_velocity_mean({k: v for k, v in train.items() if k not in HELD})
    out, rows = {}, []
    for k in HELD:
        c, other = train[k], train[("a25", k[1])]
        shift = 30.0 - 25.0  # same pitching phase <=> alpha differs by alpha0
        for w in WINDOWS:
            hu, hv = c.ux[w:w + 70], c.uy[w:w + 70]
            got = analog_forecast(other.ux, other.uy, other.alpha.ravel() + shift, hu, hv,
                                  c.alpha.ravel()[w:w + 200], *mean, kin_tol_deg=0.05)
            s = got[3]
            du, dv = hu.mean(0) - other.ux[s:s + 70].mean(0), hv.mean(0) - other.uy[s:s + 70].mean(0)
            preds = {"A": (got[0] + du, got[1] + dv),
                     "H": (np.repeat(hu.mean(0)[None], 130, 0), np.repeat(hv.mean(0)[None], 130, 0))}
            name = f"{k[0]}_{k[1]}@{w}"
            for tag, p in preds.items():
                out[f"{tag}|{name}"] = np.stack(p).astype(np.float16)
                m = compute_rollout_metrics(*p, c.ux[w + 70:w + 200], c.uy[w + 70:w + 200], *mean)
                rows.append((tag, name, m["mean_nmse"]))
    np.savez_compressed(ROOT / "results/stage7/stage7_local.preds.npz", **out)
    for r in rows:
        print(f"{r[0]} {r[1]:16s} NMSE {r[2]:.3f}")
    for tag in ("A", "H"):
        print(tag, "mean", round(float(np.mean([r[2] for r in rows if r[0] == tag])), 4))


if __name__ == "__main__":
    main()
