"""Stage 7 calibration (exploratory): does a replay's fit to the second half of the given frames predict its 130-step error?

Every training case and window; library = the same-frequency run at the other angle (phase-aligned, mean-shifted).
Self-check: replay frames 35-69 from frames 0-34. Forecast: replay frames 70-199 from frames 0-69. Both with the challenge metric."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22.analog import analog_forecast  # noqa: E402
from c22.data import load_cases_h5  # noqa: E402
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean  # noqa: E402


def replay(case_u, case_v, alpha_q, lib, shift, mean, nh, nf):
    g = analog_forecast(lib.ux, lib.uy, lib.alpha.ravel() + shift, case_u[:nh], case_v[:nh], alpha_q[:nh + nf],
                        *mean, nt_fore=nf, kin_tol_deg=0.05)
    if g is None:
        return None
    s = g[3]
    return g[0] + case_u[:nh].mean(0) - lib.ux[s:s + nh].mean(0), g[1] + case_v[:nh].mean(0) - lib.uy[s:s + nh].mean(0)


def main() -> None:
    train = load_cases_h5(ROOT / "challenge_2_2/data/Challenge2_2_train.h5")
    mean = compute_train_velocity_mean(train)
    rows = []
    for (a, f), c in sorted(train.items()):
        other = "a25" if a == "a30" else "a30"
        lib, shift = train[(other, f)], float(a[1:]) - float(other[1:])
        for w in range(100, 601, 50):
            u, v, al = c.ux[w:w + 200], c.uy[w:w + 200], c.alpha.ravel()[w:w + 200]
            sc = replay(u, v, al, lib, shift, mean, 35, 35)
            fc = replay(u, v, al, lib, shift, mean, 70, 130)
            if sc is None or fc is None:
                continue
            s = compute_rollout_metrics(*sc, u[35:70], v[35:70], *mean)["mean_nmse"]
            e = compute_rollout_metrics(*fc, u[70:200], v[70:200], *mean)["mean_nmse"]
            rows.append({"case": f"{a}_{f}", "w": w, "selfcheck": s, "forecast": e})
    (ROOT / "results/stage7").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/stage7/stage7_calib.json").write_text(json.dumps(rows, indent=1))
    sc = np.array([r["selfcheck"] for r in rows]); fe = np.array([r["forecast"] for r in rows])
    print(len(rows), "windows; Spearman-like rank corr", round(float(np.corrcoef(np.argsort(np.argsort(sc)), np.argsort(np.argsort(fe)))[0, 1]), 3))
    for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.3), (0.3, 1), (1, 99)):
        m = (sc >= lo) & (sc < hi)
        if m.any():
            print(f"selfcheck [{lo},{hi}): n={m.sum():3d} forecast median {np.median(fe[m]):.3f} max {fe[m].max():.3f}")
    for r in rows:
        if r["selfcheck"] < 0.15 and r["case"].split("_")[1] in ("f0p05", "f0p1", "f0p15", "f0p2"):
            print("  low-f pass:", r["case"], r["w"], round(r["selfcheck"], 3), "->", round(r["forecast"], 3))


if __name__ == "__main__":
    main()
