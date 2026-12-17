"""Stage 7 scorer: Stage 6 "mixed", mixture E (equal weights) and W (fitted, leave-one-case-out), per EXPERIMENTS.md.

Reads every *.preds.npz under results/stage6 and results/stage7 (keys "<arm>|<case>@<window>"), prefixed by source:
G (stage6, seeds 2025-2029), Gs (stage7_seeds, seeds 2030-2034), L (stage7_linear), and the laptop A/H.
With per-step NMSE, a mixture's error is the quadratic form w^T Q w, with Q built from the forecasters' errors."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22.data import load_cases_h5  # noqa: E402
from c22.metrics import compute_train_velocity_mean  # noqa: E402

HELD = [("a30", "f0p05"), ("a30", "f0p1")]
WINDOWS = [100, 130, 170, 230]
SOURCES = {"G": "stage6/*lowfreq*.preds.npz", "Gs": "stage7/stage7_seeds*.preds.npz",
           "L": "stage7/stage7_linear*.preds.npz", "": "stage7/stage7_local.preds.npz"}


def load_forecasters() -> dict:
    out = {}
    for prefix, pattern in SOURCES.items():
        for path in sorted((ROOT / "results").glob(pattern)):
            with np.load(path) as z:
                for key in z.files:
                    arm, win = key.split("|")
                    out.setdefault(f"{prefix}{'_' if prefix else ''}{arm}", {})[win] = z[key].astype(np.float64)
    return out


def main() -> None:
    train = load_cases_h5(ROOT / "challenge_2_2/data/Challenge2_2_train.h5")
    mean = compute_train_velocity_mean({k: v for k, v in train.items() if k not in HELD})
    mean = np.stack(mean)  # [2, ny, nx]
    fc = load_forecasters()
    wins = [f"{a}_{f}@{w}" for a, f in HELD for w in WINDOWS]
    fc = {k: v for k, v in fc.items() if all(w in v for w in wins)}
    names = sorted(fc)
    print("forecasters:", names)

    # Q[win] = mean over steps of (E E^T) / truth fluctuation energy, E = forecaster errors at that step.
    Q = {}
    for win in wins:
        (a, f), w = win.split("@")[0].split("_"), int(win.split("@")[1])
        c = train[(a, f)]
        truth = np.stack([c.ux[w + 70:w + 200], c.uy[w + 70:w + 200]])  # [2, 130, ny, nx]
        var = ((truth - mean[:, None]) ** 2).mean(axis=(0, 2, 3))  # per step, as compute_rollout_metrics
        err = np.stack([(fc[n][win] - truth).reshape(2, 130, -1) for n in names])  # [k, 2, 130, p]
        err = err.transpose(2, 0, 1, 3).reshape(130, len(names), -1)  # [130, k, 2p]
        G = np.einsum("tip,tjp->tij", err, err) / err.shape[-1]
        Q[win] = (G / var[:, None, None]).mean(axis=0)

    def nmse(wt, ws):
        return float(np.mean([wt @ Q[x] @ wt for x in ws]))

    def onehot(*ns):
        v = np.zeros(len(names))
        for n in ns:
            v[names.index(n)] = 1.0 / len(ns)
        return v

    def fit(ws):
        k = len(names)
        r = minimize(lambda v: nmse(v, ws), np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}])
        return r.x

    res = {"per_forecaster": {n: {x: nmse(onehot(n), [x]) for x in wins} for n in names}}
    for n in names:
        print(f"{n:12s} mean {nmse(onehot(n), wins):.4f}  worst {max(res['per_forecaster'][n].values()):.4f}")
    cands = {}
    if {"G_plain", "G_guarded"} <= set(names):
        cands["stage6_mixed"] = onehot("G_plain", "G_guarded")
    model = [n for n in names if n.split("_")[0] in ("G", "Gs", "L") and n.split("_")[1] in ("plain", "guarded")]
    if model:
        cands["E"] = onehot(*model)
    # W, leave-one-case-out: weights from one held-out case's windows, scored on the other's.
    by_case = {h: [x for x in wins if x.startswith(f"{h[0]}_{h[1]}@")] for h in HELD}
    loco = []
    for h in HELD:
        other = [x for x in wins if x not in by_case[h]]
        wt = fit(other)
        loco += [nmse(wt, [x]) for x in by_case[h]]
        res[f"W_fit_without_{h[0]}_{h[1]}"] = dict(zip(names, wt.round(3).tolist()))
    w_all = fit(wins)
    res["W_fit_all"] = dict(zip(names, w_all.round(3).tolist()))
    summary = {n: {"mean": nmse(v, wins), "worst": max(nmse(v, [x]) for x in wins), "weights": dict(zip(names, v.round(3).tolist()))}
               for n, v in cands.items()}
    summary["W_loco"] = {"mean": float(np.mean(loco)), "worst": float(max(loco))}
    res["candidates"] = summary
    for n, s in summary.items():
        print(f"{n:12s} mean {s['mean']:.4f}  worst {s['worst']:.4f}")
    print("W weights (all windows):", {k: v for k, v in res["W_fit_all"].items() if v > 0.005})

    # Pre-registered rule (EXPERIMENTS.md, Stage 7).
    if "G_guarded" in names:
        base = {"mean": nmse(onehot("G_guarded"), wins), "worst": max(nmse(onehot("G_guarded"), [x]) for x in wins)}
        e, w = summary.get("E", summary["W_loco"]), summary["W_loco"]
        pick, best = ("W", w) if w["mean"] <= 0.9 * e["mean"] else ("E", e)
        adopt = best["mean"] <= 0.9 * base["mean"] and best["worst"] <= base["worst"]
        res["rule"] = {"guarded_G": base, "pick": pick, "adopt": adopt}
        print(f"rule: guarded G {base['mean']:.4f} (worst {base['worst']:.4f}); pick {pick}; adopt={adopt}")
    (ROOT / "results/stage7/stage7_scores.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
