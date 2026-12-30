"""Stage 25a: average saved guarded forecasts from models trained with different spectral weights (no retraining)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from stage23_shrink import items, MEAN  # noqa: E402
from c22.metrics import compute_rollout_metrics  # noqa: E402

SETS = {
    "a30 A": {0.1: "results/stage14/stage14_lowfreq_a30.preds.npz", 0.3: "results/stage23/stage23_spec3_lowfreq_a30.preds.npz", 0.6: "results/stage24/stage24_spec6_lowfreq_a30.preds.npz"},
    "a30 B": {0.1: "results/stage14/stage14_seeds_lowfreq_a30.preds.npz", 0.3: "results/stage23/stage23_spec3_seeds_lowfreq_a30.preds.npz", 0.6: "results/stage24/stage24_spec6_seeds_lowfreq_a30.preds.npz"},
    "a25 A": {0.1: "results/stage16/stage16_spec_lowfreq_a25.preds.npz", 0.3: "results/stage24/stage24_spec3_a25_lowfreq_a25.preds.npz"},
    "a25 B": {0.1: "results/stage16/stage16_spec_seeds_lowfreq_a25.preds.npz", 0.3: "results/stage24/stage24_spec3_a25_seeds_lowfreq_a25.preds.npz"},
}

def score(its, preds=None):
    e = []
    for i, (name, w, p, c) in enumerate(its):
        p = p if preds is None else preds[i]
        e.append(compute_rollout_metrics(p[0], p[1], c.ux[w + 70:w + 200], c.uy[w + 70:w + 200], *MEAN)["mean_nmse"])
    return float(np.mean(e)), e

for k, files in SETS.items():
    data = {wt: sorted(items(ROOT / f, "guarded"), key=lambda t: (t[0], t[1])) for wt, f in files.items()}
    keys = [[(n, w) for n, w, _, _ in v] for v in data.values()]
    assert all(kk == keys[0] for kk in keys), f"case mismatch {k}"
    ref = next(iter(data.values()))
    row = {wt: score(v)[0] for wt, v in data.items()}
    pooled = [np.mean([data[wt][i][2] for wt in data], axis=0) for i in range(len(ref))]
    pm, per = score(ref, pooled)
    print(k, {wt: round(v, 4) for wt, v in row.items()}, "pooled", round(pm, 4), "per-case", [round(x, 3) for x in per])
