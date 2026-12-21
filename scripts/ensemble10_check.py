"""Exploratory: is a 10-seed ensemble (seeds 2025-29 + 2030-34) better than the 5-seed ones on lowfreq_a30?

Averaging the two guarded ensemble means equals the 10-member ensemble mean (no seed was dropped), and the challenge
metric is convex in the forecast, so the 10-seed error cannot exceed the average of the two 5-seed errors."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22.data import load_cases_h5  # noqa: E402
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean  # noqa: E402

HELD = [("a30", "f0p05"), ("a30", "f0p1")]
train = load_cases_h5(ROOT / "challenge_2_2/data/Challenge2_2_train.h5")
mean = compute_train_velocity_mean({k: v for k, v in train.items() if k not in HELD})
A = np.load(ROOT / "results/stage6/stage6_lowfreq_a30.preds.npz")
B = np.load(ROOT / "results/stage7/stage7_seeds_lowfreq_a30.preds.npz")


def score(pred, key):
    name, w = key.split("|")[1].split("@")
    a, f = name.split("_")
    c, w = train[(a, f)], int(w)
    return compute_rollout_metrics(pred[0], pred[1], c.ux[w + 70:w + 200], c.uy[w + 70:w + 200], *mean)["mean_nmse"]


keys = [k for k in A.files if k.startswith("guarded|")]
rows = []
for k in keys:
    a, b = A[k].astype(np.float64), B[k].astype(np.float64)
    rows.append((k.split("|")[1], score(a, k), score(b, k), score((a + b) / 2, k)))
for r in rows:
    print(f"{r[0]:14s} seeds25-29 {r[1]:.3f}  seeds30-34 {r[2]:.3f}  10 seeds {r[3]:.3f}")
m = np.mean([r[1:] for r in rows], axis=0)
print(f"MEAN           seeds25-29 {m[0]:.4f}  seeds30-34 {m[1]:.4f}  10 seeds {m[2]:.4f}  (average of the two 5-seed numbers {(m[0]+m[1])/2:.4f})")
print("worst window:", [round(max(r[i] for r in rows), 3) for i in (1, 2, 3)])
