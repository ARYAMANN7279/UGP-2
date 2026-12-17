"""Exploratory probe (not pre-registered): does shedding strength obey a delay law that transfers across mean angle?

Law: envelope(t) = c0 + c1 * alpha(t - tau). (c0, c1, tau) are fitted on a25_f0p05 only, then rescaled by one number
taken from the 70 given frames, and scored on a30_f0p05 (never used in the fit). Compared with the envelope of the
neural model's held-out forecasts (Stage 6, guarded) and with holding the given frames' envelope constant."""

from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
SOS = butter(6, [0.17, 0.40], btype="band", fs=10, output="sos")


def envelope(uy, slow_mean):
    b = sosfiltfilt(SOS, uy.reshape(len(uy), -1) - slow_mean, axis=0)
    return np.sqrt((np.abs(hilbert(b, axis=0)) ** 2).mean(1))


f = h5py.File(ROOT / "challenge_2_2/data/Challenge2_2_train.h5", "r")
uy25, al25 = f["a25/f0p05/uy"][()].astype(float), f["a25/f0p05/alpha"][()].ravel()
uy30, al30 = f["a30/f0p05/uy"][()].astype(float), f["a30/f0p05/alpha"][()].ravel()
mu25, mu30 = uy25.reshape(800, -1).mean(0), uy30.reshape(800, -1).mean(0)
E25, E30 = envelope(uy25, mu25), envelope(uy30, mu30)

t = np.arange(250, 750)
best = None
for lag in range(200):
    X = np.c_[np.ones(len(t)), al25[t - lag] - 25.0]
    c = np.linalg.lstsq(X, E25[t], rcond=None)[0]
    err = np.mean((X @ c - E25[t]) ** 2)
    if best is None or err < best[0]:
        best = (err, lag, c)
_, lag, (c0, c1) = best
print(f"fitted on 25 deg only: delay {lag / 10:.1f} time units, c1/c0 = {c1 / c0:+.3f} per degree")

preds = np.load(ROOT / "results/stage6/stage6_lowfreq_a30.preds.npz")
tot = {"delay law": [], "neural model": [], "constant": []}
for w in (100, 130, 170, 230):
    fut = np.arange(w + 70, w + 200)
    law = c0 + c1 * (al30[np.arange(w, w + 200) - lag] - 25.0)  # absolute angle: same origin as the fit
    hind_env = envelope(uy30[w:w + 70], mu30)
    core = slice(15, 55)  # away from filter edges
    law = law * hind_env[core].mean() / law[:70][core].mean()
    seq = np.concatenate([uy30[w:w + 70], preds[f"guarded|a30_f0p05@{w}"][1].astype(float)])
    cand = {"delay law": law[70:], "neural model": envelope(seq, mu30)[70:], "constant": np.full(130, hind_env[core].mean())}
    truth = E30[fut]
    row = []
    for k, v in cand.items():
        e = np.sqrt(np.mean((v - truth) ** 2)) / truth.mean()
        tot[k].append(e)
        row.append(f"{k} {100 * e:5.1f}%")
    print(f"window {w}:  " + "   ".join(row))
print("mean error in shedding strength:", {k: f"{100 * np.mean(v):.1f}%" for k, v in tot.items()})
