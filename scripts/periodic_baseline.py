"""Score the periodic-extrapolation baseline on training windows and its self-check on the blind set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22.data import get_lro_validation_folds, load_cases_h5, load_grid_and_params
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean
from c22.periodic import periodic_forecast

data = ROOT / "challenge_2_2" / "data"
dt = float(load_grid_and_params(data)["dt"])
train = load_cases_h5(data / "Challenge2_2_train.h5")
test = load_cases_h5(data / "Challenge2_2_test_input.h5")
folds = get_lro_validation_folds(sorted(train))

all_mean = compute_train_velocity_mean(train)
mean_of = {k: all_mean for k in train}
for val in folds.values():
    fold_mean = compute_train_velocity_mean({k: v for k, v in train.items() if k not in val})
    mean_of.update({k: fold_mean for k in val})

out = {"train_windows": {}, "blind": {}}
for k, c in sorted(train.items()):
    for s in (100, 300, 500):
        got = periodic_forecast(c.ux[s : s + 70], c.uy[s : s + 70], c.freq, dt, *mean_of[k])
        if got is None:
            break
        m = compute_rollout_metrics(*got[:2], c.ux[s + 70 : s + 200], c.uy[s + 70 : s + 200], *mean_of[k])
        out["train_windows"][f"{k[0]}_{k[1]}@{s}"] = {
            "mean_nmse": m["mean_nmse"], "final_amp_ratio": m["final_amp_ratio"],
            "final_phase_cos": m["final_phase_cos"], "check_nmse": got[2], "k": got[3],
        }
        print(f"{k[0]}_{k[1]}@{s}: nmse={m['mean_nmse']:.2e} check={got[2]:.2e} k={got[3]}", flush=True)

for k, c in sorted(test.items()):
    got = periodic_forecast(c.ux, c.uy, c.freq, dt, *all_mean)
    name = f"{k[0]}_{k[1]}"
    out["blind"][name] = None if got is None else {"check_nmse": got[2], "k": got[3]}
    print(name, "blind", "hindcast shorter than one period" if got is None else f"check={got[2]:.2e} k={got[3]}")

(ROOT / "results" / "stage3" / "periodic_baseline.json").write_text(json.dumps(out, indent=1))
