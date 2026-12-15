"""Local scoreboard: Challenge 2.2 subscores on held-out parts of the training data.

The blind test truth is withheld by the organisers, so nothing here scores the real submission.
The per-step error is the one in Challenge2_2_evaluate.m.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

from c22.data import get_lro_validation_folds, load_cases_h5
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean
from c22.periodic import periodic_forecast

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "challenge_2_2" / "data"
RESULTS = ROOT / "results"
ENTRIES = RESULTS / "scorecard"
LRO = ["near_resonance_f0p25", "freq_interp", "freq_extrap_f0p5"]
SPLITS = ["in_sample_future"] + LRO


@lru_cache(maxsize=1)
def _train():
    return load_cases_h5(DATA / "Challenge2_2_train.h5")


@lru_cache(maxsize=1)
def _splits():
    """split -> (held-out case keys, window starts, training mean, official all-data mean)."""
    train = _train()
    folds = get_lro_validation_folds(sorted(train))
    official = compute_train_velocity_mean(train)
    out = {"in_sample_future": (sorted(train), [600], compute_train_velocity_mean(train, t_end=600), official)}
    for name, val in folds.items():
        rest = {k: v for k, v in train.items() if k not in val}
        out[name] = (sorted(val), [100, 300, 500], compute_train_velocity_mean(rest), official)
    return out


def _items():
    for split, (keys, starts, mean, official) in _splits().items():
        for k in keys:
            for s in starts:
                yield split, f"{k[0]}_{k[1]}@{s}", _train()[k], s, mean, official


def write_validation_inputs(path: str) -> str:
    """Hindcasts and kinematics to forecast from. A model must train without the split's held-out cases."""
    n = 0
    with h5py.File(path, "w") as f:
        for split, item, c, s, _, _ in _items():
            g = f.create_group(f"{split}/{item}")
            g["ux"], g["uy"] = c.ux[s : s + 70], c.uy[s : s + 70]
            g["alpha"], g["alphadot"] = c.alpha[s : s + 200], c.alphadot[s : s + 200]
            g.attrs["freq"] = c.freq
            n += 1
    return (f"wrote {n} items to {path}. Submit an h5 with /<split>/<case>@<start>/ux and uy, shape (130, 60, 60). "
            "in_sample_future: train on frames 0-599 only; other splits: train without that split's cases.")


def score_predictions(path: str, name: str) -> dict:
    if not name or any(ch in name for ch in "/\\."):
        raise ValueError("name must be non-empty, without / \\ or .")
    splits: dict = {}
    with h5py.File(path, "r") as f:
        for split, item, c, s, mean, official in _items():
            key = f"{split}/{item}"
            if key not in f:
                continue
            ux, uy = f[key]["ux"][:], f[key]["uy"][:]
            if ux.shape != (130, *c.ux.shape[1:]) or uy.shape != ux.shape:
                raise ValueError(f"{key}: expected shape (130, 60, 60), got {ux.shape} and {uy.shape}")
            truth = c.ux[s + 70 : s + 200], c.uy[s + 70 : s + 200]
            m = compute_rollout_metrics(ux, uy, *truth, *mean)
            t = m["nmse_t"]
            splits.setdefault(split, {})[item] = {
                "nmse": m["mean_nmse"],
                "nmse_steps_1_30": float(t[:30].mean()),
                "nmse_steps_31_80": float(t[30:80].mean()),
                "nmse_steps_81_130": float(t[80:].mean()),
                "final_amp_ratio": m["final_amp_ratio"],
                "final_phase_cos": m["final_phase_cos"],
                "nmse_official_mean": compute_rollout_metrics(ux, uy, *truth, *official)["mean_nmse"],
            }
    if not splits:
        raise ValueError("no /<split>/<case>@<start> groups found; see write_validation_inputs")
    expected = {sp: len(v[0]) * len(v[1]) for sp, v in _splits().items()}
    entry = {"name": name, "splits": {}}
    for sp, items in splits.items():
        entry["splits"][sp] = {
            "nmse": float(np.mean([v["nmse"] for v in items.values()])),
            "amp": float(np.mean([v["final_amp_ratio"] for v in items.values()])),
            "cos": float(np.mean([v["final_phase_cos"] for v in items.values()])),
            "scored": len(items),
            "expected": expected[sp],
            "cases": items,
        }
    ENTRIES.mkdir(parents=True, exist_ok=True)
    (ENTRIES / f"{name}.json").write_text(json.dumps(entry, indent=1))
    return entry


def _entries() -> dict:
    """name -> split -> {nmse, amp, cos, scored, expected, cases}, from past runs and scored files."""
    out: dict = {}
    for path in sorted((RESULTS / "stage3").glob("stage3_results_*.json")):
        for split, configs in json.loads(path.read_text()).items():
            for config, res in configs.items():
                for tag in ("plain", "adapted"):
                    if tag not in res:
                        continue
                    e, cases = res[tag]["ensemble"], res[tag]["per_case"]
                    out.setdefault(f"{config}:{tag}", {})[split] = {
                        "nmse": e["mean_nmse"], "amp": e["final_amp_ratio"], "cos": e["final_phase_cos"],
                        "scored": len(cases), "expected": len(cases),
                        "cases": {k: {"nmse": v["mean_nmse"], **{x: v[x] for x in ("final_amp_ratio", "final_phase_cos")}}
                                  for k, v in cases.items()},
                    }
    past = RESULTS / "stage3" / "periodic_baseline.json"
    if past.exists():
        windows = json.loads(past.read_text())["train_windows"]
        for split, (keys, starts, _, _) in _splits().items():
            if split not in LRO:  # it was not run on the in-sample window
                continue
            names = [f"{k[0]}_{k[1]}@{s}" for k in keys for s in starts]
            got = {n: windows[n] for n in names if n in windows}
            if got:
                out.setdefault("periodic", {})[split] = {
                    "nmse": float(np.mean([v["mean_nmse"] for v in got.values()])),
                    "amp": float(np.mean([v["final_amp_ratio"] for v in got.values()])),
                    "cos": float(np.mean([v["final_phase_cos"] for v in got.values()])),
                    "scored": len(got), "expected": len(names),
                    "cases": {n: {"nmse": v["mean_nmse"], "final_amp_ratio": v["final_amp_ratio"],
                                  "final_phase_cos": v["final_phase_cos"]} for n, v in got.items()},
                }
    for path in sorted(ENTRIES.glob("*.json")):
        entry = json.loads(path.read_text())
        out[entry["name"]] = entry["splits"]
    return out


def leaderboard() -> list:
    """One row per entry, best leave-regime-out average first."""
    rows = []
    for name, splits in _entries().items():
        full = all(s in splits and splits[s]["scored"] == splits[s]["expected"] for s in LRO)
        row = {"entry": name, "lro_average": float(np.mean([splits[s]["nmse"] for s in LRO])) if full else None}
        # Spread across cases: the organisers also score the NMSE standard deviation.
        row["lro_case_std"] = (float(np.std([c["nmse"] for s in LRO for c in splits[s]["cases"].values()]))
                               if full else None)
        row.update({s: splits[s]["nmse"] if s in splits else None for s in SPLITS})
        rows.append(row)
    return sorted(rows, key=lambda r: (r["lro_average"] is None, r["lro_average"] or 0))


def case_scores(entry: str, split: str) -> dict:
    entries = _entries()
    if entry not in entries or split not in entries[entry]:
        raise ValueError(f"unknown entry or split; entries: {sorted(entries)}; splits: {SPLITS}")
    return entries[entry][split]["cases"]


def blind_report(path: str) -> dict:
    """Sanity numbers for a blind submission. NOT accuracy: there is no truth."""
    test = load_cases_h5(DATA / "Challenge2_2_test_input.h5")
    mean = _splits()["in_sample_future"][3]
    out = {}
    with h5py.File(path, "r") as f:
        for k, c in sorted(test.items()):
            p = [f[k[0]][k[1]][v][:] for v in ("ux", "uy")]
            h = [c.ux, c.uy]
            step = np.mean([np.sqrt(sum(np.mean((x[i + 1] - x[i]) ** 2) for x in h)) for i in range(69)])
            row = {
                "start_jump_in_steps": float(np.sqrt(sum(np.mean((q[0] - x[-1]) ** 2) for q, x in zip(p, h))) / step),
                "max_speed_ratio": float(max(np.abs(q).max() for q in p) / max(np.abs(x).max() for x in h)),
            }
            cyc = periodic_forecast(c.ux, c.uy, c.freq, 0.1, *mean)
            if cyc is not None and cyc[2] <= 1e-2:
                num = sum(np.sum((q - r) ** 2) for q, r in zip(p, cyc[:2]))
                den = sum(np.sum((r - m) ** 2) for r, m in zip(cyc[:2], mean))
                row["nmse_vs_periodic"] = float(num / den)
            out[f"{k[0]}_{k[1]}"] = row
    return out
