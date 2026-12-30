"""Stage 20: short-horizon self-check on the blind test inputs themselves.

Each blind case gives 70 frames. A full-data model is given frames 0-39 (plain arm: only the last frame and the
known kinematics are used) and forecasts frames 40-69, which are known. This is the only check available on
real data at alpha0 = 28 deg, where no training data exist.

Usage: python scripts/bifurcation_selfcheck.py --data-dir DIR --test-input FILE --out OUT.json
           (--model model.pkl [--part main|low] | --train CONFIG [--save model.pkl])
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from c22.baselines import fit_pod_basis  # noqa: E402
from c22.data import load_cases_h5, load_grid_and_params  # noqa: E402
from c22.metrics import compute_train_velocity_mean  # noqa: E402
from c22.pipeline import CONFIGS, forecast, train_config  # noqa: E402

CTX, PAD, N_CHECK = 40, 30, 30  # context frames 0..39, check frames 40..69


def padded(case):
    """Shift the case so the pipeline's 70-frame hindcast ends at frame 39 (the first 30 frames are copies of frame 0;
    the plain arm reads only the last hindcast frame)."""
    pad = lambda x: np.concatenate([np.repeat(x[:1], PAD, 0), x], 0)
    return dataclasses.replace(case, ux=pad(case.ux[:CTX]), uy=pad(case.uy[:CTX]), alpha=pad(case.alpha),
                               alphadot=pad(case.alphadot), xa=pad(case.xa), ya=pad(case.ya))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--test-input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--part", default="main")
    ap.add_argument("--train")
    ap.add_argument("--save", type=Path)
    a = ap.parse_args()
    dt = float(load_grid_and_params(a.data_dir)["dt"])
    train = load_cases_h5(a.data_dir / "Challenge2_2_train.h5")
    test = load_cases_h5(a.test_input)
    mux, muy = compute_train_velocity_mean(train)
    if a.model:
        got = pickle.loads(a.model.read_bytes())[a.part]
        models = got if a.part == "low_pool" else [got]  # a pool is averaged member by member (v7)
        label = f"{a.model}:{a.part}"
    else:
        t0 = time.time()
        train_list = [train[k] for k in sorted(train)]
        pod = fit_pod_basis(train_list, n_modes=60)
        params, basis, scale = train_config(CONFIGS[a.train], train_list, None, pod, dt)
        print(f"trained {a.train} in {time.time() - t0:.0f} s", flush=True)
        models = [(params, basis, scale)]
        if a.save:
            a.save.write_bytes(pickle.dumps({"config": a.train,
                                             "main": (jax.tree_util.tree_map(np.asarray, params), basis, scale)}))
        label = a.train
    res = {}
    for k in sorted(test):
        c = test[k]
        members = [forecast(*m, padded(c), 0, dt, False) for m in models]
        ux = np.mean([np.mean([p[0] for p in ps], 0) for ps in members], 0)[:N_CHECK]
        uy = np.mean([np.mean([p[1] for p in ps], 0) for ps in members], 0)[:N_CHECK]
        tx, ty = c.ux[CTX:CTX + N_CHECK], c.uy[CTX:CTX + N_CHECK]
        err = ((ux - tx) ** 2 + (uy - ty) ** 2).sum((1, 2))
        ref = ((tx - mux) ** 2 + (ty - muy) ** 2).sum((1, 2))
        name = f"{k[0]}_{k[1]}"
        res[name] = float(np.mean(err / ref))
        print(f"{name:11s} {res[name]:.4f}", flush=True)
    a28 = [v for n, v in res.items() if n.startswith("a28")]
    out = {"model": label, "per_case": res, "a28_mean": float(np.mean(a28)), "all_mean": float(np.mean(list(res.values())))}
    print(f"a28 mean {out['a28_mean']:.4f} | all mean {out['all_mean']:.4f}", flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
