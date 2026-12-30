"""Challenge 2.2: time-forecasting of a pitching airfoil wake.

Method: POD (30 modes) + a linear-parameter-varying port-Hamiltonian Galerkin ODE driven by the pitch
angle and rate, five seeds averaged; per blind case, the forecast comes from periodic extrapolation of
the 70 given frames, a replay of a matching training run, or the model, as `recipe.json` specifies.
The recipe is fixed by validation rules registered in EXPERIMENTS.md before the runs.

Like the organisers' DMD and LSTM drivers, this script performs five steps:

(1) Reads the training data and the test input data
(2) Trains the model on all training data
(3) Checks that the model reproduces a portion of the training data (frames 670-799 from 600-669;
    in-sample, so optimistic)
(4) Forecasts the 130 unknown steps of every test case
(5) Writes the results file to send to the challenge POC, and checks its layout

Usage (about 1.5 h on a 4-core CPU for galerkin_r30; about 7 h for galerkin_r30_dense):
    python Challenge2_2_LPVGalerkin.py [--data-dir ../data] [--test-input FILE] [--out-dir results]

Repository: https://github.com/ARYAMANN7279/UGP-2
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax  # noqa: E402
import numpy as np  # noqa: E402

from utils import (  # noqa: E402
    CONFIGS,
    GUARD_LOG,
    compute_rollout_metrics,
    compute_train_velocity_mean,
    fit_pod_basis,
    forecast,
    load_cases_h5,
    load_grid_and_params,
    make_forecasts,
    train_config,
    validate_submission_h5,
    write_submission_h5,
)

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    ap.add_argument("--test-input", type=Path, default=None, help="default: DATA_DIR/Challenge2_2_test_input.h5")
    ap.add_argument("--recipe", type=Path, default=HERE / "recipe.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--load-model", type=Path, default=None,
                    help="skip training: reuse model.pkl written by an earlier run of this driver with the same recipe")
    args = ap.parse_args()
    test_input = args.test_input or args.data_dir / "Challenge2_2_test_input.h5"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(args.recipe.read_text())
    t0 = time.time()

    # (1) Read training data and test input data.
    grid = load_grid_and_params(args.data_dir)
    dt = float(grid["dt"])
    train = load_cases_h5(args.data_dir / "Challenge2_2_train.h5")
    test = load_cases_h5(test_input)
    print(f"(1) {len(train)} training cases, {len(test)} test cases, dt = {dt}", flush=True)

    # (2) Train on all training data.
    train_list = [train[k] for k in sorted(train)]
    mean = compute_train_velocity_mean(train)
    pod = fit_pod_basis(train_list, n_modes=60)
    two = recipe.get("config_low", recipe["config"]) != recipe["config"]
    if args.load_model is not None:
        saved = pickle.loads(args.load_model.read_bytes())
        assert saved["recipe"]["config"] == recipe["config"], "model.pkl was trained for another config"
        params, basis, scale = saved["main"]
        low_model = saved["low"]
        print(f"(2) loaded {recipe['config']} from {args.load_model}", flush=True)
        if recipe.get("config_low_pool"):
            # Low-model pool (v7): the saved file must hold exactly these models, in this order.
            assert saved.get("low_pool_configs") == recipe["config_low_pool"], "model.pkl holds another low-model pool"
            low_model = saved["low_pool"]
            two = False
            print(f"    low-model pool: {recipe['config_low_pool']}", flush=True)
        if two and (low_model is None or saved["recipe"].get("config_low") != recipe["config_low"]):
            # The saved file has the main model only: train the low-frequency model, keep both.
            low_model = train_config(CONFIGS[recipe["config_low"]], train_list, None, pod, dt)
            print(f"    trained {recipe['config_low']} for unseen f < {recipe['low_f_below']}", flush=True)
            host = lambda m: None if m is None else (jax.tree_util.tree_map(np.asarray, m[0]), m[1], m[2])
            (args.out_dir / "model.pkl").write_bytes(pickle.dumps(
                {"recipe": recipe, "main": host((params, basis, scale)), "low": host(low_model)}))
    else:
        params, basis, scale = train_config(CONFIGS[recipe["config"]], train_list, None, pod, dt)
        print(f"(2) trained {recipe['config']} in {time.time() - t0:.0f} s", flush=True)
        low_model = None
        if two:
            # A second model only for unseen low-frequency cases, when validation chose a different one there.
            low_model = train_config(CONFIGS[recipe["config_low"]], train_list, None, pod, dt)
            print(f"    trained {recipe['config_low']} for unseen f < {recipe['low_f_below']}", flush=True)
        # Keep the trained weights, so a later fix to forecasting does not need hours of training again.
        host = lambda m: None if m is None else (jax.tree_util.tree_map(np.asarray, m[0]), m[1], m[2])
        (args.out_dir / "model.pkl").write_bytes(pickle.dumps(
            {"recipe": recipe, "main": host((params, basis, scale)), "low": host(low_model)}))

    # (3) Reproduce frames 670-799 of each training case from frames 600-669 (in-sample check).
    nmse = []
    for k in sorted(train):
        c = train[k]
        per_seed = forecast(params, basis, scale, c, 600, dt, adapt=False)
        ux, uy = (np.mean([p[i] for p in per_seed], axis=0) for i in (0, 1))
        m = compute_rollout_metrics(ux, uy, c.ux[670:800], c.uy[670:800], *mean)
        nmse.append(m["mean_nmse"])
        print(f"    {k[0]}_{k[1]}: NMSE {m['mean_nmse']:.4f}", flush=True)
    print(f"(3) in-sample check: mean NMSE {np.mean(nmse):.4f}, std {np.std(nmse):.4f}", flush=True)

    # (4) Forecast the test cases.
    preds, sources, spread = make_forecasts(recipe, params, basis, scale, train, test, mean, dt, low_model)
    counts = {s: sum(v["source"] == s for v in sources.values()) for s in ("periodic", "analog", "model")}
    print(f"(4) forecast {len(preds)} test cases: {counts}", flush=True)

    # (5) Write and check the results file.
    out = args.out_dir / "Challenge2_2_test_LPVGalerkin.h5"
    write_submission_h5(out, preds, grid["x"], grid["y"], dt)
    (args.out_dir / "sources.json").write_text(json.dumps({"recipe": recipe, "sources": sources,
                                                           "seed_spread": spread,
                                                           "guard_log": GUARD_LOG}, indent=1, default=str))
    validate_submission_h5(out, test_input)
    print(f"(5) wrote {out}; total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
