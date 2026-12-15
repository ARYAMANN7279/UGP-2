"""Stage 3: fast JAX ablations, pre-registered model selection, and blind-test forecasts.

Run on a Kaggle T4. See EXPERIMENTS.md "Stage 3" for the predictions and selection rules.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# TPUs default to reduced-precision matmuls; the parity check needs full float32.
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
import jax.numpy as jnp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22 import jax_lpv
from c22.analog import analog_forecast
from c22.baselines import PODBasis, fit_pod_basis, flatten_case_velocities, unflatten_case_velocities
from c22.data import get_lro_validation_folds, load_cases_h5, load_grid_and_params
from c22.metrics import (
    compute_rollout_metrics,
    compute_train_velocity_mean,
    validate_submission_h5,
    write_submission_h5,
)
from c22.periodic import periodic_forecast
from c22.models.lpv_koopman import _LPVGalerkinODE, build_kinematic_features

GDRIVE_FILES = {
    "Challenge2_2_grid.h5": "131NiJsBFG0HOY8A6FhoFvmltRzabnemo",
    "Challenge2_2_parameters.h5": "1UXdwVMgU33RwEGxOm2si8yJVJ9bVvyi_",
    "Challenge2_2_test_input.h5": "1xR2iNh8CLXpfmtwGCNru1sd1m0sVqUmn",
    "Challenge2_2_train.h5": "1GnRAy_IoJqW0LsMqerIi1DiXq9TqnHzw",
}

SEEDS = [2025, 2026, 2027, 2028, 2029]
HORIZON = 55
LR = 5e-3
CONFIGS = {
    "linear_r30": dict(r=30, quad=False, stride=15, epochs=120),
    "galerkin_r30": dict(r=30, quad=True, stride=15, epochs=120),
    "galerkin_r60": dict(r=60, quad=True, stride=15, epochs=120),
    "galerkin_r30_dense": dict(r=30, quad=True, stride=4, epochs=300),
    "galerkin_r60_dense": dict(r=60, quad=True, stride=4, epochs=300),
}
LRO_WINDOWS = [100, 300, 500]
LOWFREQ_WINDOWS = [100, 130, 170, 230]  # 100/300/500 share one phase at f = 0.05 and 0.1
LOWFREQ_BELOW = 0.15  # hindcast shorter than about one pitching cycle
PERIODIC_TOL = 1e-2  # self-check NMSE below which the periodic extrapolation is used


def ensure_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname, fid in GDRIVE_FILES.items():
        dst = data_dir / fname
        # Prefer an attached Kaggle dataset: the organisers' Drive files started requiring sign-in.
        attached = next(Path("/kaggle/input").rglob(fname), None) if Path("/kaggle/input").exists() else None
        if attached is not None and not dst.exists():
            dst.symlink_to(attached)
        if not dst.exists() or dst.stat().st_size < 500:
            subprocess.run(["gdown", f"https://drive.google.com/uc?id={fid}", "-O", str(dst)], check=True)


def parity_check(dt: float) -> None:
    """Rollout and gradient of the JAX port must match the PyTorch module."""
    torch.manual_seed(0)
    r, n_phi, K = 30, 2, 6
    m = _LPVGalerkinODE(r, n_phi, n_quad=K)
    with torch.no_grad():
        m.L_diss.add_(torch.randn_like(m.L_diss) * 0.05)
        for head in (m.mu_head, m.force):
            head.weight.normal_(0, 0.1)
            head.bias.normal_(0, 0.1)
    n = lambda t: jnp.asarray(t.detach().numpy())
    p = {
        "W_skew": n(m.W_skew), "L_diss": n(m.L_diss), "mu_W": n(m.mu_head.weight), "mu_b": n(m.mu_head.bias),
        "f_W": n(m.force.weight), "f_b": n(m.force.bias), "V_adv": n(m.V_adv), "U_adv": n(m.U_adv),
        "beta_sat": n(m.beta_sat),
    }
    z0 = torch.randn(8, r) * 0.2
    phi = torch.randn(8, 21, n_phi) * 0.7
    out_t = m.rollout_rk4(z0, phi, dt, n_substeps=2)
    (out_t**2).mean().backward()
    out_j = jax_lpv.rollout(p, n(z0), n(phi), dt)
    grad = jax.grad(lambda q: jnp.mean(jax_lpv.rollout(q, n(z0), n(phi), dt) ** 2))(p)
    errs = {"rollout": float(np.abs(np.asarray(out_j) - out_t.detach().numpy()).max() / out_t.abs().max().item())}
    for name, tp in [("W_skew", m.W_skew), ("L_diss", m.L_diss), ("U_adv", m.U_adv)]:
        g = tp.grad.numpy()
        errs[f"grad_{name}"] = float(np.abs(np.asarray(grad[name]) - g).max() / (np.abs(g).max() + 1e-12))
    print("parity (relative max error):", errs, flush=True)
    if max(errs.values()) > 1e-3:
        raise SystemExit("JAX port does not match PyTorch; aborting.")


def phi_of(case, t0: int, t1: int) -> np.ndarray:
    return build_kinematic_features(case.alpha[t0:t1], case.alphadot[t0:t1], include_quadratic=False).astype(np.float32)


def sub_basis(pod: PODBasis, r: int) -> PODBasis:
    return PODBasis(mean_vec=pod.mean_vec, modes=pod.modes[:, :r], singular_values=pod.singular_values)


def train_config(cfg, train_list, t_end, pod, dt, seeds=SEEDS):
    basis = sub_basis(pod, cfg["r"])
    zs = [basis.encode(flatten_case_velocities(c, 0, t_end)) for c in train_list]
    scale = float(np.sqrt(np.mean(np.sum(np.vstack(zs) ** 2, axis=-1)))) + 1e-8
    z0, phi, tgt = [], [], []
    for c, z in zip(train_list, zs):
        z = (z / scale).astype(np.float32)
        ph = phi_of(c, 0, len(z))
        for s in range(0, len(z) - HORIZON, cfg["stride"]):
            z0.append(z[s])
            phi.append(ph[s : s + HORIZON + 1])
            tgt.append(z[s + 1 : s + HORIZON + 1])
    params = jax_lpv.fit(
        np.stack(z0), np.stack(phi), np.stack(tgt), r=cfg["r"], n_quad=6, quad=cfg["quad"],
        seeds=seeds, epochs=cfg["epochs"], lr=LR, dt=dt,
    )
    return params, basis, scale


def forecast(params, basis, scale, case, start: int, dt: float, adapt):
    """Per-seed velocity forecasts [(ux, uy)] for 130 steps after a 70-frame hindcast at `start`.

    adapt: False (plain), True (all weights), or a Stage 4 arm name from jax_lpv.SUBSET_ARMS."""
    ny, nx = case.ux.shape[1:]
    z_h = (basis.encode(flatten_case_velocities(case, start, start + 70)) / scale).astype(np.float32)
    if adapt in jax_lpv.SUBSET_ARMS:
        params = jax_lpv.adapt_subset(params, z_h, phi_of(case, start, start + 70), adapt, dt=dt)
    elif adapt:
        params = jax_lpv.adapt(params, z_h, phi_of(case, start, start + 70), dt=dt)
    phi = phi_of(case, start + 69, start + 200)[None]
    z = np.asarray(jax_lpv.predict(params, jnp.asarray(z_h[-1:]), jnp.asarray(phi), dt=dt))[:, 0]
    return [unflatten_case_velocities(basis.decode(zi * scale), ny, nx) for zi in z]


def score(pred, case, start: int, mean):
    ux, uy = pred
    t0, t1 = start + 70, start + 200
    m = compute_rollout_metrics(ux, uy, case.ux[t0:t1], case.uy[t0:t1], *mean)
    return {k: m[k] for k in ("mean_nmse", "final_nmse", "final_amp_ratio", "final_phase_cos")}


def average(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def evaluate(params, basis, scale, val_cases, windows, mean, dt, adapt):
    """Per-seed and seed-ensemble metrics, averaged over cases and windows."""
    per_seed = [[] for _ in SEEDS]
    ens, per_case = [], {}
    for c in val_cases:
        name = f"{c.alpha_name}_{c.freq_name}"
        for w in windows:
            preds = forecast(params, basis, scale, c, w, dt, adapt)
            for i, pr in enumerate(preds):
                per_seed[i].append(score(pr, c, w, mean))
            mean_pred = (np.mean([p[0] for p in preds], axis=0), np.mean([p[1] for p in preds], axis=0))
            e = score(mean_pred, c, w, mean)
            ens.append(e)
            per_case[f"{name}@{w}"] = e
    seeds = [average(s) for s in per_seed]
    return {
        "ensemble": average(ens),
        "seed_mean": average(seeds),
        "seed_std_nmse": float(np.std([s["mean_nmse"] for s in seeds])),
        "per_case": per_case,
    }


def main() -> None:
    t_start = time.time()
    work = Path(os.environ.get("UGP2_WORK_DIR", "/kaggle/working"))
    data_dir = Path(os.environ.get("UGP2_DATA_DIR", "/tmp/c22_data"))
    ensure_data(data_dir)
    print("jax devices:", jax.devices(), "| torch cuda:", torch.cuda.is_available(), flush=True)
    if jax.default_backend() not in ("gpu", "tpu") and not os.environ.get("STAGE3_ALLOW_CPU"):
        raise SystemExit("JAX has no accelerator; aborting before an hours-long CPU run.")

    grid = load_grid_and_params(data_dir)
    dt = float(grid["dt"])
    parity_check(dt)

    train = load_cases_h5(data_dir / "Challenge2_2_train.h5")
    test = load_cases_h5(data_dir / "Challenge2_2_test_input.h5")
    keys = sorted(train)
    folds = get_lro_validation_folds(keys)
    splits = [("in_sample_future", keys, keys, 600, [600])] + [
        (name, [k for k in keys if k not in val], val, None, LRO_WINDOWS) for name, val in folds.items()
    ]
    low = [("a30", "f0p05"), ("a30", "f0p1")]
    splits.append(("lowfreq_a30", [k for k in keys if k not in low], low, None, LOWFREQ_WINDOWS))

    # Shard mode runs one split; final mode reads the shards committed under results/stage3.
    only, final = os.environ.get("STAGE3_SPLIT"), bool(os.environ.get("STAGE3_FINAL"))
    # Stage 4: several splits in one job, extra adaptation arms, and its own output file.
    arms = [("plain", False), ("adapted", True)] + [
        (a, a) for a in os.environ.get("STAGE4_ARMS", "").split(",") if a]
    prefix = os.environ.get("STAGE3_OUT_PREFIX", "stage3_results")
    budget = float(os.environ.get("STAGE3_BUDGET_H", "1000")) * 3600
    only_cfgs = [c for c in os.environ.get("STAGE3_CONFIGS", "").split(",") if c]
    results = {}
    if final:
        for path in sorted((ROOT / "results" / "stage3").glob("stage3_results_*.json")):
            results.update(json.loads(path.read_text()))
        missing = [n for n, *_ in splits if n not in results and n != "lowfreq_a30"]
        if missing:
            raise SystemExit(f"missing shard results for {missing}")
    chosen = only.split(",") if only else None
    if chosen and set(chosen) - {x[0] for x in splits}:
        raise SystemExit(f"unknown split in {only}")
    out_json = work / (f"{prefix}_{only.replace(',', '+')}.json" if only else "stage3_results.json")
    for split, tr_keys, val_keys, t_end, windows in [] if final else [x for x in splits if not chosen or x[0] in chosen]:
        took = {}
        train_list = [train[k] for k in tr_keys]
        mean = compute_train_velocity_mean({k: train[k] for k in tr_keys}, t_end=t_end)
        pod = fit_pod_basis(train_list, n_modes=60, max_time_per_case=t_end)
        torch.cuda.empty_cache()
        results[split] = {}

        if split == "in_sample_future":
            analog = {}
            for k in val_keys:
                c = train[k]
                got = analog_forecast(c.ux[:600], c.uy[:600], c.alpha[:600], c.ux[600:670], c.uy[600:670],
                                      c.alpha[600:800], *mean)
                if got is not None:
                    analog[f"{k[0]}_{k[1]}@600"] = dict(score(got[:2], c, 600, mean), hindcast_nmse=got[2])
            results[split]["analog"] = {"per_case": analog, "ensemble": average(list(analog.values()))}
            print(split, "analog", results[split]["analog"]["ensemble"], "cases", len(analog), flush=True)

        for name, cfg in CONFIGS.items():
            if only_cfgs and name not in only_cfgs:
                continue
            t0 = time.time()
            # A dense config costs about 9.4x its stride-15 twin; skip rather than hit Kaggle's 12 h kill.
            twin = took.get(name.removesuffix("_dense")) if name.endswith("_dense") else None
            if twin is not None and time.time() - t_start + 9.4 * twin > budget:
                print(f"{split} {name}: skipped, predicted {9.4 * twin / 3600:.1f} h exceeds the time budget", flush=True)
                results[split][name] = {"skipped": "time budget"}
                continue
            try:
                params, basis, scale = train_config(cfg, train_list, t_end, pod, dt)
                res = {}
                for tag, adapt in arms:
                    res[tag] = evaluate(params, basis, scale, [train[k] for k in val_keys], windows, mean, dt, adapt)
                    e = res[tag]["ensemble"]
                    print(f"{split} {name} {tag}: ens_nmse={e['mean_nmse']:.4f} amp={e['final_amp_ratio']:.3f} "
                          f"cos={e['final_phase_cos']:.3f} seed_nmse={res[tag]['seed_mean']['mean_nmse']:.4f}"
                          f"+-{res[tag]['seed_std_nmse']:.4f}", flush=True)
                results[split][name] = res
                took[name] = time.time() - t0
                print(f"  {name} took {took[name]:.0f}s", flush=True)
            except Exception:
                traceback.print_exc()
                results[split][name] = {"error": traceback.format_exc()[-2000:]}
            with open(out_json, "w") as f:
                json.dump(results, f, indent=1)
            jax.clear_caches()

    if only:
        print(f"shard {only} done in {time.time() - t_start:.0f}s", flush=True)
        return

    # Pre-registered selection: lowest ensemble mean_nmse averaged over the three LRO folds;
    # within 5 % prefer the earlier (simpler) candidate.
    candidates = []
    for name in CONFIGS:
        for tag in ("plain", "adapted"):
            vals = [results[f].get(name, {}).get(tag) for f in folds]
            if all(v is not None for v in vals):
                s = float(np.mean([v["ensemble"]["mean_nmse"] for v in vals]))
                if np.isfinite(s):
                    candidates.append((name, tag, s))
    best_score = min(c[2] for c in candidates)
    name, tag, sel = next(c for c in candidates if c[2] <= 1.05 * best_score)
    print("selected:", name, tag, f"LRO ensemble nmse {sel:.4f}", flush=True)

    # Seen conditions: per case, whichever of analog / selected model was better on frames 670..799.
    ins = results["in_sample_future"]
    use_analog = {}
    for k in keys:
        cid = f"{k[0]}_{k[1]}@600"
        a = ins["analog"]["per_case"].get(cid)
        if a is not None:
            use_analog[k] = a["mean_nmse"] < ins[name][tag]["per_case"][cid]["mean_nmse"]

    # Pre-registered (EXPERIMENTS.md, low-frequency check): skip hindcast adaptation below LOWFREQ_BELOW
    # if adapting made the held-out low-frequency split at least 20 % worse.
    lf = results.get("lowfreq_a30", {}).get("galerkin_r30", {})
    low_plain = "plain" in lf and lf["adapted"]["ensemble"]["mean_nmse"] >= 1.2 * lf["plain"]["ensemble"]["mean_nmse"]
    print("low-frequency cases use the plain model:", low_plain, flush=True)
    # Seen conditions: in_sample_future is their validation (EXPERIMENTS.md, seen-conditions rule).
    ins_sel = results["in_sample_future"][name]
    seen_plain = ins_sel["plain"]["ensemble"]["mean_nmse"] < ins_sel["adapted"]["ensemble"]["mean_nmse"]
    print("seen conditions use the plain model:", seen_plain, flush=True)

    train_list = [train[k] for k in keys]
    mean = compute_train_velocity_mean(train)
    pod = fit_pod_basis(train_list, n_modes=60)
    torch.cuda.empty_cache()
    params, basis, scale = train_config(CONFIGS[name], train_list, None, pod, dt)

    preds, sources, spread = {}, {}, {}
    for k, case in sorted(test.items()):
        got = None
        if use_analog.get(k):
            c = train[k]
            got = analog_forecast(c.ux, c.uy, c.alpha, case.ux, case.uy, case.alpha, *mean)
            # Guard: only replay when the blind hindcast matches as well as validation required.
            if got is not None and got[2] > 5e-3:
                got = None
        adapt = tag == "adapted" and not (low_plain and case.freq < LOWFREQ_BELOW) and not (seen_plain and k in train)
        per_seed = forecast(params, basis, scale, case, 0, dt, adapt=adapt)
        model = (np.mean([p[0] for p in per_seed], axis=0), np.mean([p[1] for p in per_seed], axis=0))
        cyc = periodic_forecast(case.ux, case.uy, case.freq, dt, *mean)
        if cyc is not None and cyc[2] <= PERIODIC_TOL:
            preds[k] = cyc[:2]
            src = {"source": "periodic", "check_nmse": cyc[2], "k": cyc[3]}
        elif got is not None:
            preds[k] = got[:2]
            src = {"source": "analog", "hindcast_nmse": got[2], "start": got[3]}
        else:
            preds[k] = model
            src = {"source": "model", "adapted": adapt}
        if src["source"] != "model":
            # How far the neural forecast is from the one submitted, relative to the fluctuation energy.
            num = sum(np.sum((m - p) ** 2) for m, p in zip(model, preds[k]))
            den = sum(np.sum((p - m0) ** 2) for p, m0 in zip(preds[k], mean))
            src["model_vs_source_nmse"] = float(num / den)
        sources["_".join(k)] = src
        # Seed disagreement, a proxy for reliability where no truth exists.
        fluct = model[0] - mean[0]
        spread["_".join(k)] = float(np.sqrt(np.mean(np.var([p[0] for p in per_seed], axis=0)) / np.mean(fluct**2)))

    sub = work / "Challenge2_2_test_LPVGalerkin.h5"
    write_submission_h5(sub, preds, grid["x"], grid["y"], dt)
    validate_submission_h5(sub, data_dir / "Challenge2_2_test_input.h5")
    with open(work / "stage3_submission.json", "w") as f:
        json.dump({"selected": [name, tag], "lro_nmse": sel, "candidates": candidates,
                   "sources": sources, "seed_spread": spread}, f, indent=1)
    print(f"wrote {sub} ({len(preds)} cases); total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
