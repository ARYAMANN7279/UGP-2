"""The forecasting pipeline shared by the Stage 3 script and the submission driver.

`make_forecasts` turns a recipe (which model and which per-case adaptation to use, fixed by the
validation rules in EXPERIMENTS.md) into the 31 blind forecasts. `scripts/stage3_jax.py` builds the
recipe from validation results; `challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py` reads it
from `recipe.json`. Both call this one function, so they cannot drift apart.
"""

from __future__ import annotations

import os

import jax.numpy as jnp
import numpy as np

from . import esn, jax_lpv
from .analog import analog_forecast
from .baselines import PODBasis, flatten_case_velocities, unflatten_case_velocities
from .models.lpv_koopman import build_kinematic_features
from .guard import finite_seeds, guarded
from .periodic import periodic_forecast

SEEDS = [int(x) for x in os.environ.get("C22_SEEDS", "2025,2026,2027,2028,2029").split(",")]
HORIZON = 55
LR = 5e-3
CONFIGS = {
    "linear_r30": dict(r=30, quad=False, stride=15, epochs=120),
    "galerkin_r30": dict(r=30, quad=True, stride=15, epochs=120),
    "galerkin_r60": dict(r=60, quad=True, stride=15, epochs=120),
    "galerkin_r30_dense": dict(r=30, quad=True, stride=4, epochs=300),
    "galerkin_r60_dense": dict(r=60, quad=True, stride=4, epochs=300),
    "linear_r30_dense": dict(r=30, quad=False, stride=4, epochs=300),
    "galerkin_r30_mem_dense": dict(r=30, quad=True, stride=4, epochs=300, memory=True),
    "galerkin_r30_att_dense": dict(r=30, quad=True, stride=4, epochs=300, att=True),
    "galerkin_r30_noise_dense": dict(r=30, quad=True, stride=4, epochs=300, noise=0.05),
    "galerkin_r30_curric_dense": dict(r=30, quad=True, stride=4, epochs=300, ramp=0.8),
    "galerkin_r30_spec_dense": dict(r=30, quad=True, stride=4, epochs=300, spec=0.1),
    "galerkin_r30_a0_dense": dict(r=30, quad=True, stride=4, epochs=300, alpha0=True),  # Stage 20
    # Stage 18: the two ideas that beat the current model on both main-test seed sets, together.
    "galerkin_r30_speccurric_dense": dict(r=30, quad=True, stride=4, epochs=300, spec=0.1, ramp=0.8),
    # Stage 22: the spectral model trained on 100-step windows instead of 55 (finer frequency bins for the spectral term).
    "galerkin_r30_speclong_dense": dict(r=30, quad=True, stride=5, epochs=300, spec=0.1, horizon=100),
    "galerkin_r30_spec3_dense": dict(r=30, quad=True, stride=4, epochs=300, spec=0.3),  # Stage 23: three times the spectral weight
    "galerkin_r30_spec6_dense": dict(r=30, quad=True, stride=4, epochs=300, spec=0.6),  # Stage 24: six times the spectral weight
    # Stage 26: controls for galerkin_r30 without its physics structure (jax_lpv.init_control).
    "free_r30": dict(r=30, quad=True, stride=15, epochs=120, control="free"),
    "mlp_r30": dict(r=30, quad=True, stride=15, epochs=120, control="mlp"),
    # Stage 19: reservoir computing on the same 30 POD modes (src/c22/esn.py); no gradient training, no adaptation.
    "esn_r30": dict(r=30, esn=True),
}
LOWFREQ_BELOW = 0.15  # hindcast shorter than about one pitching cycle
GUARD_LOG: list = []  # (case, start, per-seed fired flags) for each guarded forecast
PERIODIC_TOL = 1e-2  # self-check NMSE below which the periodic extrapolation is used


MEMORY_LAGS = (3.55, 7.1)  # time units; 7.1 is the shedding delay measured on a25_f0p05 (Stage 8)


def delayed_alpha(case, t0: int, t1: int, tau: float) -> np.ndarray:
    """alpha(t - tau), exact for sinusoidal pitching, from the current angle and rate (no history needed)."""
    w = 2 * np.pi * case.freq
    a0 = float(case.alpha_name[1:])
    x, xd = case.alpha[t0:t1].reshape(-1) - a0, case.alphadot[t0:t1].reshape(-1)
    return a0 + x * np.cos(w * tau) - xd / w * np.sin(w * tau)


def phi_of(case, t0: int, t1: int, memory: bool = False, alpha0: bool = False) -> np.ndarray:
    phi = build_kinematic_features(case.alpha[t0:t1], case.alphadot[t0:t1], include_quadratic=False)
    if memory:  # Stage 8: add the delayed angle, on the same normalisation as alpha
        lagged = [(delayed_alpha(case, t0, t1, tau) - 27.5) / 5.0 for tau in MEMORY_LAGS]
        phi = np.column_stack([phi, *lagged])
    if alpha0:  # Stage 20: the mean angle as a bifurcation parameter (-1 at 25 deg, +1 at 30 deg)
        phi = np.column_stack([phi, np.full(len(phi), (case.alpha0 - 27.5) / 2.5)])
    return phi.astype(np.float32)


def sub_basis(pod: PODBasis, r: int) -> PODBasis:
    return PODBasis(mean_vec=pod.mean_vec, modes=pod.modes[:, :r], singular_values=pod.singular_values, weight=pod.weight)


def train_config(cfg, train_list, t_end, pod, dt, seeds=SEEDS):
    basis = sub_basis(pod, cfg["r"])
    zs = [basis.encode(flatten_case_velocities(c, 0, t_end)) for c in train_list]
    scale = float(np.sqrt(np.mean(np.sum(np.vstack(zs) ** 2, axis=-1)))) + 1e-8
    if cfg.get("esn"):
        zs = [z / scale for z in zs]
        params = esn.fit(zs, [phi_of(c, 0, len(z)) for c, z in zip(train_list, zs)], [c.freq for c in train_list],
                         seeds=seeds, log=lambda m: print(m, flush=True))
        return params, basis, scale
    z0, phi, tgt, hist = [], [], [], []
    att = cfg.get("att", False)
    hz = cfg.get("horizon", HORIZON)  # Stage 22: training window length
    for c, z in zip(train_list, zs):
        z = (z / scale).astype(np.float32)
        ph = phi_of(c, 0, len(z), cfg.get("memory", False), cfg.get("alpha0", False))
        for s in range(jax_lpv.HIST_LEN - 1 if att else 0, len(z) - hz, cfg["stride"]):
            if att:
                h = slice(s - jax_lpv.HIST_LEN + 1, s + 1)
                hist.append(np.column_stack([z[h], ph[h], np.ones(jax_lpv.HIST_LEN)]).astype(np.float32))
            z0.append(z[s])
            phi.append(ph[s : s + hz + 1])
            tgt.append(z[s + 1 : s + hz + 1])
    params = jax_lpv.fit(
        np.stack(z0), np.stack(phi), np.stack(tgt), r=cfg["r"], n_quad=6, quad=cfg["quad"],
        seeds=seeds, epochs=cfg["epochs"], lr=LR, dt=dt, hist=np.stack(hist) if att else None,
        noise=cfg.get("noise", 0.0),
        ramp=cfg.get("ramp", 0.4),
        spec=cfg.get("spec", 0.0),
        control=cfg.get("control"),
    )
    return params, basis, scale


def n_phi_of(params) -> int:
    """Number of kinematic inputs a trained model expects (structured model or a Stage 26 control)."""
    if "mu_W" in params:
        return params["mu_W"].shape[-1]
    if "f_W" in params:
        return params["f_W"].shape[-1]
    return params["mlp_W1"].shape[-2] - params["mlp_W3"].shape[-1]


def forecast(params, basis, scale, case, start: int, dt: float, adapt):
    """Per-seed velocity forecasts [(ux, uy)] for 130 steps after a 70-frame hindcast at `start`.

    adapt: False (plain), True (all weights), a Stage 4 arm name from jax_lpv.SUBSET_ARMS,
    "guarded" (Stage 5: all weights, with a per-seed fall-back to plain when the forecast outgrows the hindcast),
    or "mixed" (Stage 6: the plain seeds and the guarded seeds pooled into one ensemble)."""
    ny, nx = case.ux.shape[1:]
    if "esn_W" in params:  # Stage 19: every arm is the same closed-loop reservoir forecast (nothing to adapt)
        z_h = basis.encode(flatten_case_velocities(case, start, start + 70)) / scale
        z = esn.predict(params, z_h, phi_of(case, start, start + 200))
        ok = finite_seeds(z)
        if adapt in ("guarded", "mixed"):
            GUARD_LOG.append((f"{case.alpha_name}_{case.freq_name}", start, [False] * len(z), (~ok).tolist()))
        if not ok.any():
            raise ValueError(f"every seed non-finite for {case.alpha_name}_{case.freq_name} @ {start}")
        return [unflatten_case_velocities(basis.decode(zi * scale), ny, nx) for zi in z[ok]]
    att = "att_Wv" in params
    n_phi = n_phi_of(params)
    mem = not att and n_phi == 2 + len(MEMORY_LAGS)  # trained with delayed-angle features
    a0 = not att and n_phi == 3  # Stage 20: trained with the mean angle as an input
    z_h = (basis.encode(flatten_case_velocities(case, start, start + 70)) / scale).astype(np.float32)
    phi = phi_of(case, start + 69, start + 200, mem, a0)[None]
    hist = None
    if att:
        hist = jnp.asarray(np.column_stack([z_h, phi_of(case, start, start + 70), np.ones(70)])[None].astype(np.float32))
    if adapt in ("guarded", "mixed"):
        roll = lambda p: np.asarray(jax_lpv.predict(p, jnp.asarray(z_h[-1:]), jnp.asarray(phi), dt=dt, hist=hist))[:, 0]
        z_ad = roll(jax_lpv.adapt(params, z_h, phi_of(case, start, start + 70, mem, a0), dt=dt))
        z, fired = guarded(z_h, roll(params), z_ad)
        ok = finite_seeds(z)
        GUARD_LOG.append((f"{case.alpha_name}_{case.freq_name}", start, fired.tolist(), (~ok).tolist()))
        if not ok.any():
            raise ValueError(f"every seed non-finite for {case.alpha_name}_{case.freq_name} @ {start}")
        z = z[ok]  # a seed whose plain fall-back is also non-finite leaves the ensemble
        if adapt == "mixed":
            # Stage 6: pool the plain and the guarded seeds into one 2x ensemble (their phases differ).
            z_p = roll(params)
            z = np.concatenate([z_p[finite_seeds(z_p)], z])
        return [unflatten_case_velocities(basis.decode(zi * scale), ny, nx) for zi in z]
    if adapt in jax_lpv.SUBSET_ARMS:
        params = jax_lpv.adapt_subset(params, z_h, phi_of(case, start, start + 70, mem, a0), adapt, dt=dt)
    elif adapt:
        params = jax_lpv.adapt(params, z_h, phi_of(case, start, start + 70, mem, a0), dt=dt)
    z = np.asarray(jax_lpv.predict(params, jnp.asarray(z_h[-1:]), jnp.asarray(phi), dt=dt, hist=hist))[:, 0]
    return [unflatten_case_velocities(basis.decode(zi * scale), ny, nx) for zi in z]



def arm_for(key, freq: float, train_keys, recipe: dict) -> str:
    """Adaptation arm for one blind case: seen conditions first, then low frequency, then the rest."""
    if key in train_keys:
        return recipe["arm_seen"]
    return recipe["arm_unseen_low"] if freq < recipe["low_f_below"] else recipe["arm_unseen"]


def _adapt_flag(arm: str):
    return {"plain": False, "adapted": True}.get(arm, arm)


def make_forecasts(recipe: dict, params, basis, scale, train: dict, test: dict, mean, dt: float, low_model=None):
    """Blind forecasts per the recipe. Returns (preds, sources, seed_spread).

    low_model: optional (params, basis, scale) of recipe["config_low"], used for unseen cases below
    recipe["low_f_below"] (Stage 5 adoption rule); otherwise every model forecast uses the main model."""
    preds, sources, spread = {}, {}, {}
    for k, case in sorted(test.items()):
        name = "_".join(k)
        got = None
        if name in recipe["analog_cases"]:
            c = train[k]
            got = analog_forecast(c.ux, c.uy, c.alpha, case.ux, case.uy, case.alpha, *mean)
            # Guard: only replay when the blind hindcast matches as well as validation required.
            if got is not None and got[2] > recipe["analog_max_hindcast_nmse"]:
                got = None
        arm = arm_for(k, case.freq, train, recipe)
        # The second model also serves unseen frequencies above the training range when the recipe says so (v5).
        low = low_model is not None and k not in train and (
            case.freq < recipe["low_f_below"] or case.freq > recipe.get("high_f_above", float("inf")))
        # A list of low models is a pool (v7): each model's seed ensemble is averaged, then the models are averaged.
        pool = low_model if (low and isinstance(low_model, list)) else [low_model if low else (params, basis, scale)]
        members = [forecast(*m, case, 0, dt, adapt=_adapt_flag(arm)) for m in pool]
        per_seed = [p for ms in members for p in ms]
        model = tuple(np.mean([np.mean([p[i] for p in ms], axis=0) for ms in members], axis=0) for i in (0, 1))
        cyc = periodic_forecast(case.ux, case.uy, case.freq, dt, *mean)
        if cyc is not None and cyc[2] <= recipe["periodic_tol"]:
            preds[k] = cyc[:2]
            src = {"source": "periodic", "check_nmse": cyc[2], "k": cyc[3]}
        elif got is not None:
            preds[k] = got[:2]
            src = {"source": "analog", "hindcast_nmse": got[2], "start": got[3]}
        else:
            preds[k] = model
            src = {"source": "model", "config": (recipe.get("config_low_pool") or recipe["config_low"]) if low else recipe["config"],
                   "arm": arm, "adapted": arm != "plain"}
        if src["source"] != "model":
            # How far the neural forecast is from the one submitted, relative to the fluctuation energy.
            num = sum(np.sum((m - p) ** 2) for m, p in zip(model, preds[k]))
            den = sum(np.sum((p - m0) ** 2) for p, m0 in zip(preds[k], mean))
            src["model_vs_source_nmse"] = float(num / den)
        sources[name] = src
        # Seed disagreement, a proxy for reliability where no truth exists.
        fluct = model[0] - mean[0]
        spread[name] = float(np.sqrt(np.mean(np.var([p[0] for p in per_seed], axis=0)) / np.mean(fluct**2)))
    return preds, sources, spread
