"""JAX port of `_LPVGalerkinODE` (models/lpv_koopman.py), compiled with scan and vmapped over seeds.

Same equations, knots, operator splitting, loss and optimiser as the PyTorch version.
Only the evaluation order differs: A(phi) z is applied as J z - L (L^T z) + mu z
without forming per-sample A matrices. `scripts/stage3_jax.py` checks rollout and
gradient parity against PyTorch before any training.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

MAX_DISS = 1.5
ATT_DIM, ATT_KEY, HIST_LEN = 4, 4, 70


def init_attention(key, d_in: int) -> dict:
    kq, kk, kv = jax.random.split(key, 3)
    s = 0.3 / np.sqrt(d_in)
    return {
        "att_Wq": jax.random.normal(kq, (d_in, ATT_KEY)) * s,
        "att_Wk": jax.random.normal(kk, (d_in, ATT_KEY)) * s,
        "att_Wv": jax.random.normal(kv, (d_in, ATT_DIM)) * s,
        "att_lag": jnp.zeros(HIST_LEN),  # learned preference for how far back to look
    }


def context(p: dict, hist):
    """hist [B, 70, r + 2 + 1]: POD state, kinematics, validity mask (valid frames first). -> [B, ATT_DIM].

    One attention head: the query is the newest valid frame, i.e. the frame the forecast starts from."""
    x, valid = hist[..., :-1], hist[..., -1] > 0.5
    last = valid.sum(axis=1) - 1
    q = jnp.take_along_axis(x, last[:, None, None], axis=1)[:, 0] @ p["att_Wq"]
    lag = jnp.clip(last[:, None] - jnp.arange(hist.shape[1])[None], 0, HIST_LEN - 1)
    score = jnp.einsum("bk,btk->bt", q, x @ p["att_Wk"]) / np.sqrt(ATT_KEY) + p["att_lag"][lag]
    w = jax.nn.softmax(jnp.where(valid, score, -1e9), axis=1)
    return jnp.tanh(jnp.einsum("bt,btd->bd", w, x @ p["att_Wv"]))


def init_params(key, r: int, n_phi: int, n_quad: int, quad: bool) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    m = 1 + n_phi
    p = {
        "W_skew": jax.random.normal(k1, (m, r, r)) * 0.05,
        "L_diss": jnp.zeros((m, r, r)).at[0].set(jnp.eye(r) * 0.20),
        "mu_W": jnp.zeros((r, n_phi)),
        "mu_b": jnp.zeros(r),
        "f_W": jnp.zeros((r, n_phi)),
        "f_b": jnp.zeros(r),
    }
    if quad:
        p["V_adv"] = jax.random.normal(k2, (n_quad, r)) * (0.04 / np.sqrt(r))
        p["U_adv"] = jax.random.normal(k3, (n_quad, r, r)) * 0.02
        p["beta_sat"] = jnp.array(-2.0)
    return p


MLP_WIDTH = 80


def init_control(key, r: int, n_phi: int, n_quad: int, kind: str) -> dict:
    """Stage 26 controls for the structured model (same data, integrator, loss and optimiser).

    "free": the same polynomial equation with the constraints removed: full matrices instead of J - L L^T + mu and
            of the skew quadratic factors, no cubic term. It starts from the structured model's own initial vector field.
    "mlp":  a black-box neural ODE, dz/dt = MLP(z, phi), with about as many parameters as the structured model."""
    s = init_params(key, r, n_phi, n_quad, True)
    if kind == "free":
        A = s["W_skew"] - jnp.swapaxes(s["W_skew"], -1, -2)
        L0 = MAX_DISS * jnp.tanh(s["L_diss"][0] / MAX_DISS)
        return {"A_free": A.at[0].add(-L0 @ L0.T), "V_adv": s["V_adv"],
                "U_free": s["U_adv"] - jnp.swapaxes(s["U_adv"], -1, -2), "f_W": s["f_W"], "f_b": s["f_b"]}
    if kind == "mlp":
        k1, k2, k3 = jax.random.split(key, 3)
        d, h = r + n_phi, MLP_WIDTH
        return {"mlp_W1": jax.random.normal(k1, (d, h)) / np.sqrt(d), "mlp_b1": jnp.zeros(h),
                "mlp_W2": jax.random.normal(k2, (h, h)) / np.sqrt(h), "mlp_b2": jnp.zeros(h),
                "mlp_W3": jax.random.normal(k3, (h, r)) * (0.1 / np.sqrt(h)), "mlp_b3": jnp.zeros(r)}
    raise ValueError(kind)


def _control_rhs(p: dict, z, ph):
    bounded = 2.5 * jnp.tanh(ph / 2.5)
    if "mlp_W1" in p:
        x = jnp.concatenate([z * np.sqrt(z.shape[-1]), bounded], axis=-1)  # z has unit rms norm: scale to unit entries
        x = jnp.tanh(x @ p["mlp_W1"] + p["mlp_b1"])
        return jnp.tanh(x @ p["mlp_W2"] + p["mlp_b2"]) @ p["mlp_W3"] + p["mlp_b3"]
    w = jnp.concatenate([jnp.ones_like(bounded[:, :1]), bounded], axis=-1)
    out = jnp.einsum("bm,mij,bj->bi", w, p["A_free"], z) + ph @ p["f_W"].T + p["f_b"]
    return out + jnp.einsum("bk,kij,bj->bi", z @ p["V_adv"].T, p["U_free"], z)


def _control_rollout(p: dict, z0, phi, dt: float):
    """The same 2-substep RK4 with linearly interpolated kinematics as `rollout`, without the cubic flow."""
    h = dt / 2.0

    def step(z, ends):
        a, b = ends
        ph = [(1 - s) * a + s * b for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
        for i in (0, 2):
            k1 = _control_rhs(p, z, ph[i])
            k2 = _control_rhs(p, z + 0.5 * h * k1, ph[i + 1])
            k3 = _control_rhs(p, z + 0.5 * h * k2, ph[i + 1])
            k4 = _control_rhs(p, z + h * k3, ph[i + 2])
            z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z, z

    ends = (jnp.swapaxes(phi[:, :-1], 0, 1), jnp.swapaxes(phi[:, 1:], 0, 1))
    _, preds = jax.lax.scan(step, z0, ends)
    return jnp.swapaxes(preds, 0, 1)


def rollout(p: dict, z0, phi, dt: float, hist=None):
    """z0 [B, r], phi [B, H+1, n_phi] -> predictions [B, H, r] (2-substep RK4 + exact cubic flow)."""
    if "A_free" in p or "mlp_W1" in p:  # Stage 26 controls; the structured model's path below is unchanged
        return _control_rollout(p, z0, phi, dt)
    if "att_Wv" in p:
        c = context(p, hist)
        phi = jnp.concatenate([phi, jnp.broadcast_to(c[:, None], (*phi.shape[:2], c.shape[-1]))], axis=-1)
    quad = "V_adv" in p
    skew = p["W_skew"] - jnp.swapaxes(p["W_skew"], -1, -2)
    skew_u = p["U_adv"] - jnp.swapaxes(p["U_adv"], -1, -2) if quad else None
    dt_sub = dt / 2.0
    gamma = 0.25 * jax.nn.sigmoid(p["beta_sat"]) if quad else 0.0
    # Optional per-case time scale (Stage 4 "rate" arms); absent in trained models, so their output is unchanged.
    tau = jnp.exp(p["log_tau"]) if "log_tau" in p else None

    def knot(ph):
        bounded = 2.5 * jnp.tanh(ph / 2.5)
        w = jnp.concatenate([jnp.ones_like(bounded[:, :1]), bounded], axis=-1)
        L = MAX_DISS * jnp.tanh(jnp.einsum("bm,mij->bij", w, p["L_diss"]) / MAX_DISS)
        mu = jnp.tanh(bounded @ p["mu_W"].T + p["mu_b"]) * 0.5
        f = ph @ p["f_W"].T + p["f_b"]
        return w, L, mu, f

    def rhs(z, kn):
        w, L, mu, f = kn
        jz = jnp.einsum("bm,bmi->bi", w, jnp.einsum("mij,bj->bmi", skew, z))
        rz = jnp.einsum("bij,bj->bi", L, jnp.einsum("bji,bj->bi", L, z))
        out = jz - rz + mu * z + f
        if quad:
            proj = z @ p["V_adv"].T
            out = out + jnp.einsum("bk,bki->bi", proj, jnp.einsum("kij,bj->bki", skew_u, z))
        return out if tau is None else tau * out

    def substep(z, a, m, b):
        k1 = rhs(z, a)
        k2 = rhs(z + 0.5 * dt_sub * k1, m)
        k3 = rhs(z + 0.5 * dt_sub * k2, m)
        k4 = rhs(z + dt_sub * k3, b)
        z = z + (dt_sub / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if quad:
            z = z / jnp.sqrt(1.0 + 2.0 * gamma * dt_sub * jnp.sum(z * z, axis=-1, keepdims=True))
        return z

    def step(z, ends):
        a, b = ends
        kn = [knot((1 - s) * a + s * b) for s in (0.0, 0.25, 0.5, 0.75, 1.0)]
        z = substep(z, kn[0], kn[1], kn[2])
        z = substep(z, kn[2], kn[3], kn[4])
        return z, z

    ends = (jnp.swapaxes(phi[:, :-1], 0, 1), jnp.swapaxes(phi[:, 1:], 0, 1))
    _, preds = jax.lax.scan(step, z0, ends)
    return jnp.swapaxes(preds, 0, 1)


def spectral_loss(pred, tgt, w):
    """Phase-free spectral match: per mode, compare the temporal amplitude spectra of forecast and truth.

    A forecast whose shedding has the right frequency and strength but a drifted phase pays nothing here,
    while MSE punishes it twice and so rewards damping. Normalised by the truth's spectral energy.
    """
    m = w[..., None]
    fp = jnp.fft.rfft(pred * m, axis=1)
    ft = jnp.fft.rfft(tgt * m, axis=1)
    ap = jnp.sqrt(jnp.abs(fp) ** 2 + 1e-8)
    at = jnp.sqrt(jnp.abs(ft) ** 2 + 1e-8)
    return jnp.sum((ap - at) ** 2) / (jnp.sum(at**2) + 1e-8)


def loss_fn(p, z0, phi, tgt, sample_w, h_mask, dt, hist=None, spec=0.0):
    """MSE + 0.1 * energy match (+ spec * spectral match), over real samples and the first cur_H steps."""
    pred = rollout(p, z0, phi, dt, hist)
    w = sample_w[:, None] * h_mask[None, :]
    mse = jnp.sum(w[..., None] * (pred - tgt) ** 2) / (jnp.sum(w) * pred.shape[-1])
    pe = jnp.sqrt(jnp.sum(pred**2, axis=-1) + 1e-6)
    te = jnp.sqrt(jnp.sum(tgt**2, axis=-1) + 1e-6)
    out = mse + 0.1 * jnp.sum(w * (pe - te) ** 2) / jnp.sum(w)
    if spec > 0:  # static: spec == 0 leaves the old loss bit-for-bit
        out = out + spec * spectral_loss(pred, tgt, w)
    return out


def _optimiser():
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.inject_hyperparams(optax.adamw)(learning_rate=1e-3, weight_decay=1e-5),
    )


@partial(jax.jit, static_argnames=("dt", "spec"))
def _train_step(params, state, z0, phi, tgt, sample_w, h_mask, lr, dt, hist=None, spec=0.0):
    """One optimiser step for every seed; all batch arguments have a leading seed axis."""

    def one(p, s, a, b, c, d, h):
        g = jax.grad(loss_fn)(p, a, b, c, d, h_mask, dt, h, spec)
        s[1].hyperparams["learning_rate"] = lr
        updates, s = _optimiser().update(g, s, p)
        return optax.apply_updates(p, updates), s

    return jax.vmap(one)(params, state, z0, phi, tgt, sample_w, hist)


def fit(z0, phi, tgt, *, r, n_quad, quad, seeds, epochs, lr, dt, batch=256, hist=None, noise=0.0, ramp=0.4, spec=0.0, control=None):
    """Train one model per seed; returns a parameter pytree with a leading seed axis."""
    n, H = tgt.shape[0], tgt.shape[1]
    def init(s):
        key = jax.random.PRNGKey(s)
        if control:
            return init_control(key, r, phi.shape[-1], n_quad, control)
        if hist is None:
            return init_params(key, r, phi.shape[-1], n_quad, quad)
        return {**init_params(key, r, phi.shape[-1] + ATT_DIM, n_quad, quad),
                **init_attention(jax.random.fold_in(key, 7), hist.shape[-1] - 1)}

    params = jax.vmap(init)(jnp.array(seeds))
    hist = None if hist is None else jnp.asarray(hist)
    state = jax.vmap(_optimiser().init)(params)
    rngs = [np.random.default_rng(s) for s in seeds]
    nrngs = [np.random.default_rng(s + 10_000) for s in seeds]  # separate stream: batch order is unchanged
    z0, phi, tgt = jnp.asarray(z0), jnp.asarray(phi), jnp.asarray(tgt)
    n_batches = int(np.ceil(n / batch))
    for ep in range(epochs):
        cur_h = min(H, max(10, int(10 + (H - 10) * (ep + 1) / max(1, int(ramp * epochs)))))
        h_mask = jnp.asarray((np.arange(H) < cur_h).astype(np.float32))
        lr_ep = lr * 0.05 + (lr - lr * 0.05) * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        # Pad the last batch by repetition; padded slots carry zero loss weight.
        perms = np.stack([np.resize(g.permutation(n), n_batches * batch) for g in rngs])
        weights = (np.arange(n_batches * batch) < n).astype(np.float32)
        for i in range(n_batches):
            idx = perms[:, i * batch : (i + 1) * batch]
            sw = jnp.tile(jnp.asarray(weights[i * batch : (i + 1) * batch]), (len(seeds), 1))
            zb = z0[idx]
            if noise > 0:
                eps = np.stack([g.standard_normal(zb.shape[1:]) for g in nrngs]).astype(np.float32)
                zb = zb + (noise / np.sqrt(r)) * jnp.asarray(eps)
            params, state = _train_step(params, state, zb, phi[idx], tgt[idx], sw, h_mask, lr_ep, dt=dt,
                                        hist=None if hist is None else hist[idx], spec=spec)
    return params


@partial(jax.jit, static_argnames=("dt",))
def predict(params, z0, phi, dt, hist=None):
    """params with a leading seed axis; z0 [B, r], phi [B, H+1, n_phi] -> [seeds, B, H, r]."""
    return jax.vmap(lambda p: rollout(p, z0, phi, dt, hist))(params)


@partial(jax.jit, static_argnames=("dt",))
def _adapt_step(params, anchor, state, z0, phi, tgt, lr, dt, hist=None):
    def one(p, p0, s):
        def obj(q):
            ones_s = jnp.ones(z0.shape[0])
            ones_h = jnp.ones(tgt.shape[1])
            prox = sum(jnp.sum((a - b) ** 2) for a, b in zip(jax.tree_util.tree_leaves(q), jax.tree_util.tree_leaves(p0)))
            return loss_fn(q, z0, phi, tgt, ones_s, ones_h, dt, hist) + 1e-3 * prox

        g = jax.grad(obj)(p)
        s[1].hyperparams["learning_rate"] = lr
        updates, s = _optimiser().update(g, s, p)
        return optax.apply_updates(p, updates), s

    return jax.vmap(one)(params, anchor, state)


def adapt(params, z_hind, phi_hind, *, dt, horizon=30, steps=60, lr=5e-4):
    """Fine-tune every seed on one case's hindcast only. z_hind [nt_hind, r], phi_hind [nt_hind, n_phi]."""
    starts = range(0, len(z_hind) - horizon)
    z0 = jnp.asarray(np.stack([z_hind[s] for s in starts]))
    phi = jnp.asarray(np.stack([phi_hind[s : s + horizon + 1] for s in starts]))
    tgt = jnp.asarray(np.stack([z_hind[s + 1 : s + horizon + 1] for s in starts]))
    hist = None
    if "att_Wv" in params:  # each sub-window may only attend to frames up to its own start
        frames = np.concatenate([z_hind, phi_hind], axis=-1)
        hist = jnp.asarray(np.stack([
            np.column_stack([frames, np.arange(len(frames)) <= s]) for s in starts]).astype(np.float32))
    state = jax.vmap(_optimiser().init)(params)
    anchor = params
    for _ in range(steps):
        params, state = _adapt_step(params, anchor, state, z0, phi, tgt, lr, dt=dt, hist=hist)
    return params


# Stage 4: adapt only a few parameters per case (EXPERIMENTS.md, Stage 4 pre-registration).
SUBSET_ARMS = {"bias": ("mu_b", "f_b"), "rate": ("log_tau",), "bias_rate": ("mu_b", "f_b", "log_tau")}
SUBSET_LR, SUBSET_STEPS, SUBSET_PROX = 1e-2, 100, 1e-3


def _subset_optimiser():
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(SUBSET_LR))


@partial(jax.jit, static_argnames=("dt",))
def _subset_step(train, frozen, anchor, state, z0, phi, tgt, dt):
    def one(t, f, t0, s):
        def obj(q):
            prox = sum(jnp.sum((a - b) ** 2) for a, b in zip(jax.tree_util.tree_leaves(q), jax.tree_util.tree_leaves(t0)))
            return loss_fn({**f, **q}, z0, phi, tgt, jnp.ones(z0.shape[0]), jnp.ones(tgt.shape[1]), dt) + SUBSET_PROX * prox

        g = jax.grad(obj)(t)
        updates, s = _subset_optimiser().update(g, s, t)
        return optax.apply_updates(t, updates), s

    return jax.vmap(one)(train, frozen, anchor, state)


def adapt_subset(params, z_hind, phi_hind, arm: str, *, dt, horizon=30):
    """Like `adapt`, but only the parameters of SUBSET_ARMS[arm] move; the rest stay as trained."""
    n_seeds = params["mu_b"].shape[0]
    if "log_tau" in SUBSET_ARMS[arm]:
        params = dict(params, log_tau=jnp.zeros(n_seeds))
    train = {k: params[k] for k in SUBSET_ARMS[arm]}
    frozen = {k: v for k, v in params.items() if k not in train}
    starts = range(0, len(z_hind) - horizon)
    z0 = jnp.asarray(np.stack([z_hind[s] for s in starts]))
    phi = jnp.asarray(np.stack([phi_hind[s : s + horizon + 1] for s in starts]))
    tgt = jnp.asarray(np.stack([z_hind[s + 1 : s + horizon + 1] for s in starts]))
    state = jax.vmap(_subset_optimiser().init)(train)
    anchor = train
    for _ in range(SUBSET_STEPS):
        train, state = _subset_step(train, frozen, anchor, state, z0, phi, tgt, dt=dt)
    return {**frozen, **train}
