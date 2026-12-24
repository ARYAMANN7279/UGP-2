"""Stage 19: reservoir computing (echo state network) on the POD coefficients, driven by the pitching kinematics.

A large fixed random recurrent network (the reservoir) is driven by the current POD state and the kinematics; only a
linear read-out, fitted in closed form by ridge regression, is trained. It predicts the next POD state's change.
Forecasting: read the 70-frame hindcast into the reservoir (no training on it), then feed its own outputs back.
The kinematics are an input channel at every step, so the same reservoir serves every pitching case.

Settings (spectral radius, leak, input scale, teacher-forcing noise, ridge) are chosen automatically inside each training
set: the low-frequency training cases (f < 0.15) are held out, the reservoir is fitted on the rest, and the setting with the
lowest seed-ensemble error on those cases' forecasting windows wins; then it is refitted on every training case.
No held-out validation case is touched while choosing. NumPy only.
"""

from __future__ import annotations

import itertools

import numpy as np

N_RES = 1000
WASHOUT = 50
GRID = dict(rho=(0.5, 0.9, 1.1), leak=(0.2, 0.6, 1.0), sigma=(0.5, 1.5), noise=(0.0, 0.02))
RIDGE = (1e-5, 1e-3, 1e-1)  # relative to the mean diagonal of F^T F
DEFAULT = dict(rho=0.9, leak=0.6, sigma=0.5, noise=0.02, ridge=1e-3)  # used only if no inner low-frequency case exists
INNER_F_BELOW = 0.15
INNER_WINDOWS = (100, 130, 170, 230)
N_HIND, N_FORE = 70, 130


def _base(seed: int, n_in: int):
    """Unit-spectral-radius reservoir and unit input weights for one seed (scaled per setting later)."""
    g = np.random.default_rng(seed)
    W = g.standard_normal((N_RES, N_RES)) / np.sqrt(N_RES)
    W /= np.max(np.abs(np.linalg.eigvals(W)))
    W_in = g.uniform(-1.0, 1.0, (n_in + 1, N_RES))  # last row: bias
    return W, W_in


def _inputs(z, phi, zin):
    return np.concatenate([z * zin, phi], axis=-1)


def _states(W, W_in, leak, X):
    """Teacher-forced reservoir states. X [B, T, n_in] -> R [B, T, N]; R[:, t] is the state after reading X[:, t]."""
    U = X @ W_in[:-1] + W_in[-1]
    r = np.zeros((X.shape[0], N_RES))
    out = np.empty((X.shape[0], X.shape[1], N_RES))
    for t in range(X.shape[1]):
        r = (1 - leak) * r + leak * np.tanh(r @ W.T + U[:, t])
        out[:, t] = r
    return out


def _features(R, X):
    return np.concatenate([R, X, np.ones(R.shape[:-1] + (1,))], axis=-1)


def _gram(W, W_in, leak, zs, phis, zin, noise, seed):
    """F^T F and F^T Y over the given training sequences (all the same length)."""
    z, phi = np.stack(zs), np.stack(phis)
    zn = z + noise * np.random.default_rng(seed + 10_000).standard_normal(z.shape) / zin  # noise on the fed-back state
    X = _inputs(zn, phi, zin)
    F = _features(_states(W, W_in, leak, X), X)[:, WASHOUT:-1].reshape(-1, N_RES + X.shape[-1] + 1)
    Y = (z[:, WASHOUT + 1 :] - zn[:, WASHOUT:-1]).reshape(-1, z.shape[-1])  # learn to step and to undo the noise
    return F.T @ F, F.T @ Y


def _solve(A, B, ridge):
    return np.linalg.solve(A + ridge * np.mean(np.diag(A)) * np.eye(len(A)), B)


def _forecast(W, W_in, leak, W_out, z_h, phi, zin):
    """z_h [B, 70, r] hindcast, phi [B, 200, n_phi] kinematics of hindcast + forecast -> [B, 130, r]."""
    with np.errstate(all="ignore"):
        U = _inputs(z_h[:, :-1], phi[:, : N_HIND - 1], zin) @ W_in[:-1] + W_in[-1]
        r = np.zeros((z_h.shape[0], N_RES))
        for t in range(N_HIND - 1):  # read the hindcast
            r = (1 - leak) * r + leak * np.tanh(r @ W.T + U[:, t])
        z, out = z_h[:, -1], []
        for t in range(N_HIND - 1, N_HIND - 1 + N_FORE):  # closed loop
            x = _inputs(z, phi[:, t], zin)
            r = (1 - leak) * r + leak * np.tanh(r @ W.T + x @ W_in[:-1] + W_in[-1])
            z = z + _features(r, x) @ W_out
            out.append(z)
    return np.stack(out, axis=1)


def _windows(zs, phis, idx):
    z_h = np.stack([zs[i][w : w + N_HIND] for i in idx for w in INNER_WINDOWS])
    phi = np.stack([phis[i][w : w + N_HIND + N_FORE] for i in idx for w in INNER_WINDOWS])
    truth = np.stack([zs[i][w + N_HIND : w + N_HIND + N_FORE] for i in idx for w in INNER_WINDOWS])
    return z_h, phi, truth


def _nmse(pred, truth):
    """Mean over windows of the forecast error energy over the true fluctuation energy (POD space, about the training mean)."""
    return float(np.mean(np.sum((pred - truth) ** 2, axis=(1, 2)) / np.sum(truth**2, axis=(1, 2))))


def fit(zs, phis, freqs, *, seeds, log=print):
    """zs: per training case [T, r] scaled POD coefficients; phis: [T, n_phi]; freqs: pitching frequency per case."""
    r, n_phi = zs[0].shape[-1], phis[0].shape[-1]
    zin = np.sqrt(r)  # makes each input coordinate about unit size (the scaled state has unit total energy)
    bases = [_base(s, r + n_phi) for s in seeds]
    inner = [i for i, f in enumerate(freqs) if f < INNER_F_BELOW]
    rest = [i for i in range(len(zs)) if i not in inner]
    best = dict(DEFAULT, score=None)
    if inner and rest:
        z_h, phi, truth = _windows(zs, phis, inner)
        best["score"] = np.inf
        for rho, leak, sigma, noise in itertools.product(*GRID.values()):
            preds = {lam: [] for lam in RIDGE}
            for s, (W0, Win0) in zip(seeds, bases):
                W, W_in = rho * W0, sigma * Win0
                A, B = _gram(W, W_in, leak, [zs[i] for i in rest], [phis[i] for i in rest], zin, noise, s)
                for lam in RIDGE:
                    preds[lam].append(_forecast(W, W_in, leak, _solve(A, B, lam), z_h, phi, zin))
            for lam in RIDGE:
                p = np.stack(preds[lam])
                score = _nmse(p.mean(axis=0), truth) if np.isfinite(p).all() else np.inf  # any blow-up disqualifies
                log(f"  esn inner rho={rho} leak={leak} sigma={sigma} noise={noise} ridge={lam:g}: {score:.4f}")
                if score < best["score"]:
                    best = dict(rho=rho, leak=leak, sigma=sigma, noise=noise, ridge=lam, score=score)
    log(f"esn chosen on inner low-frequency cases {inner}: {best}")
    if not np.isfinite(best["score"] if best["score"] is not None else 0.0):
        best = dict(DEFAULT, score=None)
        log(f"esn: every setting blew up on the inner cases; using the default {best}")
    Ws, Wins, Wouts = [], [], []
    for s, (W0, Win0) in zip(seeds, bases):
        W, W_in = best["rho"] * W0, best["sigma"] * Win0
        A, B = _gram(W, W_in, best["leak"], zs, phis, zin, best["noise"], s)
        Ws.append(W), Wins.append(W_in), Wouts.append(_solve(A, B, best["ridge"]))
    return {"esn_W": np.stack(Ws), "esn_W_in": np.stack(Wins), "esn_W_out": np.stack(Wouts),
            "esn_leak": best["leak"], "esn_zin": zin, "esn_choice": best}


def predict(params, z_h, phi):
    """z_h [70, r], phi [200, n_phi] -> per-seed forecasts [seeds, 130, r]."""
    return np.stack([
        _forecast(W, W_in, params["esn_leak"], W_out, z_h[None], phi[None], params["esn_zin"])[0]
        for W, W_in, W_out in zip(params["esn_W"], params["esn_W_in"], params["esn_W_out"])
    ])
