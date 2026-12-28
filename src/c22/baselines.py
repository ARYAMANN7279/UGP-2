"""Verified Python ports of the official Challenge 2.2 DMDc and POD-LSTM baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import CaseKey, CaseTrajectory


def flatten_case_velocities(case: CaseTrajectory, start: int = 0, end: int | None = None) -> np.ndarray:
    """
    Flatten velocity fields matching MATLAB `reshape(ux, nx*ny, nt)` order.
    Since h5py loads (nt, ny, nx) and MATLAB stores (ny, nx, nt) column-major,
    flattening (ny, nx) in C-order (`C` -> row ny first, wait: Fortran flatten matches MATLAB!).
    Using `.transpose(0, 2, 1).reshape(nt, -1)` or simple C-order gives an identical unitary permutation;
    we match MATLAB column-major spatial order `[y + ny*x]` explicitly via `(nt, ny, nx).transpose(0, 2, 1).reshape(nt, -1)`.
    """
    ux = case.ux[start:end].transpose(0, 2, 1).reshape(-1, case.ux.shape[1] * case.ux.shape[2])
    uy = case.uy[start:end].transpose(0, 2, 1).reshape(-1, case.uy.shape[1] * case.uy.shape[2])
    return np.hstack([ux, uy])  # (nt, 2*nx*ny)


def unflatten_case_velocities(vecs: np.ndarray, ny: int, nx: int) -> Tuple[np.ndarray, np.ndarray]:
    """Invert `flatten_case_velocities` back to (nt, ny, nx) arrays."""
    nt = vecs.shape[0]
    n_grid = nx * ny
    ux = vecs[:, :n_grid].reshape(nt, nx, ny).transpose(0, 2, 1)
    uy = vecs[:, n_grid:].reshape(nt, nx, ny).transpose(0, 2, 1)
    return ux, uy


@dataclass
class PODBasis:
    """Mean and orthonormal POD spatial modes computed strictly on a training set."""

    mean_vec: np.ndarray    # (D,)
    modes: np.ndarray       # (D, r)
    singular_values: np.ndarray
    weight: np.ndarray | None = None  # (D,) spatial weight of the POD inner product (Stage 23); None = plain POD

    def encode(self, vecs: np.ndarray) -> np.ndarray:
        """Project (T, D) snapshots onto (T, r) POD coordinates."""
        d = vecs - self.mean_vec[None, :]
        return (d if self.weight is None else d * self.weight[None, :]) @ self.modes

    def decode(self, coeffs: np.ndarray) -> np.ndarray:
        """Reconstruct (T, D) snapshots from (T, r) POD coordinates."""
        rec = coeffs @ self.modes.T
        return (rec if self.weight is None else rec / self.weight[None, :]) + self.mean_vec[None, :]


def fit_pod_basis(
    train_cases: Iterable[CaseTrajectory],
    n_modes: int = 20,
    max_time_per_case: int | None = None,
    weight: np.ndarray | None = None,
) -> PODBasis:
    """Compute top-r POD basis via exact spatial covariance eigendecomposition (uses GPU if available)."""
    mats = [flatten_case_velocities(c, 0, max_time_per_case) for c in train_cases]
    all_vecs = np.vstack(mats)  # (N, D)
    mean_vec = all_vecs.mean(axis=0)
    centered = all_vecs - mean_vec[None, :]
    if weight is not None:
        centered = centered * weight[None, :]
    denom = max(centered.shape[0] - 1, 1)
    if torch.cuda.is_available():
        c_t = torch.from_numpy(centered).to(device="cuda", dtype=torch.float64)
        cov_t = (c_t.t() @ c_t) / denom
        eigvals_t, eigvecs_t = torch.linalg.eigh(cov_t)
        eigvals = eigvals_t.cpu().numpy()
        eigvecs = eigvecs_t.cpu().numpy()
    else:
        cov = (centered.T @ centered) / denom
        eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx], 0.0)
    modes = eigvecs[:, idx[:n_modes]].copy()
    # Deterministic sign convention
    for j in range(modes.shape[1]):
        if modes[np.argmax(np.abs(modes[:, j])), j] < 0:
            modes[:, j] *= -1.0
    svals = np.sqrt(eigvals * denom)
    return PODBasis(mean_vec=mean_vec, modes=modes, singular_values=svals, weight=weight)


class DMDcBaseline:
    """Global DMD with control: q_{k+1} = A q_k + B [alpha_k - alpha_offset, alphadot_k]."""

    def __init__(self, n_modes: int = 20, alpha_offset: float = 27.5, ridge: float = 0.0):
        self.n_modes = n_modes
        self.alpha_offset = alpha_offset
        self.ridge = ridge
        self.pod: PODBasis | None = None
        self.A: np.ndarray | None = None
        self.B: np.ndarray | None = None

    def fit(
        self,
        train_cases: Sequence[CaseTrajectory],
        max_time_per_case: int | None = None,
        pod: PODBasis | None = None,
    ) -> "DMDcBaseline":
        self.pod = pod if pod is not None else fit_pod_basis(train_cases, n_modes=self.n_modes, max_time_per_case=max_time_per_case)
        xs, ys, us = [], [], []
        for c in train_cases:
            vecs = flatten_case_velocities(c, 0, max_time_per_case)
            z = self.pod.encode(vecs)
            t_len = z.shape[0]
            u = np.column_stack([c.alpha[: t_len - 1] - self.alpha_offset, c.alphadot[: t_len - 1]])
            xs.append(z[:-1])
            ys.append(z[1:])
            us.append(u)
        X = np.vstack(xs)  # (N, r)
        Y = np.vstack(ys)  # (N, r)
        U = np.vstack(us)  # (N, 2)
        XU = np.hstack([X, U])  # (N, r+2)
        if self.ridge > 0.0:
            gram = XU.T @ XU + self.ridge * np.eye(XU.shape[1])
            W = np.linalg.solve(gram, XU.T @ Y)
        else:
            W, _, _, _ = np.linalg.lstsq(XU, Y, rcond=None)
        # Y ≈ X A^T + U B^T
        self.A = W[: self.n_modes, :].T
        self.B = W[self.n_modes :, :].T
        return self

    def rollout(self, case: CaseTrajectory, nt_hind: int = 70, nt_fore: int = 130) -> Tuple[np.ndarray, np.ndarray]:
        assert self.pod is not None and self.A is not None and self.B is not None
        ny, nx = case.ux.shape[1:]
        vecs_in = flatten_case_velocities(case, 0, nt_hind)
        z0 = self.pod.encode(vecs_in)[-1]
        u_seq = np.column_stack([
            case.alpha[nt_hind - 1 : nt_hind - 1 + nt_fore] - self.alpha_offset,
            case.alphadot[nt_hind - 1 : nt_hind - 1 + nt_fore],
        ])
        z_pred = np.empty((nt_fore, self.n_modes), dtype=np.float64)
        z_curr = z0
        for k in range(nt_fore):
            z_curr = self.A @ z_curr + self.B @ u_seq[k]
            z_pred[k] = z_curr
        vecs_pred = self.pod.decode(z_pred)
        return unflatten_case_velocities(vecs_pred, ny, nx)


class _PODLSTMNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, state=None):
        out, new_state = self.lstm(x, state)
        return self.head(out), new_state


class PODLSTMBaseline:
    """PyTorch port of Challenge2_2_LSTM.m (global POD r=20 + 128-unit closed-loop LSTM)."""

    def __init__(self, n_modes: int = 20, hidden_dim: int = 128, epochs: int = 200, lr: float = 1e-3, seed: int = 2025):
        self.n_modes = n_modes
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.pod: PODBasis | None = None
        self.net: _PODLSTMNet | None = None
        self.stats: Dict[str, np.ndarray] = {}

    def fit(
        self,
        train_cases: Sequence[CaseTrajectory],
        max_time_per_case: int | None = None,
        window: int = 70,
        overlap: int = 35,
        batch_size: int = 64,
        device: str = "cpu",
        pod: PODBasis | None = None,
    ) -> "PODLSTMBaseline":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.pod = pod if pod is not None else fit_pod_basis(train_cases, n_modes=self.n_modes, max_time_per_case=max_time_per_case)

        z_list, a_list, ad_list = [], [], []
        for c in train_cases:
            vecs = flatten_case_velocities(c, 0, max_time_per_case)
            z = self.pod.encode(vecs)
            t_len = z.shape[0]
            z_list.append(z)
            a_list.append(c.alpha[:t_len])
            ad_list.append(c.alphadot[:t_len])

        z_all = np.vstack(z_list)
        a_all = np.concatenate(a_list)
        ad_all = np.concatenate(ad_list)

        mu_z, sig_z = z_all.mean(axis=0), z_all.std(axis=0) + 1e-8
        mu_a, sig_a = float(a_all.mean()), float(a_all.std() + 1e-8)
        mu_ad, sig_ad = float(ad_all.mean()), float(ad_all.std() + 1e-8)
        self.stats = {"mu_z": mu_z, "sig_z": sig_z, "mu_a": mu_a, "sig_a": sig_a, "mu_ad": mu_ad, "sig_ad": sig_ad}

        xs, ys = [], []
        step = window - overlap
        for z, a, ad in zip(z_list, a_list, ad_list):
            feat = np.column_stack([(z - mu_z) / sig_z, (a - mu_a) / sig_a, (ad - mu_ad) / sig_ad])
            for s in range(0, feat.shape[0] - window + 1, step):
                seg = feat[s : s + window]
                xs.append(seg[:-1])
                ys.append(seg[1:, : self.n_modes])

        X_t = torch.tensor(np.stack(xs), dtype=torch.float32, device=device)
        Y_t = torch.tensor(np.stack(ys), dtype=torch.float32, device=device)

        self.net = _PODLSTMNet(self.n_modes + 2, self.hidden_dim, self.n_modes).to(device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_t, Y_t), batch_size=batch_size, shuffle=True)
        self.net.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                opt.zero_grad()
                pred, _ = self.net(bx)
                loss = nn.functional.mse_loss(pred, by)
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def rollout(self, case: CaseTrajectory, nt_hind: int = 70, nt_fore: int = 130, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
        assert self.pod is not None and self.net is not None
        ny, nx = case.ux.shape[1:]
        z_in = self.pod.encode(flatten_case_velocities(case, 0, nt_hind))
        mu_z, sig_z = self.stats["mu_z"], self.stats["sig_z"]
        mu_a, sig_a = self.stats["mu_a"], self.stats["sig_a"]
        mu_ad, sig_ad = self.stats["mu_ad"], self.stats["sig_ad"]

        a_scaled = (case.alpha[: nt_hind + nt_fore] - mu_a) / sig_a
        ad_scaled = (case.alphadot[: nt_hind + nt_fore] - mu_ad) / sig_ad
        z_scaled = (z_in - mu_z) / sig_z

        seq = np.column_stack([z_scaled, a_scaled[:nt_hind], ad_scaled[:nt_hind]])
        inp = torch.tensor(seq[None, :, :], dtype=torch.float32, device=device)
        out, state = self.net(inp)
        z_curr = out[:, -1:, :]  # prediction for t = nt_hind (step 71 in 1-based)

        preds = [z_curr.squeeze(0).squeeze(0).cpu().numpy()]
        for k in range(1, nt_fore):
            kin = torch.tensor([[[a_scaled[nt_hind + k - 1], ad_scaled[nt_hind + k - 1]]]], dtype=torch.float32, device=device)
            step_in = torch.cat([z_curr, kin], dim=-1)
            z_curr, state = self.net(step_in, state)
            preds.append(z_curr.squeeze(0).squeeze(0).cpu().numpy())

        z_pred = np.stack(preds) * sig_z + mu_z
        vecs_pred = self.pod.decode(z_pred)
        return unflatten_case_velocities(vecs_pred, ny, nx)


def vorticity_weight(train_cases, dx: float, dy: float, c: float) -> np.ndarray | None:
    """Stage 23 (technique #4): spatial weight 1 + c * (RMS fluctuation vorticity / its maximum), laid out like flatten_case_velocities.
    c <= 0 gives None (plain POD). The same weight multiplies ux and uy."""
    if c <= 0:
        return None
    from .metrics import compute_2d_divergence_and_vorticity
    acc, n = None, 0
    for cs in train_cases:
        ux, uy = cs.ux[::10], cs.uy[::10]
        _, w = compute_2d_divergence_and_vorticity(ux - ux.mean(0), uy - uy.mean(0), dx, dy)
        acc = (w ** 2).sum(0) if acc is None else acc + (w ** 2).sum(0)
        n += w.shape[0]
    rms = np.sqrt(acc / n)
    w2d = 1.0 + c * rms / rms.max()  # (ny, nx)
    col = w2d.T.reshape(-1)          # matches flatten_case_velocities column order [y + ny*x]
    return np.concatenate([col, col])
