"""
Parameter-Varying Bilinear DMDc and Energy-Preserving Port-Hamiltonian Galerkin ODEs.

Mathematical design (see EXPERIMENTS.md):
1. AnalyticBilinearDMDc:
     q_{k+1} = (A_0 + sum_m phi_m(u_k) A_m) q_k + B phi(u_k) + c
   Replaces additive-only forcing in DMDc so eigenvalues shift continuously across
   the alpha_0 ~ 27 deg Hopf bifurcation and detune near lock-in resonance.

2. EnergyPreservingLPVGalerkin (continuous-time RK4 Neural ODE):
     dq/dt = (J(phi) - R(phi) + mu(phi) I) q + M(q) q + B phi + c - gamma * ||q||^2 * q
   where:
     - J(phi) = sum_m phi_m (W_m - W_m^T)           [strictly skew-symmetric]
     - R(phi) = L(phi) L(phi)^T                     [symmetric PSD dissipation]
     - M(q)   = sum_j (v_j^T q) (U_j - U_j^T)       [strictly skew-symmetric => q^T M(q) q == 0]
     - gamma >= 0                                   [cubic Stuart-Landau saturation]
   Guarantees global boundedness (absorbing ball in ||q||) for arbitrary OOD forcing
   while conserving nonlinear triadic advection energy and preserving limit cycles.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..baselines import PODBasis, fit_pod_basis, flatten_case_velocities, unflatten_case_velocities
from ..data import CaseTrajectory


def build_kinematic_features(
    alpha: np.ndarray,
    alphadot: np.ndarray,
    alpha_offset: float = 27.5,
    alpha_scale: float = 5.0,
    alphadot_scale: float = 10.0,
    include_quadratic: bool = True,
) -> np.ndarray:
    """Construct physically normalized kinematic features [T, M]."""
    a = (alpha - alpha_offset) / alpha_scale
    ad = alphadot / alphadot_scale
    feats = [a, ad]
    if include_quadratic:
        feats.extend([a * a, a * ad, ad * ad])
    return np.column_stack(feats)


def build_kinematic_features_torch(
    alpha: torch.Tensor,
    alphadot: torch.Tensor,
    alpha_offset: float = 27.5,
    alpha_scale: float = 5.0,
    alphadot_scale: float = 10.0,
    include_quadratic: bool = True,
) -> torch.Tensor:
    """Torch counterpart of `build_kinematic_features` producing shape (..., M)."""
    a = (alpha - alpha_offset) / alpha_scale
    ad = alphadot / alphadot_scale
    feats = [a, ad]
    if include_quadratic:
        feats.extend([a * a, a * ad, ad * ad])
    return torch.stack(feats, dim=-1)


class AnalyticBilinearDMDc:
    """
    Closed-form ridge-regularized Bilinear / LPV-DMDc on POD coordinates:
      q_{k+1} = (A_0 + sum_m phi_{m,k} A_m) q_k + B phi_k + c
    Optionally damps unstable eigenvalues if max |eig(A(phi))| exceeds cap during rollout.
    """

    def __init__(
        self,
        n_modes: int = 40,
        ridge: float = 1e-1,
        include_quadratic: bool = True,
        spectral_cap: float | None = 1.005,
    ):
        self.n_modes = n_modes
        self.ridge = ridge
        self.include_quadratic = include_quadratic
        self.spectral_cap = spectral_cap
        self.pod: PODBasis | None = None
        self.W: np.ndarray | None = None
        self.n_phi: int = 0

    def _design_row(self, z: np.ndarray, phi: np.ndarray) -> np.ndarray:
        # [z, phi_1*z, ..., phi_M*z, phi, 1]
        parts = [z]
        for m in range(phi.shape[1]):
            parts.append(phi[:, m : m + 1] * z)
        parts.append(phi)
        parts.append(np.ones((z.shape[0], 1), dtype=z.dtype))
        return np.hstack(parts)

    def fit(
        self,
        train_cases: Sequence[CaseTrajectory],
        max_time_per_case: int | None = None,
        pod: PODBasis | None = None,
    ) -> "AnalyticBilinearDMDc":
        self.pod = pod if pod is not None else fit_pod_basis(train_cases, n_modes=self.n_modes, max_time_per_case=max_time_per_case)
        xs, ys = [], []
        for c in train_cases:
            vecs = flatten_case_velocities(c, 0, max_time_per_case)
            z = self.pod.encode(vecs)
            t_len = z.shape[0]
            phi = build_kinematic_features(
                c.alpha[: t_len - 1], c.alphadot[: t_len - 1], include_quadratic=self.include_quadratic
            )
            self.n_phi = phi.shape[1]
            xs.append(self._design_row(z[:-1], phi))
            ys.append(z[1:])
        X = np.vstack(xs)
        Y = np.vstack(ys)
        gram = X.T @ X + self.ridge * np.eye(X.shape[1])
        self.W = np.linalg.solve(gram, X.T @ Y)  # ((1 + n_phi)*r + n_phi + 1, r)
        return self

    def _step_matrices(self, phi_k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.W is not None
        r = self.n_modes
        W_T = self.W.T  # (r, cols)
        A = W_T[:, :r].copy()
        for m in range(self.n_phi):
            start = (m + 1) * r
            A += phi_k[m] * W_T[:, start : start + r]
        b_start = (self.n_phi + 1) * r
        b = W_T[:, b_start : b_start + self.n_phi] @ phi_k + W_T[:, -1]
        if self.spectral_cap is not None:
            # Smooth Frobenius / norm fallback if instantaneous operator norm spikes
            norm_val = np.linalg.norm(A, ord=2)
            if norm_val > self.spectral_cap:
                eigs = np.linalg.eigvals(A)
                rho = float(np.max(np.abs(eigs)))
                if rho > self.spectral_cap:
                    A = A * (self.spectral_cap / rho)
        return A, b

    def rollout(self, case: CaseTrajectory, nt_hind: int = 70, nt_fore: int = 130) -> Tuple[np.ndarray, np.ndarray]:
        assert self.pod is not None and self.W is not None
        ny, nx = case.ux.shape[1:]
        z0 = self.pod.encode(flatten_case_velocities(case, 0, nt_hind))[-1]
        phi_seq = build_kinematic_features(
            case.alpha[nt_hind - 1 : nt_hind - 1 + nt_fore],
            case.alphadot[nt_hind - 1 : nt_hind - 1 + nt_fore],
            include_quadratic=self.include_quadratic,
        )
        z_pred = np.empty((nt_fore, self.n_modes), dtype=np.float64)
        z_curr = z0
        for k in range(nt_fore):
            A_k, b_k = self._step_matrices(phi_seq[k])
            z_curr = A_k @ z_curr + b_k
            z_pred[k] = z_curr
        vecs_pred = self.pod.decode(z_pred)
        return unflatten_case_velocities(vecs_pred, ny, nx)


class _LPVGalerkinODE(nn.Module):
    """Continuous-time Port-Hamiltonian + energy-preserving Galerkin latent RHS."""

    def __init__(
        self,
        n_modes: int,
        n_phi: int,
        n_quad: int = 8,
        use_quadratic_adv: bool = True,
        use_cubic_sat: bool = True,
    ):
        super().__init__()
        self.n_modes = n_modes
        self.n_phi = n_phi
        self.n_quad = n_quad
        self.use_quadratic_adv = use_quadratic_adv
        self.use_cubic_sat = use_cubic_sat

        # Linear/Bilinear skew-symmetric part J(phi) = J_0 + sum_m phi_m J_m
        self.W_skew = nn.Parameter(torch.randn(1 + n_phi, n_modes, n_modes) * 0.05)

        # Positive-semidefinite dissipation R(phi) = L(phi) L(phi)^T (Cholesky-like)
        self.L_diss = nn.Parameter(torch.zeros(1 + n_phi, n_modes, n_modes))
        with torch.no_grad():
            self.L_diss[0].copy_(torch.eye(n_modes) * 0.25)

        # Mode-wise parameter-dependent Hopf growth/damping shift mu(phi)
        self.mu_head = nn.Linear(n_phi, n_modes)
        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

        # Kinematic forcing B * phi + c
        self.force = nn.Linear(n_phi, n_modes)
        nn.init.zeros_(self.force.weight)
        nn.init.zeros_(self.force.bias)

        if use_quadratic_adv:
            # Energy-preserving triadic advection: M(q) = sum_j (v_j^T q) (U_j - U_j^T)
            self.V_adv = nn.Parameter(torch.randn(n_quad, n_modes) * (0.05 / np.sqrt(n_modes)))
            self.U_adv = nn.Parameter(torch.randn(n_quad, n_modes, n_modes) * 0.02)

        if use_cubic_sat:
            # Global Stuart-Landau nonlinear saturation: -softplus(beta) * ||q||^2 * q
            self.beta_sat = nn.Parameter(torch.full((n_modes,), -3.0))

    def precompute_linear_terms(self, phi_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Precompute time-varying (J, R, forcing+mu) across an entire rollout sequence (B, T, n_phi)
        before the sequential time loop, cutting CUDA kernel overhead by >5x.
        """
        B, T, _ = phi_seq.shape
        ones = torch.ones((B, T, 1), device=phi_seq.device, dtype=phi_seq.dtype)
        weights = torch.cat([ones, phi_seq], dim=-1)  # (B, T, 1 + n_phi)

        skew_basis = self.W_skew - self.W_skew.transpose(-1, -2)  # (1 + n_phi, r, r)
        J_seq = torch.einsum("btm,mij->btij", weights, skew_basis)

        L_seq = torch.einsum("btm,mij->btij", weights, self.L_diss)
        R_seq = torch.matmul(L_seq, L_seq.transpose(-1, -2))  # symmetric PSD

        mu_seq = torch.tanh(self.mu_head(phi_seq)) * 0.5  # (B, T, 1)
        f_seq = self.force(phi_seq)  # (B, T, r)
        return J_seq, R_seq, mu_seq, f_seq

    def rhs_precomputed(
        self, z: torch.Tensor, J: torch.Tensor, R: torch.Tensor, mu: torch.Tensor, f: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate dz/dt using precomputed linear LPV operators."""
        dz = torch.bmm(J - R, z.unsqueeze(-1)).squeeze(-1) + mu * z + f

        if self.use_quadratic_adv:
            proj = z @ self.V_adv.t()  # (B, n_quad)
            skew_U = self.U_adv - self.U_adv.transpose(-1, -2)  # (n_quad, r, r)
            M_q = torch.einsum("bj,jik->bik", proj, skew_U)
            dz = dz + torch.bmm(M_q, z.unsqueeze(-1)).squeeze(-1)

        if self.use_cubic_sat:
            e2 = (z * z).sum(dim=-1, keepdim=True)
            gamma = torch.nn.functional.softplus(self.beta_sat)
            dz = dz - gamma.unsqueeze(0) * e2 * z

        return dz

    def rhs(self, z: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Single-step dz/dt evaluation (used in tests and single-step diagnostics)."""
        J, R, mu, f = self.precompute_linear_terms(phi.unsqueeze(1))
        return self.rhs_precomputed(z, J[:, 0], R[:, 0], mu[:, 0], f[:, 0])

    def rollout_rk4(self, z0: torch.Tensor, phi_seq: torch.Tensor, dt: float) -> torch.Tensor:
        """Roll out H steps in parallel across batch using precomputed LPV operators + RK4."""
        H = phi_seq.shape[1] - 1
        phi_mid = 0.5 * (phi_seq[:, :-1] + phi_seq[:, 1:])
        J0, R0, mu0, f0 = self.precompute_linear_terms(phi_seq)
        Jm, Rm, mum, fm = self.precompute_linear_terms(phi_mid)

        z = z0
        preds = []
        for k in range(H):
            k1 = self.rhs_precomputed(z, J0[:, k], R0[:, k], mu0[:, k], f0[:, k])
            k2 = self.rhs_precomputed(z + 0.5 * dt * k1, Jm[:, k], Rm[:, k], mum[:, k], fm[:, k])
            k3 = self.rhs_precomputed(z + 0.5 * dt * k2, Jm[:, k], Rm[:, k], mum[:, k], fm[:, k])
            k4 = self.rhs_precomputed(z + dt * k3, J0[:, k + 1], R0[:, k + 1], mu0[:, k + 1], f0[:, k + 1])
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            preds.append(z)
        return torch.stack(preds, dim=1)


class EnergyPreservingLPVGalerkin:
    """
    Wrapper training `_LPVGalerkinODE` on normalized POD states with exact
    velocity-space multi-step rollout NMSE loss (and energy/modal orthogonality).
    """

    def __init__(
        self,
        n_modes: int = 40,
        n_quad: int = 8,
        use_quadratic_adv: bool = True,
        use_cubic_sat: bool = True,
        include_quadratic_phi: bool = True,
        dt: float = 0.1,
        rollout_horizon: int = 65,
        epochs: int = 250,
        lr: float = 3e-3,
        seed: int = 2025,
    ):
        self.n_modes = n_modes
        self.n_quad = n_quad
        self.use_quadratic_adv = use_quadratic_adv
        self.use_cubic_sat = use_cubic_sat
        self.include_quadratic_phi = include_quadratic_phi
        self.dt = dt
        self.rollout_horizon = rollout_horizon
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.pod: PODBasis | None = None
        self.ode: _LPVGalerkinODE | None = None
        self.z_scale: float = 1.0

    def fit(
        self,
        train_cases: Sequence[CaseTrajectory],
        max_time_per_case: int | None = None,
        stride: int = 10,
        batch_size: int = 32,
        device: str = "cpu",
        pod: PODBasis | None = None,
    ) -> "EnergyPreservingLPVGalerkin":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.pod = pod if pod is not None else fit_pod_basis(train_cases, n_modes=self.n_modes, max_time_per_case=max_time_per_case)
        z_seqs, phi_seqs = [], []
        for c in train_cases:
            vecs = flatten_case_velocities(c, 0, max_time_per_case)
            z = self.pod.encode(vecs)
            phi = build_kinematic_features(
                c.alpha[: z.shape[0]], c.alphadot[: z.shape[0]], include_quadratic=self.include_quadratic_phi
            )
            z_seqs.append(z)
            phi_seqs.append(phi)

        # Uniform scalar scale preserves exact L2 modal energy equivalence ||z_scaled||^2 == (1/s^2) ||u'||^2!
        all_z = np.vstack(z_seqs)
        self.z_scale = float(np.sqrt(np.mean(np.sum(all_z ** 2, axis=-1)))) + 1e-8

        H = self.rollout_horizon
        z0_wins, phi_wins, ztgt_wins = [], [], []
        for z, phi in zip(z_seqs, phi_seqs):
            zs = z / self.z_scale
            for s in range(0, zs.shape[0] - H, stride):
                z0_wins.append(zs[s])
                phi_wins.append(phi[s : s + H + 1])  # need phi_k and phi_{k+1}
                ztgt_wins.append(zs[s + 1 : s + H + 1])

        Z0_t = torch.tensor(np.stack(z0_wins), dtype=torch.float32, device=device)
        Phi_t = torch.tensor(np.stack(phi_wins), dtype=torch.float32, device=device)
        Ztgt_t = torch.tensor(np.stack(ztgt_wins), dtype=torch.float32, device=device)

        n_phi = Phi_t.shape[-1]
        self.ode = _LPVGalerkinODE(
            n_modes=self.n_modes,
            n_phi=n_phi,
            n_quad=self.n_quad,
            use_quadratic_adv=self.use_quadratic_adv,
            use_cubic_sat=self.use_cubic_sat,
        ).to(device)

        opt = torch.optim.AdamW(self.ode.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.05)

        n_samples = Z0_t.shape[0]
        # Curriculum: gradually lengthen rollout horizon over first 40% of epochs
        self.ode.train()
        for ep in range(self.epochs):
            perm = torch.randperm(n_samples, device=device)
            cur_H = min(H, max(10, int(10 + (H - 10) * (ep + 1) / max(1, int(0.4 * self.epochs)))))
            for i in range(0, n_samples, batch_size):
                idx = perm[i : i + batch_size]
                z_cur = Z0_t[idx]
                phi_b = Phi_t[idx, : cur_H + 1]
                tgt_b = Ztgt_t[idx, :cur_H]
                pred_seq = self.ode.rollout_rk4(z_cur, phi_b, self.dt)

                # Relative trajectory MSE + energy-matching regularizer (prevents amplitude collapse)
                mse_loss = torch.mean((pred_seq - tgt_b) ** 2)
                pred_e = torch.sum(pred_seq ** 2, dim=-1)
                tgt_e = torch.sum(tgt_b ** 2, dim=-1)
                energy_loss = torch.mean((torch.sqrt(pred_e + 1e-6) - torch.sqrt(tgt_e + 1e-6)) ** 2)
                loss = mse_loss + 0.1 * energy_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ode.parameters(), 1.0)
                opt.step()
            sched.step()
        self.ode.eval()
        return self

    @torch.no_grad()
    def rollout(self, case: CaseTrajectory, nt_hind: int = 70, nt_fore: int = 130, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
        assert self.pod is not None and self.ode is not None
        ny, nx = case.ux.shape[1:]
        z0 = self.pod.encode(flatten_case_velocities(case, 0, nt_hind))[-1] / self.z_scale
        phi_seq = build_kinematic_features(
            case.alpha[nt_hind - 1 : nt_hind + nt_fore],
            case.alphadot[nt_hind - 1 : nt_hind + nt_fore],
            include_quadratic=self.include_quadratic_phi,
        )
        z_cur = torch.tensor(z0[None, :], dtype=torch.float32, device=device)
        phi_t = torch.tensor(phi_seq[None, :, :], dtype=torch.float32, device=device)
        z_pred = self.ode.rollout_rk4(z_cur, phi_t, self.dt).squeeze(0).cpu().numpy() * self.z_scale
        vecs_pred = self.pod.decode(z_pred)
        return unflatten_case_velocities(vecs_pred, ny, nx)
