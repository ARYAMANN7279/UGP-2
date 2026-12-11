"""Mathematical invariant & unit tests for LPV / Port-Hamiltonian Galerkin models."""

import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c22.models.lpv_koopman import AnalyticBilinearDMDc, _LPVGalerkinODE


def test_exact_skew_symmetry_and_energy_dissipation() -> None:
    torch.manual_seed(0)
    ode = _LPVGalerkinODE(n_modes=12, n_phi=5, n_quad=6, use_quadratic_adv=True, use_cubic_sat=True).double()
    z = torch.randn(32, 12, dtype=torch.float64)
    phi = torch.randn(32, 5, dtype=torch.float64)

    # Zero out forcing and linear Hopf shift to isolate energy-conserving + dissipative balance
    with torch.no_grad():
        ode.force.weight.zero_()
        ode.force.bias.zero_()
        ode.mu_head.weight.zero_()
        ode.mu_head.bias.zero_()

    dz = ode.rhs(z, phi)
    dE_dt = torch.sum(z * dz, dim=-1)
    assert torch.all(dE_dt <= 1e-12), f"Energy increased without forcing: max dE/dt = {dE_dt.max().item()}"

    # Pure skew-symmetric + quadratic advection check (R=0, cubic disabled => dE/dt == 0 identically!)
    with torch.no_grad():
        ode.L_diss.zero_()
    dz_cons = ode.rhs(z, phi, include_cubic=False)
    dE_dt_cons = torch.sum(z * dz_cons, dim=-1)
    max_leak = torch.max(torch.abs(dE_dt_cons)).item()
    assert max_leak < 1e-12, f"Expected exact skew-symmetric energy conservation, got {max_leak}"
    print(f"PASS energy-conservation check: max |z^T dz| = {max_leak:.3e}")

    # Extreme-norm stability check for exact analytical cubic Stuart-Landau operator split
    z_huge = torch.ones((4, 12), dtype=torch.float64) * 1e4
    z_next = ode.apply_exact_cubic_flow(z_huge, dt=0.1)
    assert torch.all(torch.isfinite(z_next)) and torch.max(torch.norm(z_next, dim=-1)).item() < 100.0
    print(f"PASS extreme-norm analytic radial split: ||1e4|| -> {torch.norm(z_next[0]).item():.4f}")


def test_bilinear_design_recovery() -> None:
    rng = np.random.default_rng(42)
    r, M = 6, 3
    A_true = rng.normal(scale=0.1, size=(1 + M, r, r))
    B_true = rng.normal(scale=0.1, size=(r, M))
    b_true = rng.normal(scale=0.05, size=(r,))

    z = np.zeros((200, r))
    phi = rng.normal(scale=0.5, size=(200, M))
    z[0] = rng.normal(size=(r,))
    for k in range(199):
        Ak = A_true[0] + sum(phi[k, m] * A_true[m + 1] for m in range(M))
        z[k + 1] = Ak @ z[k] + B_true @ phi[k] + b_true

    model = AnalyticBilinearDMDc(n_modes=r, ridge=0.0, include_quadratic=True, spectral_cap=None)
    model.n_phi = M
    X = model._design_row(z[:-1], phi[:-1])
    Y = z[1:]
    model.W = np.linalg.solve(X.T @ X + 1e-12 * np.eye(X.shape[1]), X.T @ Y)
    A0_est, b0_est = model._step_matrices(phi[50])
    A0_ref = A_true[0] + sum(phi[50, m] * A_true[m + 1] for m in range(M))
    b0_ref = B_true @ phi[50] + b_true
    err = max(np.max(np.abs(A0_est - A0_ref)), np.max(np.abs(b0_est - b0_ref)))
    assert err < 1e-8, f"Bilinear LPV operator recovery failed: max err = {err}"
    print(f"PASS bilinear operator recovery check: max err = {err:.3e}")


if __name__ == "__main__":
    test_exact_skew_symmetry_and_energy_dissipation()
    test_bilinear_design_recovery()
