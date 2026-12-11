# UGP-2 Experiment Log & Pre-Registered Hypotheses (Challenge 2.2)

Following UGP-1 protocol rules (`UGP1_CONTEXT.md` §4): predictions are written and committed **before** running each Kaggle stage; all results use regime-disjoint splits, decoupled amplitude/phase diagnostics alongside Challenge 2.2 NMSE, and $\ge 3$ seeds for stochastic models.

---

## Stage 1 — Data/Physics Audit & Baseline Benchmarks (Completed on Kaggle T4)

Results saved in `results/stage1_fast/stage1_results.json` (`ugp2-c22-stage1-fast`):

### Pre-Registered Checks vs. Observed Outcomes
1. **Python DMDc vs. Official `Challenge2_2_test_DMD.h5`:**
   - *Predicted:* `< 1e-4` rel L2.
   - *Observed:* **`1.67e-14` mean (`6.73e-14` max)** across all 31 blind test cases — exact verification.
2. **Flow Physics & POD Spectrum:**
   - *Predicted:* 2-D incompressibility holds (`div/vort < 0.05`); expected `r=20` `<97%` energy.
   - *Observed:* **`div/vort = 0.0137` mean (`0.0151` max)** — confirmed incompressible 2-D flow outside airfoil body. **Unexpected positive finding:** POD converges much faster than expected (`r=20` captures **`99.496%`**, `r=40` captures **`99.955%`**, `r=60` captures **`99.991%`** fluctuation energy!). Therefore, **temporal dynamics (not spatial truncation) is the primary bottleneck**.
   - Near-body energy fraction ($d \le 0.35$) averages `11.4%`, peaking at `32.3%` (`a25_f0p5`).
3. **Baseline Failure Modes Across Validation Splits (`mean_nmse` / `final_amp_ratio` / `final_phase_cos`):**
   - `in_sample_future` (`[600:800]`): `dmdc_r20` **`0.305`** (`amp=0.939, cos=0.708`), `dmdc_r40_ridge` **`0.250`**, `pod_lstm_r20` **`0.186 ± 0.050`** (`cos=0.854`).
   - `near_resonance_f0p25`: `dmdc_r20` `0.125`, **`dmdc_r40_ridge` explodes (`mean_nmse = 2.086`, `final_nmse = 12.011`, `amp = 3.733`, $\rho = 1.028$)**, `pod_lstm_r20` `0.656 ± 0.252` (high variance, seed 3 collapses to `amp = 0.344`).
   - `freq_interp` (`f0p2, f0p35`): `dmdc_r20` `0.626`, `dmdc_r40_ridge` `0.780`, **`pod_lstm_r20` `0.941 ± 0.114` (`cos = 0.502`)**.
   - `freq_extrap_f0p5` (`f0p5` unseen): **`dmdc_r20` explodes (`2.816`, `final_amp = 2.438`)**, **`dmdc_r40_ridge` blows up to `23.752` (`final_amp = 6.881`)**, `pod_lstm_r20` **`1.858 ± 1.036`** (unstable across seeds).

---

## Stage 2 — Bilinear / Port-Hamiltonian LPV Galerkin Ablations (Pre-Registered Predictions)

Before running `scripts/stage2_sciml_ablation.py` on Kaggle T4:

1. **Analytic Bilinear LPV-DMDc (`bilinear_dmdc_r20_cap`, `bilinear_dmdc_r60_cap`):**
   - Adding $\alpha, \dot\alpha$ bilinear modulation + ridge + spectral cap (`1.002`) eliminates `r>=40` near-resonance & `f0p5` blow-up (`mean_nmse < 0.8` on `near_resonance_f0p25` and `< 1.2` on `freq_extrap_f0p5`, vs `2.09` and `23.75` for `dmdc_r40_ridge`).
2. **Continuous Port-Hamiltonian Linear LPV (`lpv_ph_ode_r40_linear`):**
   - Skew-dissipative continuous integration with mode-wise Hopf shift (`mu(phi)`) and multi-step rollout loss improves `in_sample_future` below `0.15` and `freq_interp` below `0.50` while keeping `final_amp_ratio` within `[0.80, 1.20]` (no LSTM damping or DMDc explosion).
3. **Full Energy-Preserving Galerkin LPV (`lpv_ph_ode_r40_galerkin`, `lpv_ph_ode_r60_galerkin`, 3 seeds):**
   - Adding $q^\top M(q) q = 0$ quadratic advection + cubic Stuart–Landau saturation outperforms `lpv_ph_ode_r40_linear` on `freq_extrap_f0p5` and `near_resonance_f0p25` by preventing unphysical amplitude drift (`final_amp_ratio ∈ [0.85, 1.15]`, `mean_nmse < 0.60` on `freq_extrap_f0p5` and `< 0.35` on `freq_interp`), beating both `dmdc` and `pod_lstm_r20` across all 3 OOD folds.
   - `r=60` improves short-horizon accuracy over `r=40` (`trunc_nmse` drops `5×`), though higher dimensionality may trade slightly on `freq_extrap_f0p5` — we pre-register testing both cleanly.

---

## Stage 2a — Bilinear LPV-DMDc + Initial Port-Hamiltonian Galerkin ODE (Completed on Kaggle CPU, `results/stage2a/stage2a_results.json`)

### Observed Outcomes vs. Stage 2 Predictions
1. **Analytic Bilinear LPV-DMDc (`AnalyticBilinearDMDc`):**
   - `nocap` exploded on `in_sample` (`204,483`) and `freq_extrap_f0p5` (`1.32e8`) — confirming spectral/norm control is strictly necessary for bilinear terms.
   - `bilinear_r40_quadphi_r10_cap1p00` reduced `near_resonance_f0p25` from `2.086` (`dmdc_r40_ridge`) to **`0.4793`** and `freq_extrap_f0p5` from `23.752` down to **`0.7999`**, but naive scalar spectral capping damped final amplitude to **`0.435`**.
   - `bilinear_r20_quadphi_cap1p00` exploded on `f0p5` (`12.526`) while `linphi` stayed bounded (`1.011`), proving unbounded $\dot\alpha^2$ features harm frequency extrapolation.
2. **Initial `lpv_ph_ode_r30_galerkin_3seed` (Explicit RK4, `dt=0.1`, `include_quadratic_phi=True`):**
   - **Massive breakthrough on every non-NaN seed:**
     - `in_sample_future`: Seed 0 **`0.0128`** (`amp=1.002, cos=0.989`), Seed 1 **`0.0093`** (`amp=0.999, cos=0.994`) — **20×–33× better** than `dmdc_r20` (`0.3046`) and **~15×–20× better** than `pod_lstm_r20` (`0.1860`).
     - `near_resonance_f0p25`: Seed 0 **`0.1555`** (`cos=0.922`), Seed 1 **`0.2172`** (`cos=0.795`) — beating `dmdc_r40` (`2.0857`) and `pod_lstm_r20` (`0.6557 ± 0.252`).
     - `freq_interp` (all 3 seeds finite!): **`0.4856 ± 0.021`** (`amp=0.806`) — beating both `dmdc_r20` (`0.6265`) and `pod_lstm_r20` (`0.9406 ± 0.114`).
   - **Diagnosed Failure Mode (`NaN` on Seed 2 & `freq_extrap_f0p5`):** Two numerical issues: (a) unbounded $\dot\alpha^2$ grows too aggressively at $f_P=0.5$, and (b) explicit RK4 at $\Delta t=0.1$ violates its stability limit on the stiff cubic term $-\gamma \|z\|^2 z$ when $\|z\|$ spikes transiently.

---

## Stage 2b — Exact Operator-Split LPV Port-Hamiltonian Galerkin ODE (Pre-Registered Predictions)

Fixes applied in `src/c22/models/lpv_koopman.py` (`tests/test_lpv_math.py` passes with `8.88e-16` conservation and bounded `||1e4|| -> 12.95` radial split):
- Linear bounded kinematics (`include_quadratic_phi=False` + smooth `2.5 * tanh(phi / 2.5)` modulation + bounded `L_diss`).
- `n_substeps=2` RK4 ($\Delta t_{\text{sub}} = 0.05$) coupled with **exact analytical Stuart–Landau operator splitting** $z \leftarrow z (1 + 2\gamma\Delta t\|z\|^2)^{-1/2}$.

**Pre-registered predictions for `scripts/stage2b_stable_galerkin.py` (`r=30`, 3 seeds):**
1. **Zero `NaN`s:** `3/3` seeds finite and stable across **all 4 splits**, including `freq_extrap_f0p5`.
2. **`lpv_ph_ode_r30_galerkin_split` vs. baselines:**
   - `in_sample_future`: `mean_nmse <= 0.03`, `final_amp_ratio ∈ [0.92, 1.08]`, `final_phase_cos >= 0.97`.
   - `near_resonance_f0p25`: `mean_nmse <= 0.30` (beating `pod_lstm` `0.656` and `dmdc_r40` `2.086`).
   - `freq_interp`: `mean_nmse <= 0.45` (beating `dmdc_r20` `0.626` and `pod_lstm` `0.941`).
   - `freq_extrap_f0p5`: `mean_nmse <= 0.85` with `final_amp_ratio >= 0.60` (avoiding `dmdc_r20` `2.82` explosion and `bilinear` `0.43` over-damping).
3. **Ablation (`galerkin_split` vs `linear_split` without $M(z)z$ & cubic split):** Adding exact energy-preserving triadic advection $M(z)z$ + cubic split improves `freq_extrap_f0p5` and multi-seed variance relative to the linear-in-$z$ LPV ODE.

