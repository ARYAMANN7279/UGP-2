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
