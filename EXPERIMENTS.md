# UGP-2 Experiment Log & Pre-Registered Hypotheses (Challenge 2.2)

Following UGP-1 protocol rules (`UGP1_CONTEXT.md` §4): predictions are written and committed **before** running each Kaggle stage; all results use regime-disjoint splits, decoupled amplitude/phase diagnostics alongside Challenge 2.2 NMSE, and $\ge 3$ seeds for stochastic models.

---

## Stage 1 — Data/Physics Audit & Baseline Benchmarks (Pre-Registered Predictions)

1. **Python DMDc vs. Official `Challenge2_2_test_DMD.h5`:**
   - Prediction: Mean relative L2 difference across all 31 test forecasts $< 10^{-4}$ (machine-precision subspace match modulo degenerate SVD signs).
2. **Flow Physics Outside Immersed Airfoil:**
   - Prediction: Fluid interior ($d_{\text{body}} > 0.24$, $2$-cell border excluded) obeys 2-D incompressibility ($\|\nabla\cdot\mathbf{u}\|_{\text{rms}} / \|\omega\|_{\text{rms}} < 0.05$ across all 16 cases).
   - High-gradient / high-variance boundary band around the moving plate $(x_a(t), y_a(t))$ limits low-rank linear POD truncation at $r=20$ (we predict $r=20$ captures $<97\%$ fluctuation energy, vs $>99\%$ only above $r \approx 60\text{–}100$).
3. **Baseline Failure Modes on Regime-Disjoint Splits:**
   - `DMDc (r=20)`: Near-zero NMSE on `In-sample [600:800]` ($<0.3$), **catastrophic blow-up (`mean_nmse > 1.0`, `final_amp_ratio > 2.0`) on `near_resonance_f0p25`** (matching Fig. 10a/11b in the paper), and moderate degradation on `freq_extrap_f0p5`.
   - `POD-LSTM (r=20, 3 seeds)`: Better worst-case NMSE on `near_resonance_f0p25` than unregularized DMDc, **but exhibits systematic amplitude damping (`final_amp_ratio < 0.75`)** on OOD rollouts.
