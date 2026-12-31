# UGP-2 Experiment Log & Pre-Registered Hypotheses (Challenge 2.2)

Following UGP-1 protocol rules (`docs/UGP1_CONTEXT.md` §4): predictions are written and committed **before** running each Kaggle stage; all results use regime-disjoint splits, decoupled amplitude/phase diagnostics alongside Challenge 2.2 NMSE, and $\ge 3$ seeds for stochastic models.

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


---

## Stage 2 (T4 run, `results/stage2/stage2_results.json`) — recorded 2026-12-14

Run with the pre-operator-split code (`64d192b`); it finished after Stage 2a but had not been written up.

| Prediction | Outcome |
| --- | --- |
| Bilinear DMDc cap: near-resonance `< 0.8`, `f0p5` `< 1.2` | r=20 **failed** (0.94 / 16.7); r=60 held (0.62 / 0.90) |
| `r40_linear`: in-sample `< 0.15`, interp `< 0.50`, amp in [0.8, 1.2] | NMSE held (0.014 / 0.49); amp **failed** near resonance (1.48); NaN on `f0p5` |
| Galerkin r40/r60: stable, `f0p5 < 0.60`, interp `< 0.35` | **Failed**: r40 NaN on every split; r60 gave 0.0049 in-sample and 0.19 near resonance but NaN on interp and `f0p5` |

## Stage 2b — partial (`results/stage2b/stage2b_partial_from_log.json`)

The CPU kernel was cancelled at about 11.5 h (40–55 min per model), before writing its JSON. Numbers are recovered from its log.

| Split | linear r30 | Galerkin r30 | Prediction for Galerkin |
| --- | --- | --- | --- |
| in_sample_future (3 seeds) | 0.048 | **0.029 ± 0.003** (amp 1.00, cos 0.98) | `<= 0.03`: held |
| near_resonance (3 seeds) | 1.41 | **0.19 ± 0.03** (amp 0.71, cos 0.88) | `<= 0.30`: held |
| freq_interp | 0.43 (2 seeds) | not run | open |
| freq_extrap_f0p5 | not run | not run | open |

## Analog (periodic-replay) baseline — measured locally, `src/c22/analog.py`

For a seen `(alpha0, f_P)`, replay the training window whose pitch kinematics match over all 200 steps and whose velocity best matches the 70-frame hindcast.

- Held-out check (library frames 0–599, forecast 670–799): median NMSE **8.6e-8**. 12 of 16 cases are below 1e-3 and `a30_f0p1` is 1.0e-2.
- It fails where the wake is not phase-locked (`a30_f0p05` 1.31, `a30_f0p35` 0.56), so the mean (0.12) is worse than the neural ODE.
- Consequence: the in-sample-future skill of any model has to be judged against this. It says nothing about unseen conditions.

## Stage 3 — JAX port, ablations and blind forecasts (pre-registered 2026-12-14, before running)

`scripts/stage3_jax.py`. Same equations, loss and optimiser as `lpv_koopman.py`, compiled and vmapped over 5 seeds. LRO folds are scored on hindcast windows starting at 100, 300 and 500.

Predictions:
1. JAX and PyTorch rollout and gradients agree to `< 1e-3` relative.
2. `galerkin_r30` has no NaN on any split; freq_interp `<= 0.45`; `f0p5` `<= 0.85` with final amp `>= 0.60`.
3. The 5-seed ensemble NMSE is no worse than the single-seed mean on every LRO fold.
4. Dense training (stride 4, 300 epochs) lowers the LRO-average NMSE by `>= 10 %` at the same r.
5. r=60 beats r=30 in-sample but changes the LRO average by less than 10 %.
6. Fine-tuning on the 70-frame hindcast lowers near-resonance NMSE by `>= 10 %` without worsening another fold by more than 10 %.

Fixed selection rules:
- Model: lowest ensemble NMSE averaged over the three LRO folds; within 5 % take the earlier (simpler) candidate.
- Seen blind cases: replay if it beat the selected model on frames 670–799 **and** its blind hindcast NMSE is `<= 5e-3`; otherwise the model.
- Limitation: training has only `alpha0` 25 and 30, so no fold tests interpolation to the blind `a28` cases.

### Stage 3 compute change (2026-12-14, before any result)
Kaggle returned a CPU-only machine for TPU requests and both GPU slots were busy, so Stage 3 runs as four CPU shards (one per split) plus a final run. Equations, configs, seeds, predictions and selection rules are unchanged. A dense config is skipped if its predicted cost would pass a 10.5 h budget; a config is eligible for selection only if all three LRO folds finished it.

### Stage 3 addendum: periodic-extrapolation baseline (pre-registered 2026-12-14, before running)

Added after the near-resonance shard showed hindcast adaptation taking `galerkin_r60` from 0.154 to 0.0047, which suggests the response is locked to the pitching. `scripts/periodic_baseline.py` continues the 70-frame hindcast with a per-pixel harmonic fit at the pitching frequency (no training; harmonic count chosen on hindcast frames 55-69). It applies only when the hindcast holds a full period (`f >= 0.15`).

Predictions:
1. On `a25_f0p25` and `a30_f0p25` its NMSE is below the adapted `galerkin_r60` value of 0.0047.
2. It fails on `a30_f0p35` (NMSE `> 0.1`), as replay did.
3. Wherever its self-check NMSE is `<= 0.01`, its forecast NMSE is `<= 0.02`.

This changes no selection rule already fixed above.

Outcome (`results/stage3/periodic_baseline.json`): all three predictions held.
1. `f0p25` near resonance: 1.9e-6 to 3.8e-6, about 1000x below adapted `galerkin_r60` (0.0047).
2. `a30_f0p35` fails (0.58-0.63). Not predicted: `a30_f0p4` and `a30_f0p5` fail too (0.73-0.96).
3. 27 of 36 windows pass the self-check (`<= 0.01`); their worst NMSE is 0.0015.

On the blind set 16 of 31 cases pass the self-check (10 at `a25`, `a28_f0p15`, 5 at `a30`). For these a no-training baseline is likely far better than any model tried so far; the neural model matters for the other 15. Using it in the submission would be a new selection rule, not yet adopted.

### Stage 3 validation outcomes (four CPU shards, `results/stage3/`)

Seed-ensemble NMSE (`plain` / `adapted` to the 70-frame hindcast):

| Config | in-sample future | near resonance | freq interp | freq extrap f0p5 | LRO average |
| --- | --- | --- | --- | --- | --- |
| `linear_r30` | 0.032 / 0.042 | 1.360 / 0.022 | 0.421 / 0.032 | 0.221 / 0.046 | 0.667 / 0.033 |
| `galerkin_r30` | 0.016 / 0.024 | 0.126 / 0.0075 | 0.342 / 0.018 | 0.221 / 0.035 | 0.230 / **0.020** |
| `galerkin_r60` | 0.0085 / 7.05 | 0.154 / 0.0047 | 0.340 / 0.015 | 148 / 105 | 49 / 35 |

Against the predictions:
1. Held: parity about 1.4e-6.
2. Held: no NaN; freq_interp 0.342; f0p5 0.221 with amp 0.72.
3. Held on every LRO fold and config.
4. Not tested: the dense configs did not fit the CPU time budget.
5. Half held: r=60 beats r=30 in-sample (0.0085 vs 0.016), but its LRO average is far worse because it blows up on f0p5.
6. Held for the LRO folds. In-sample, adaptation makes `galerkin_r30` worse (0.016 to 0.024).

Selected by the fixed rule: `galerkin_r30`, adapted.

The three LRO windows (100, 300, 500) give nearly identical scores where the response repeats with the pitching, so they are not three independent tests.

### Stage 3 rule added before the final run (2026-12-14)
Decided by Aryamann after seeing the validation results above, so it is **not** part of the original pre-registration: a blind case whose periodic-extrapolation self-check NMSE is `<= 0.01` is forecast by periodic extrapolation (16 of 31 cases). All other cases follow the rules fixed earlier.

### Stage 3 blind forecasts (final run, `results/stage3/stage3_submission.json`)

`galerkin_r30`, retrained on all 16 training cases, adapted per case. Sources for the 31 cases: 16 periodic extrapolation, 4 replay, 11 model. The h5 (`results/stage3/Challenge2_2_test_LPVGalerkin.h5`, gitignored) has not been sent to anyone.

Checks (no blind truth exists, so none of these measures accuracy):
- Format validates; all values finite; maximum speed stays within 3 % of the hindcast's.
- The 16 periodic forecasts reproduce locally to about 5e-15.
- On those 16 cases the model differs from the periodic forecast by NMSE 0.0013-0.038 (median 0.005). If the periodic forecast is right there, that is the model's blind error on phase-locked cases.
- The official DMDc files differ from ours by NMSE 4.3-7.5 on the four `f0p23`/`f0p27` cases, where the paper reports DMDc blowing up.
- Start jump is 1.4-1.7 hindcast steps for `a28_f0p05`, `a28_f0p1`, `a30_f0p05`; about one step elsewhere.

Least trustworthy: the 11 model cases, above all the six `a28` ones and `f <= 0.1`. No validation fold held out an `alpha0` or a low frequency, and these cases do not repeat within the hindcast.

### Stage 3 low-frequency check (pre-registered 2026-12-14, before running)

In-sample (`in_sample_future`, `galerkin_r30`), adaptation to the hindcast made all four `f <= 0.1` cases worse: `a30_f0p1` 0.0185 to 0.137, `a30_f0p05` 0.028 to 0.072, `a25_f0p05` 0.026 to 0.044, `a25_f0p1` 0.021 to 0.025. At `f >= 0.2` it mostly helped. Reading: below `f = 0.15` the 70-frame hindcast holds less than one pitching cycle, so fine-tuning fits one phase. That test is in-sample, so it is not conclusive.

New split `lowfreq_a30`: hold out `a30_f0p05` and `a30_f0p1`, train `galerkin_r30` on the other 14 cases (5 seeds, same settings), score plain and adapted on windows starting at 100, 130, 170 and 230 (100, 300, 500 would all give the same phase here). Only `galerkin_r30` is run.

Predictions:
1. Adapted NMSE is at least 20 % worse than plain.
2. Plain NMSE is `<= 0.1`.

Rule fixed now: if prediction 1 holds, blind cases with `f < 0.15` (`a28_f0p05`, `a28_f0p1`, `a30_f0p05`, `a30_f0p1`) are forecast by the plain model; all other rules stay. Limits: this tests an unseen `alpha0 = 30` at low frequency, not the blind `a28` cases; `a30_f0p15` (hindcast just over one cycle) stays adapted.

Outcome (`results/stage3/stage3_results_lowfreq_a30.json`): both predictions failed.
1. Adapted was 23 % **better** than plain (0.445 vs 0.577), not worse.
2. Plain NMSE was 0.577, not `<= 0.1`.

So the rule does not trigger: all model forecasts keep hindcast adaptation and the submitted file is unchanged (the script with this result reproduces it; not rerun). The in-sample reading above was wrong as a guide for unseen conditions, where adaptation helps even below one cycle (amplitude 0.79, phase cosine 0.51 adapted).

The real finding: with `a30` at `f <= 0.1` held out, the model is poor either way (NMSE about 0.45-0.58; the four phase windows range 0.18-0.64 adapted). Blind `a28_f0p05` and `a28_f0p1` are unseen conditions at those frequencies, so expect large errors there. `a30_f0p05` and `a30_f0p1` are seen conditions and should do better (in-sample 0.03-0.14).

### Corrected test input (2026-12-15)

The organisers fixed `alphadot` for `f0p23` and `f0p27` at `a25` and `a30` in `Challenge2_2_test_input.h5` (our copy had the old file). Compared on Kaggle (`results/stage3/test_input_fix_report.json`) against the corrected file from their Drive folder (kept locally in `challenge_2_2/data/`, gitignored; also the private Kaggle dataset `ugp2-c22-test-input-fixed`): only `alphadot` of exactly those four cases differs. Hindcast frames, angle and plate coordinates are identical in all 31 cases, and in the corrected file the pitch rate matches the derivative of the angle to 2.6 % or better.

Effect on our submission: none. The four affected forecasts come from the periodic baseline, which uses neither angle nor pitch rate, and no submitted forecast reads those four cases' pitch rate. Only the unsubmitted model forecasts for them, used for the disagreement and seed-spread diagnostics in `stage3_submission.json`, saw the faulty rate. The earlier note that the official DMD files differed from ours by NMSE 4.3-7.5 on these four cases is explained by the faulty input, not by DMD blowing up at resonance.

### Stage 3 amendment: dense training as its own shards (2026-12-15, before running)

Prediction 4 (dense training, stride 4 and 300 epochs, lowers the LRO-average NMSE by `>= 10 %` at the same r) was never tested, because the dense configs did not fit the 10.5 h budget after the other configs in the same shard. `galerkin_r30_dense` now runs alone, one Kaggle CPU shard per split (`STAGE3_CONFIGS=galerkin_r30_dense`), with the same code, seeds and windows. Predicted cost per shard: 6.9-8.2 h. `galerkin_r60_dense` (predicted about 25 h) stays untested. Prediction 4 is scored on `galerkin_r30_dense` against `galerkin_r30`, plain and adapted separately. If the dense model wins under the fixed selection rule, the final run is repeated with it.

### Stage 3 rule: seen conditions use the model without adaptation (2026-12-15, before the next final run)

Not pre-registered: chosen from the existing `in_sample_future` results, which are the validation that matches blind cases at training conditions (same `alpha0` and `f`, later frames). There `galerkin_r30` plain beats adapted on the ensemble mean (0.0155 vs 0.0236) and on the spread across cases (std 0.011 vs 0.035; the organisers now score the NMSE standard deviation too), and on all three seen blind cases that use the model: `a30_f0p05` 0.028 vs 0.072, `a30_f0p1` 0.0185 vs 0.137, `a30_f0p35` 0.021 vs 0.022. Rule: for a blind case at a training condition, use plain if plain beat adapted on `in_sample_future` for the selected config; unseen conditions keep the LRO-selected choice. Applied at the next final run.

## Stage 4: adapt only a few parameters per case (pre-registered 2026-12-15, before any run)

**Question.** Full adaptation retrains every weight on 70 frames. It helps unseen conditions (LRO average 0.0203 vs 0.230 plain) but hurts seen ones (0.0236 vs 0.0155) and leaves unseen low frequency poor (0.445). Literature (CoDA, ICML 2022; arXiv 2608.07189, phase drift dominates wake rollout error) suggests adapting a small per-case context instead.

**Arms** (all on `galerkin_r30`, same training, seeds and windows as Stage 3; one Kaggle CPU job runs all five splits):
- `plain`, `adapted`: the Stage 3 controls, rerun in the same job so every comparison is within one training.
- `bias`: only the growth-rate and forcing biases `mu_b`, `f_b` move (60 numbers per seed).
- `rate`: only a new time scale `log_tau` moves; the right-hand side is multiplied by `exp(log_tau)`, starting at 0 (1 number per seed).
- `bias_rate`: both.
- Subset arms: Adam, lr `1e-2`, 100 steps, gradient clip 1, proximal weight `1e-3` on the moved numbers, horizon 30. Fixed now, not tuned.

**Gate.** `tests/test_adapt_subset.py` runs first in the job: `log_tau = 0` reproduces the rollout exactly, each arm moves only its own parameters, and each lowers the hindcast error on a synthetic case. A failure stops the job.

**Predictions** (within this job):
1. On `lowfreq_a30`, the best subset arm has ensemble NMSE `<= 0.8 x adapted`.
2. On the LRO average, no subset arm beats `adapted` by more than 5 %.
3. On `in_sample_future`, the best subset arm is `<= plain`.

**Rules for the next final run** (fixed now; arm results come from `galerkin_r30` and are reused if Stage 3 selects the dense config):
- Seen conditions: the arm among `plain` and the subset arms with the lowest `in_sample_future` NMSE; within 5 % prefer `plain`.
- Unseen, `f >= 0.15`: the arm among `adapted` and the subset arms with the lowest LRO average; within 5 % prefer `adapted`.
- Unseen, `f < 0.15`: the best subset arm on `lowfreq_a30` if it is `<= 0.8 x adapted`, else `adapted`.

## Submission driver (2026-12-15)

The challenge site requires open-source code in a "driver + utilities" layout like the organisers' baselines. `challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py` follows their DMD driver's five steps (read data, train, in-sample check, forecast, write and check the results file) and reads its choices from `recipe.json`. The forecasting loop moved from `scripts/stage3_jax.py` into `src/c22/pipeline.py` (`make_forecasts`), which both call, so the driver and the experiments cannot drift apart. The Stage 3 final mode now writes the recipe it derives from validation, which is copied next to the driver.

The committed recipe applies the rules fixed so far: Stage 3 selection (`galerkin_r30`, adapted), the replay and periodic rules, and the seen-conditions rule (seen cases use `plain`). It will change if the dense-training or Stage 4 rules trigger. Check run on Kaggle (`ugp2-c22-driver`, corrected test input): periodic and replay cases must match the current results file exactly, unseen model cases must match closely, and the three seen model cases (`a30_f0p05`, `a30_f0p1`, `a30_f0p35`) change by design.

### Stage 4 outcome (2026-12-16)

Gate test `tests/test_adapt_subset.py` passed inside the job (`ok`). Ensemble NMSE, `galerkin_r30`:

| Split | plain | adapted | bias | rate | bias_rate |
| --- | --- | --- | --- | --- | --- |
| in_sample_future | **0.0155** | 0.0236 | 0.0180 | 0.0199 | 0.0233 |
| near_resonance_f0p25 | 0.1264 | **0.0075** | 0.0280 | 0.1088 | 0.0277 |
| freq_interp | 0.3423 | **0.0184** | 0.1044 | 0.2965 | 0.0943 |
| freq_extrap_f0p5 | 0.2214 | **0.0350** | 0.0979 | 0.1842 | 0.0903 |
| LRO average | 0.2300 | **0.0203** | 0.0768 | 0.1965 | 0.0708 |
| lowfreq_a30 | 0.5770 | **0.4449** | 0.7372 | 0.5116 | 0.7415 |

- Prediction 1 (best subset arm <= 0.8 x adapted on lowfreq_a30): **refuted**. Best subset arm is `rate`, 0.512 vs 0.445.
- Prediction 2 (no subset arm beats adapted by more than 5% on the LRO average): **held**. Adapted is 3.5x better than the best subset arm.
- Prediction 3 (best subset arm <= plain on in_sample_future): **refuted**. `bias` 0.0180 vs plain 0.0155.

Final rules applied: seen cases -> plain; unseen f >= 0.15 -> adapted; unseen f < 0.15 -> adapted. The recipe is unchanged.

Reading: `bias` cuts the hindcast error 55x in the gate test (0.040 -> 0.0007) yet forecasts worse, so with 70 frames it fits the hindcast without fixing the dynamics. The phase-drift idea from the literature did not carry over to this model: `rate` barely moves either error.

### Dense-training outcome (2026-12-16, `results/stage3/dense/`)

Seed-ensemble NMSE, plain / adapted:

| Config | in-sample future | near resonance | freq interp | freq extrap f0p5 | LRO average |
| --- | --- | --- | --- | --- | --- |
| `galerkin_r30` | 0.016 / 0.024 | 0.126 / 0.0075 | 0.342 / 0.018 | 0.221 / 0.035 | 0.230 / **0.020** |
| `galerkin_r30_dense` | **0.0030** / 0.0037 | 0.108 / **0.0055** | 0.234 / **0.0086** | **0.080** / 2.515 | 0.141 / 0.843 |

Prediction 4 (dense lowers the LRO average by `>= 10 %`): **held for plain** (-39 %), **refuted for adapted**. Adapted dense is better on near resonance (-27 %) and freq interp (-53 %), and on 5 of 6 f0p5 windows (0.017-0.034), but one window (`a30_f0p5@500`) blows up to 14.96 (final amplitude 4.3x truth), which sets its average to 2.5.

Fixed selection rule (lowest LRO average): `galerkin_r30`, adapted, unchanged. The dense model is not adopted.

Not pre-registered, noted for a later decision: in-sample, dense plain is 5x better than `galerkin_r30` plain (0.0030 vs 0.016); this is the arm the three seen blind cases use. An amplitude guard on adaptation (fall back to plain when the adapted forecast grows past the hindcast amplitude) would have removed the one blow-up; any such rule would be chosen after seeing these results.

### Driver check (2026-12-16, `ugp2-c22-driver`, corrected test input)

Compared with `results/stage3/Challenge2_2_test_LPVGalerkin.h5`, field by field:
- 20 periodic and replay cases: identical (relative difference 0).
- 8 unseen model cases (`a28` except `f0p15`, `a30_f0p15`, `a30_f0p6`): relative difference <= 1.0e-6.
- 3 seen model cases now use plain, as the seen-conditions rule says: `a30_f0p05` 1.2e-1, `a30_f0p1` 1.4e-1, `a30_f0p35` 5.9e-2 (uy).

The check passed. The driver's file (`results/submission/`) is the current submission candidate.

## Stage 5: blow-up guard on adaptation (pre-registered 2026-12-16, before running)

**Not blind.** The guard was designed after seeing the dense `a30_f0p5@500` blow-up. Its threshold is fixed here without tuning, and a fresh fold that no earlier stage held out (`freq_f0p4`) is the confirmation test.

**Guard (arm `guarded`).** For each seed separately, adapt to the 70-frame hindcast as before. Let `zbar` be the mean POD coefficient vector over the hindcast and `A_h = max_t ||z_h(t) - zbar||`. If the adapted forecast has `max_t ||z_f(t) - zbar|| > 1.5 * A_h`, that seed uses its plain forecast instead. The ensemble then averages the 5 seeds as usual. The guard reads only the hindcast and the forecast, never the truth.

**Jobs** (Kaggle CPU, same code, seeds and windows as Stage 3):
- `galerkin_r30_dense` on `near_resonance_f0p25`, `freq_interp` and `freq_extrap_f0p5` with arms plain / adapted / guarded (retrained; seeds are fixed, so plain and adapted should reproduce the earlier dense numbers).
- `freq_f0p4` (new fold: `a25_f0p4` and `a30_f0p4` held out, windows 100/300/500): `galerkin_r30` and `galerkin_r30_dense`, arms plain / adapted / guarded.
- `lowfreq_a30`: `galerkin_r30_dense`, arms plain / adapted / guarded.

**Predictions:**
1. On the LRO average (three original folds), dense `guarded` is at least 10 % below the current selection (`galerkin_r30` adapted, 0.0203), so `<= 0.0183`.
2. The guard fires on at least one seed of `a30_f0p5@500`, and on at most 10 % of the other seed-windows of the three LRO folds.
3. On `freq_f0p4`, dense `guarded` is no worse than `galerkin_r30` adapted.
4. `guarded` is never worse than `adapted` by more than 5 % on any fold.

**Adoption rule.** Dense `guarded` replaces `galerkin_r30` adapted for unseen cases with `f >= 0.15` only if prediction 1 holds **and** on `freq_f0p4` it is not more than 10 % worse than `galerkin_r30` adapted. If adopted:
- seen cases: dense plain (in-sample 0.0030 vs dense adapted 0.0037, the same reasoning as the seen-conditions rule);
- unseen cases with `f < 0.15`: whichever of dense `guarded` and `galerkin_r30` adapted (0.445) is lower on `lowfreq_a30`;
- periodic and replay rules unchanged.
Otherwise the recipe stays as it is.

### Stage 5 outcome (2026-12-16, `results/stage5/`)

Seed-ensemble NMSE:

| Split | Config | plain | adapted | guarded |
| --- | --- | --- | --- | --- |
| near_resonance_f0p25 | dense | 0.1075 | 0.0055 | 0.0055 |
| freq_interp | dense | 0.2344 | 0.0086 | 0.0086 |
| freq_extrap_f0p5 | dense | 0.0802 | 2.5153 | **0.0253** |
| LRO average | dense | 0.1407 | 0.8431 | **0.0131** |
| freq_f0p4 (fresh) | `galerkin_r30` | 0.0426 | 0.0307 | 0.0307 |
| freq_f0p4 (fresh) | dense | 0.0149 | 0.0074 | **0.0074** |
| lowfreq_a30 | dense | 0.3134 | 0.3017 | **0.2644** |

Plain and adapted reproduce the earlier dense numbers exactly, as fixed seeds should.

1. **Held.** Dense guarded LRO average 0.0131 vs 0.0203 for the current selection (-35 %).
2. **Held.** The guard fired on 1 of 5 seeds at `a30_f0p5@500` and on none of the other 119 seed-windows of the three LRO folds.
3. **Held.** On the fresh fold, dense guarded 0.0074 vs `galerkin_r30` adapted 0.0307 (4x lower). The guard did not fire there.
4. **Held.** Guarded is equal to adapted where the guard is silent and better where it fires. On `lowfreq_a30` it fired on 5 of 40 seed-windows (all `a30_f0p05`) and lowered the error from 0.302 to 0.264.

**Adopted** under the rule fixed above. New recipe: `galerkin_r30_dense`; seen cases plain; unseen cases guarded, including `f < 0.15` (0.264 vs `galerkin_r30` adapted 0.445, so no second model). Replay list recomputed against the dense model on frames 670-799, as the Stage 3 rule says: `a30_f0p1` drops out (dense plain 0.0032 vs replay 0.0100); the same 13 cases result whether compared with dense plain or adapted. Final run: `ugp2-c22-driver` with this recipe.

### Final driver run v2 failed: NaN forecast for a30_f0p6 (2026-12-16)

The run trained `galerkin_r30_dense` (27,160 s; in-sample check mean NMSE 0.0025, std 0.0016) and made all 31 forecasts
(16 periodic, 4 replay, 11 model), but the format check stopped it: `a30_f0p6` was entirely NaN. That case lies above
every training frequency (max f0p5) and uses the guarded arm. The guard compared `max norm > 1.5 x hindcast`, and
`NaN > x` is False, so a seed whose adapted forecast went to NaN was not swapped and the ensemble mean became NaN.

Fix (a bug in the guard as written, not a new rule; a non-finite forecast is the extreme case of the blow-up it
was pre-registered to catch):
- `guard_fires` now also fires on a non-finite forecast.
- If a seed's plain fall-back is non-finite too, that seed leaves the ensemble; if every seed is non-finite the run stops.
- `tests/test_guard.py` adds a NaN case. Stage 5 validation never produced a NaN, so its numbers are unchanged.
- The driver now saves the trained weights (`model.pkl`) and takes `--load-model`, so a later forecasting fix needs no retraining,
  and writes `sources.json` (with the guard log) before the format check, so a failed run still leaves diagnostics.

### Final driver run v3 (2026-12-17): passes; this is the submission candidate

Commit `20af276`, `galerkin_r30_dense` trained in 22,620 s; in-sample check mean NMSE 0.0025 (std 0.0016), the same as v2.
31 forecasts: 16 periodic, 4 replay, 11 model; the format check passed on Kaggle and again locally against the corrected test input.

- Guard log: `a30_f0p6` fired on seed 1 only (the seed whose adapted forecast was NaN in v2), so the fix did what it should.
  `a28_f0p05` fired on 4 of 5 seeds, so that forecast is mostly unadapted. No seed was left non-finite after the fall-back.
- Against the v1 file (`galerkin_r30`): the 20 periodic and replay forecasts are identical; the 11 model forecasts differ by
  9-44% of their fluctuation energy (largest `a28_f0p45` 0.44, `a28_f0p05` 0.29).
- Forecast size against the given frames (fluctuation rms ratio): 0.87-1.22 for the nine cases at f >= 0.1, and 2.2 (`a28_f0p05`)
  and 1.9 (`a30_f0p05`) at f = 0.05, where the 70 given frames cover about a third of a pitching cycle and so understate the swing.
  The seen case `a30_f0p05` is unadapted and scored 0.0042 in the in-sample check, so a ratio near 2 is expected there; no sign of blow-up.

Outputs: `results/submission/` (results file gitignored; `model.pkl` with the trained weights, `sources.json` with the guard log, run log).
The v1 outputs are kept in `results/submission/previous/v1_galerkin_r30/`.

## Stage 6: the a28 low-frequency cases (pre-registered 2026-12-17, before running)

The blind `a28_f0p05` and `a28_f0p1` are the weakest forecasts: no training run has alpha0 = 28 (it sits at the
bifurcation), and the 70 given frames cover a third (f0p05) or two thirds (f0p1) of a pitching cycle.

Diagnostics run first, on training data only (exploratory; they decided what to test, not the rule below):
1. **The low-frequency flow is not periodic.** In `a30_f0p05` and `a30_f0p1`, the frame one pitching period earlier misses
   the current one by 1.5-1.9 times the fluctuation energy, so continuing the given frames cannot work at f <= 0.1.
2. **The flow is not a function of the instantaneous angle and rate.** A forecast that averages training frames with
   the nearest (alpha, alphadot), with `a30_f0p05`/`a30_f0p1` held out, scored 2.1-3.0 (fluctuation-normalised, K = 1-50
   neighbours, with or without matching the given frames' mean), against 0.26 for the model. Dropped.
3. **The remaining model error is phase drift, not amplitude.** On `lowfreq_a30` (guarded), end-of-horizon amplitude
   ratios are 0.65-1.02 and phase cosines 0.35-0.91. Even the oracle rescaling of each forecast (c = cos/amp, which
   needs the truth) lowers the end-of-horizon error by only 0-26% (mean about 10%).

Under per-step NMSE, when the phase is uncertain the error-minimising forecast is an average over plausible phases.
The plain and the adapted seeds drift differently, so pooling them is a cheap way to average over phase.

**Arm `mixed`:** the 5 plain seeds and the 5 guarded seeds pooled into one 10-member ensemble mean.
**Test:** `lowfreq_a30` (holds out `a30_f0p05` and `a30_f0p1`, windows 100/130/170/230), `galerkin_r30_dense`, arms
plain / adapted / guarded / mixed; training is deterministic, so guarded should reproduce Stage 5 (0.2644).

Predictions:
1. `mixed` ensemble NMSE <= 0.95 x `guarded` (i.e. <= 0.251 if guarded reproduces 0.2644).
2. `mixed`'s worst window is no worse than `guarded`'s worst window.

Adoption rule: if both hold, the blind unseen cases below f = 0.15 (`a28_f0p05`, `a28_f0p1`) switch to `mixed`
(`arm_unseen_low`), applied with the saved weights (`--load-model results/submission/model.pkl`, no retraining). Otherwise
nothing changes. Either way the per-window ensemble forecasts are saved (`*.preds.npz`) for later analysis.
My prior: a small gain at best, since even the oracle rescaling recovers only about 10%.

### Stage 6 amendment (2026-12-17, while the job runs)

`evaluate()` sized its per-seed lists by `SEEDS` (5), but `mixed` returns 10 members, so the `mixed` arm will raise
`IndexError` in the running job. The job still saves the plain, adapted and guarded ensemble means per window
(`*.preds.npz`, written after the error is caught). The `mixed` ensemble mean is by definition the average of the plain
and guarded ensemble means whenever no seed is dropped, so its score will be computed locally from those, with the
same metric and the same rule. Fixed in `scripts/stage3_jax.py` for later runs.

## Stage 7: a mixture of forecasters for the unseen low-frequency cases (pre-registered 2026-12-17, before running)

Same test as Stage 6 (`lowfreq_a30`: `a30_f0p05` and `a30_f0p1` held out, windows 100/130/170/230, 8 windows).
Each forecaster's ensemble-mean forecast per window is saved, and the mixtures are scored locally with the challenge metric.

Forecasters:
- G: `galerkin_r30_dense`, seeds 2025-2029, plain and guarded (Stage 6 job).
- G': `galerkin_r30_dense`, new seeds 2030-2034, plain and guarded (job `ugp2-c22-s7-seeds`).
- L: `linear_r30_dense` (no quadratic term, so different dynamics), plain and guarded (job `ugp2-c22-s7-linear`).
- A: replay of the same-frequency training run at the other angle, aligned in pitching phase and shifted by the difference
  of the given frames' mean (laptop; no training).
- H: the mean of the 70 given frames, held constant (laptop).

Candidates:
- **E (no fitting):** equal-weight average of the model forecasters' ensemble means (G, G', L, each plain and guarded).
- **W (fitted):** non-negative weights summing to 1 over all forecasters, chosen to minimise mean NMSE. Scored
  leave-one-case-out: fit on the 4 windows of one held-out case, score on the 4 of the other, both ways.

Predictions:
1. E beats guarded G (Stage 5: 0.2644) by at least 10%.
2. W, scored leave-one-case-out, beats E.

Adoption rule (for the blind unseen cases below f = 0.15 only, i.e. `a28_f0p05` and `a28_f0p1`): take the better
of E and W (W only if at least 10% better than E, since it is fitted on 4 windows). Adopt it if it is at least 10%
better than guarded G and its worst window is no worse than guarded G's. This supersedes Stage 6's rule only if it
passes. Applying W or anything with G' or L to the blind cases needs those models trained on all data (two more Kaggle runs).

### Stage 7 laptop forecasters and an exploratory a28 check (2026-12-17)

- On the 8 `lowfreq_a30` windows (challenge metric): A (phase-aligned replay of the a25 run, mean-shifted) 0.598;
  H (given frames' mean, constant) 1.173; for reference guarded G 0.264 (Stage 5). Forecasts in `results/stage7/stage7_local.preds.npz`.
- Calibration (`scripts/stage7_calib.py`, all 16 training runs, 176 windows): a replay's fit to frames 35-69 from frames 0-34
  ranks its 130-step error well (rank correlation 0.94), and every window with fit < 0.15 forecast at <= 0.148. But those
  windows come from only four lock-in runs (f0p2, f0p25); at f <= 0.1 the fit understates the forecast error
  (e.g. `a30_f0p05`: fit 0.26-1.37, forecast 0.52-1.15). So it is not a reliable gate at low frequency.
- **On the blind a28 cases' own given frames**, replay from the a25 run fits frames 35-69 at 0.072 (`f0p05`) and 0.104 (`f0p1`),
  replay from the a30 run at 0.513 and 1.119. At low frequency the alpha0 = 28 flow looks like the alpha0 = 25 one, i.e. on
  the a25 side of the bifurcation. Exploratory and outside the calibrated range, so it changes no rule; it is a finding to report.
- The laptop now has JAX and reproduces two submitted forecasts from `results/submission/model.pkl` to 1.4e-7 relative, in seconds.
- Launched ahead of the Stage 7 result so a winning mixture can be applied without waiting: full-data training of
  `galerkin_r30_dense` with seeds 2030-2034 (`ugp2-c22-driver-seeds`) and of `linear_r30_dense` (`ugp2-c22-driver-linear`).
  Their only use is `model.pkl` for the mixture; they change no rule. The scorer (`scripts/stage7_score.py`) reproduces the
  challenge metric exactly (replay A: 0.5975 both ways).

### Stage 6 outcome (2026-12-17): pooling does not help; not adopted

The job reproduced Stage 5 exactly (guarded 0.2644, plain 0.3134, adapted 0.3017; same guard firings) and, as expected
from the amendment, the `mixed` arm raised `IndexError`. Scored from the saved ensemble means (`scripts/stage7_score.py`,
which reproduces the job's numbers to fp16 rounding: plain 0.3135):

| Arm | Mean NMSE | Worst window |
| --- | --- | --- |
| plain | 0.3135 | 0.728 |
| adapted | 0.3017 | 0.616 |
| guarded | **0.2644** | 0.616 |
| mixed (plain + guarded) | 0.2713 | 0.583 |

1. `mixed` <= 0.251: **refuted** (0.2713, 3% worse than guarded).
2. Worst window no worse than guarded's: held (0.583 vs 0.616).

Rule not met; nothing changes. Averaging the unadapted seeds back in costs more on the good windows than it saves on
the worst one. Stage 7 (more seeds, a linear model) is still running.

### Stage 7 interim (2026-12-17): linear forecaster in, new seeds still running

`linear_r30_dense` on `lowfreq_a30`: plain 0.495, adapted 0.493, guarded 0.479, much worse than Galerkin (0.264 guarded).
Without G', E = 0.300 (worst window 0.497) and W leave-one-case-out = 0.347, neither better than guarded G on the mean.
No decision until `ugp2-c22-s7-seeds` finishes, since the rule was set on all the pre-registered forecasters.

## Stage 8: bifurcation memory (pre-registered 2026-12-17, before running)

Idea. Vortex shedding switches on through a Hopf bifurcation in angle of attack. When pitching sweeps the angle slowly
across it, the shedding amplitude cannot follow instantly (slow passage through a Hopf bifurcation), so the wake depends on
the angle some time ago. Our model is conditioned only on alpha(t) and alphadot(t), with no such delay.

Exploratory evidence (`scripts/probe_delay_law.py`, training data, not pre-registered):
- At f0p05 the shedding envelope correlates with alpha(t - tau) at r = 1.00 (a25, tau = 7.1) and 0.98 (a30, tau = 6.6),
  against -0.64 and -0.50 with alpha(t). At f0p1 the same simple measure shows no relation (r = 0.07).
- `envelope = c0 + c1 alpha_abs(t - tau)`, fitted on a25_f0p05 only and rescaled from the given frames, predicts the envelope
  of `a30_f0p05` with 37.6% error over the 4 windows, against 49.3% for the model's held-out forecasts and 48.9% for a constant.
- Caveats: two runs; this was the second form tried (the first, in angle relative to each run's mean, tied at 48.3%); and
  the held-out run was looked at, so the Stage 8 result on it is not a clean blind test.

**Config `galerkin_r30_mem_dense`:** identical to `galerkin_r30_dense` except two extra input features, alpha(t - 3.55) and
alpha(t - 7.1), computed exactly from (alpha, alphadot, f). No other change.

Predictions (guarded arm, seed ensemble):
1. `lowfreq_a30`: mean NMSE <= 0.238 (10% under 0.2644), worst window <= 0.616.
2. The gain is larger on `a30_f0p05` than on `a30_f0p1`, since the delay signal was seen only at f0p05.
3. `freq_interp` (no-harm check, outside low frequency): NMSE <= 0.0129 (1.5x the current 0.0086).

Adoption rule: if 1 holds, the blind unseen cases below f = 0.15 switch to this model (after training it on all data).
3 is reported and would block any wider use.

### Stage 7 outcome (2026-12-17): no mixture adopted

| Forecaster | Mean NMSE | Worst window |
| --- | --- | --- |
| G guarded (current, seeds 2025-29) | 0.2644 | 0.616 |
| G' guarded (same model, seeds 2030-34) | 0.2406 | 0.485 |
| L guarded (linear) | 0.479 | 0.744 |
| E, equal-weight average | 0.2649 | 0.455 |
| W, fitted, leave-one-case-out | 0.332 | 0.718 |

1. E beats guarded G by >= 10%: **refuted** (0.2649, level with it). 2. W beats E: **refuted** (0.332).
Rule not met; nothing changes. G' alone is 9% better than G with nothing changed but the seeds, so seed-to-seed variation on
this test is about as large as the 10% margins used in Stages 6-8. G' is not selected: that would be picking seeds on the test.

### Stage 8 amendment (2026-12-17, before any Stage 8 result was seen)

Because of the seed variation above, Stage 8's prediction 1 alone could pass by luck. The memory model is also run with seeds
2030-2034 (`ugp2-c22-s8-seeds`), and the adoption rule is tightened to: on `lowfreq_a30`, guarded, the memory model
(a) beats the current model at the same seeds in **both** seed sets, and (b) its mean over the two seed sets is <= 0.227
(10% under the current model's two-set mean, 0.2525).

## Stage 9: learned memory via attention (pre-registered 2026-12-17, before running)

Idea (suggested by Aryamann). The model forecasts from the last of the 70 given frames; the other 69 are used only for fine-tuning.
`galerkin_r30_att_dense` adds one small attention head over the 70 frames (POD state + kinematics, key size 4, plus a learned
bias per lag) that produces a 4-number context, appended to the kinematic inputs. Otherwise identical to `galerkin_r30_dense`.
During fine-tuning each sub-window may attend only to frames up to its own start. Training windows start at frame 69 or later.

Test: `lowfreq_a30`, guarded, seeds 2025-29 (`ugp2-c22-s9-att`) and 2030-34 (`ugp2-c22-s9-att-seeds`).

Predictions:
1. Beats the current model at the same seeds in both seed sets (0.2644 and 0.2406).
2. Two-seed-set mean <= 0.227.
My prior: below even odds for 2. There are only 14 training runs in this fold and attention overfits small data.

Adoption rule: same as amended Stage 8, i.e. 1 and 2 both. If Stage 8 and Stage 9 both pass, the lower two-set mean is used.
If it passes, the learned `att_lag` weights are inspected for a peak near the 7.1 delay (reported either way, not part of the rule).

### Stage 8, first result (2026-12-17): the no-harm check fails

`freq_interp`, `galerkin_r30_mem_dense`, seeds 2025-29, against `galerkin_r30_dense` (Stage 5):

| Arm | Current, mean / worst | With fixed memory, mean / worst |
| --- | --- | --- |
| plain | 0.234 / 0.424 | 0.413 / 0.836 |
| guarded | **0.0086** / 0.013 | 0.0213 / 0.062 |

Prediction 3 (<= 0.0129): **refuted**, 2.5x worse. A fixed 7.1 delay hurts outside low frequency, so this model cannot be a
general replacement, and it cannot pass confirmation rule 4 in `TECHNIQUES.md` (no worse on `freq_interp`), so it will not change
the submission. The two `lowfreq_a30` seed sets are still running and decide prediction 1, i.e. whether the memory helps where
the delay was actually measured.

## Stage 10: noise on the start state (pre-registered 18 Dec 2026, before running; designed by Claude, run by Antigravity)

`galerkin_r30_noise_dense`: identical to `galerkin_r30_dense` except that in training the initial POD state of every window gets fresh
Gaussian noise of RMS norm 0.05 (states are scaled to RMS norm 1). Fine-tuning and forecasting are unchanged.
Test: `lowfreq_a30`, guarded, seeds 2025-29 and 2030-34.
Predictions: (1) beats the current model at the same seeds in both sets (0.2644, 0.2406); (2) two-set mean <= 0.227.
Win = both. A win changes the submission only after the confirmation tests in TECHNIQUES.md rule 4.

### Stage 8, low-frequency result (2026-12-17, seeds 2025-29): no win

`lowfreq_a30`, guarded, against `galerkin_r30_dense` at the same seeds:

| | Mean | Worst window | f0p05 | f0p1 |
| --- | --- | --- | --- | --- |
| Current | **0.2644** | 0.616 | **0.219** | 0.310 |
| Fixed memory | 0.2704 | **0.529** | 0.349 | **0.192** |

Prediction 1 (mean <= 0.238): **refuted**, so the two-seed win rule cannot be met whatever seeds 2030-34 give.
Prediction 2 (larger gain at f0p05): **refuted**, the opposite happened: 38% better at f0p1 and 59% worse at f0p05, although the delay
was measured at f0p05. The delay law describes the shedding envelope at f0p05, but that is not why or where these features help the model.
The split is from one seed set and two runs, so it is a lead and not a finding.

### Outcomes of Stages 8, 9 and 10 on `lowfreq_a30`, both seed sets (2026-12-21)

Guarded arm, mean NMSE over the 8 windows (rule: win = beats 0.2644 and 0.2406 and two-set mean <= 0.227).

| Stage | Seeds 2025-29 | Seeds 2030-34 | Two-set mean | Result |
| --- | --- | --- | --- | --- |
| current (`galerkin_r30_dense`) | 0.2644 | 0.2406 | 0.2525 | |
| 8: fixed memory | 0.2704 | 0.2717 | 0.2711 | NO WIN |
| 9: attention | 1.6904 | 0.3869 | 1.0386 | NO WIN |
| 10: noise on start state | 0.3672 | 0.3579 | 0.3626 | NO WIN |

Stages 8-10 predictions 1 and 2 are all refuted.

- **Stage 8 reproducible split.** The fixed memory changes the two frequencies in opposite directions, and the pattern repeats on the second seed set:

  | | f0p05 | f0p1 |
  | --- | --- | --- |
  | current, seeds 25-29 / 30-34 | 0.219 / 0.203 | 0.310 / 0.278 |
  | memory, seeds 25-29 / 30-34 | 0.349 / 0.360 | 0.192 / 0.184 |

  So f0p1 is 38% / 34% better and f0p05 is 59% / 77% worse, i.e. this is not seed luck. It still cannot go in the submission (it is 2.5x
  worse on `freq_interp`, and only two runs sit behind each number), but it says that delayed-angle inputs carry real information at f0p1
  that the model does not otherwise use. Prediction 2 of Stage 8 (gain at f0p05) was the wrong way round.
- **Stage 9 attention is unstable.** Seeds 2025-29 contain at least one diverging seed (per-seed mean 8.99 +- 12.5, plain arm 2.21, worst window 14.8)
  and the guard does not fix it, since the adapted and guarded arms match. Seeds 2030-34 do not diverge but are worse than current (0.387).
  The learned `att_lag` weights were not inspected, since the rule failed.
- **Stage 10 noise hurts** on both sets (about +45%), at every arm. At f0p05 the plain arm improves (0.267 / 0.241 vs 0.190 for current seeds 25-29) but fine-tuning then
  worsens it, which is the opposite of the current model.

## Stage 11: slower horizon curriculum (pre-registered 2026-12-21, before running)

`galerkin_r30_curric_dense`: identical to `galerkin_r30_dense` except that the training horizon grows from 10 steps to full length
over the first 80% of epochs instead of the first 40%. Fine-tuning and forecasting are unchanged.
Test: `lowfreq_a30`, guarded, seeds 2025-29 (`ugp2-c22-s11-curric`) and 2030-34 (`ugp2-c22-s11-curric-seeds`).
Predictions: (1) beats the current model at the same seeds in both sets (0.2644, 0.2406); (2) two-set mean <= 0.227.
Win = both. A win changes the submission only after the confirmation tests in TECHNIQUES.md rule 4.
My prior is low: three of the last three ideas failed, and a gentler curriculum mostly helps long-horizon stability, which this test only weakly probes.

## Stage 12: a 10-seed ensemble (pre-registered 2026-12-21, before the confirmation runs)

Idea. The submission averages 5 trained models (seeds 2025-29). Averaging 10 (adding seeds 2030-34, already trained on all the data in
`results/submission/extra_models/seeds_2030-34/model.pkl`) reduces the variance from random initialisation. The challenge error is convex in the forecast, so the
10-model error cannot exceed the average of the two 5-model errors. This is a variance fix, not a new model: expect a few percent, not a step.

Exploratory result, seen before this rule was written (`scripts/ensemble10_check.py`, `lowfreq_a30`, guarded; reproduces 0.2644 and 0.2406 exactly):
5 seeds 2025-29 0.2644 (worst window 0.616); 5 seeds 2030-34 0.2406 (0.485); **10 seeds 0.2413 (worst 0.534)**. Because it was seen first,
this does not count as confirmation; it is the reason to test on folds it has not touched.

Confirmation runs (galerkin_r30_dense, guarded, forecasts saved): `freq_f0p4` with seeds 2025-29 and with seeds 2030-34
(`ugp2-c22-s12-f0p4-a`, `-b`), and `freq_extrap_f0p5` with seeds 2030-34 (`ugp2-c22-s12-extrap-b`). `freq_f0p4` is the fold held out
by no earlier stage; `freq_extrap_f0p5` is where one seed blew up before the guard.

Adopt the 10-seed ensemble for every model-sourced blind case if all hold:
1. `lowfreq_a30`: 10-seed <= 0.2644 and worst window <= 0.616 (held in the exploratory result above).
2. `freq_f0p4`: the 10-seed ensemble (average of the saved forecasts of `-a` and `-b`) <= 0.0074, the 5-seed number.
3. `freq_extrap_f0p5`, seeds 2030-34 alone: every value finite and mean <= 1.5 x 0.0253 = 0.038 (no new uncaught blow-up).
Applying it: concatenate the two parameter sets along the seed axis, rerun the driver's forecasting step from the saved weights,
validate the file, and keep the current file in `results/submission/previous/v3_5seed/`. If any item fails, nothing changes.

### Stage 12: 10-seed candidate built (2026-12-21, not adopted; waits for the confirmation runs)

`results/driver_10seed/ (removed in the 26 Dec cleanup)`: the two saved 5-seed parameter sets (identical POD basis, checked to 0.0) concatenated into one 10-seed model, run through the
driver with `--load-model` on the laptop (256 s). Format check passes; no non-finite values; in-sample check 0.0025 +- 0.0015.
Against the current file (`results/submission/`): the 8 replay series are bit-identical, the 32 periodic series differ by at most 7.6e-14 (rounding), and the 22 model
series differ by 1-6.5% of the fluctuation energy (largest: `a30_f0p6` 6.5%, `a28_f0p25` 5.2%).
Guard: fired on `a28_f0p05` 9 of 10 seeds (4 of 5 before), `a25_f0p6` 1, `a30_f0p6` 1; no seed non-finite after the guard.
The current file stays the submission candidate until the Stage 12 rule above is checked against `s12-f0p4-a`, `-b` and `s12-extrap-b`.

### Stage 11, seeds 2030-34 only (2026-12-21; seeds 2025-29 still running, so no verdict yet)

`galerkin_r30_curric_dense`, `lowfreq_a30`, guarded: **0.2232** against 0.2406 for the current model at the same seeds (7% better); worst window 0.469 vs 0.485;
f0p05 0.195 vs 0.203, f0p1 0.252 vs 0.278. Plain 0.314, adapted 0.242. Prediction 1 holds for this seed set.
The win rule also needs seeds 2025-29 below 0.2644 and the two-set mean <= 0.227, i.e. seeds 2025-29 <= 0.2308 given this number.
Seed noise alone moved the current model by 9% between sets, so 7% on one set is not evidence yet.

### Outcomes of Stage 11 (slower curriculum) and Stage 12 (10-seed ensemble), 2026-12-21

**Stage 11: NO WIN by the pre-registered rule, but the first idea to move the right way on both seed sets.**
`lowfreq_a30`, guarded: seeds 2025-29 **0.2537** (current 0.2644, 4% better), seeds 2030-34 **0.2232** (current 0.2406, 7% better); two-set mean 0.2384 against the
0.227 needed (the rule asked for a 10% gain, this is 5.6%). Worst windows 0.642 / 0.469 against 0.616 / 0.485. Plain arm 0.314 on seeds 2030-34, the adapted arm 0.242.
Prediction 1 (beats current on both sets) holds, prediction 2 (mean <= 0.227) fails. Not adopted, and rule 4 confirmation tests are not triggered.
The gain is smaller than the 9% seed-to-seed swing, so I cannot call it real from these two runs.

**Stage 12: NOT ADOPTED, condition 3 fails clearly.**
1. `lowfreq_a30` 10 seeds: 0.2413, worst window 0.534 (limits 0.2644 / 0.616). Holds.
2. `freq_f0p4`: 5-seed 0.0074 (seeds 2025-29) and 0.0079 (2030-34); **10 seeds 0.0067** (limit 0.0074), worst window 0.0091. Holds.
3. `freq_extrap_f0p5`, seeds 2030-34 alone: **mean 16.96, worst window 34.96** (limit 0.038). Fails. Seeds 2025-29 gave 0.0253 on this fold.
   All values are finite, so the finite-check passes; the fault is different: on `a30_f0p5` the guard fired on seeds 0 and 2 of 5, but the plain forecasts it falls back to also diverge
   (plain arm 17.0 across the ensemble; per-seed mean 78.7 +- 96.3). `a25_f0p5` is fine (0.03-0.08). So for some seed sets the model, not just the adaptation, blows up when the
   pitching frequency is above anything seen in training, and the guard cannot repair that.
The current submission is unchanged. Its blind `f0p6` forecasts come from a model whose training included f0p5, and the earlier size check on the actual forecasts
(0.87-1.22 times the given frames for f >= 0.1) found no blow-up, but this result shows the check matters and that those three cases carry real risk.

## Stage 13: curriculum on the other held-out folds (pre-registered 2026-12-21, before running)

Why. Stage 11 (`galerkin_r30_curric_dense`) missed its 10% bar on `lowfreq_a30` but was 4% and 7% better on both seed sets (0.2537 / 0.2232 against 0.2644 / 0.2406).
Stage 12 showed that `freq_extrap_f0p5` is where models fail badly (seeds 2030-34: mean 16.96 for the current model). The curriculum trains on short horizons for twice as long,
which might help stability. Four runs (guarded arm, forecasts saved, same settings as the current-model runs):

| Job | Fold | Seeds | Current-model number to compare with |
| --- | --- | --- | --- |
| `ugp2-c22-s13-f0p4` | `freq_f0p4` | 2025-29 | 0.0074 |
| `ugp2-c22-s13-interp` | `freq_interp` | 2025-29 | 0.0086 |
| `ugp2-c22-s13-extrap-a` | `freq_extrap_f0p5` | 2025-29 | 0.0253 |
| `ugp2-c22-s13-extrap-b` | `freq_extrap_f0p5` | 2030-34 | 16.96 |

Predictions. (1) `f0p4` and `interp` are no worse than the current model (<= 0.0074 and <= 0.0086). (2) `extrap-a` is finite with mean <= 0.038.
(3) `extrap-b` is finite with mean <= 0.038, i.e. the curriculum removes the blow-up. My prior for (3) is low (about one in four): the blow-up looks like a property of the seed
set and the frequency gap, not of the horizon schedule.

Decision. If (1), (2) and (3) all hold, the curriculum is adopted for the final run: train `galerkin_r30_curric_dense` on all the data on Kaggle (about 7 h), validate the file
as in Stage 5, and replace the submission only if it is no worse on the check against the training data and has no blow-up in the blind forecasts; the current file is
kept under `results/submission/previous/v3_5seed/`. If (3) fails but (1) and (2) hold, the curriculum is recorded as a possible small gain and nothing changes. If (1) or (2) fails, it is dropped.

### Stage 13 outcome (2026-12-22): curriculum dropped

`galerkin_r30_curric_dense`, guarded arm, 5 seeds, against the limits fixed beforehand:

| Fold | Result | Limit | Verdict |
| --- | --- | --- | --- |
| `freq_f0p4` | 0.0075 (worst 0.0108) | 0.0074 | miss by 0.0001 |
| `freq_interp` | 0.0085 (worst 0.0132) | 0.0086 | pass |
| `freq_extrap_f0p5`, seeds 2025-29 | 0.0264 (worst 0.0343) | 0.038 | pass |
| `freq_extrap_f0p5`, seeds 2030-34 | 14.80 (worst 36.41) | 0.038 | fail, same blow-up as before |

Rule: "if (1) or (2) fails, drop it". (1) misses its limit by a hair and (3) fails clearly, so the curriculum is not trained on all data and the submission is unchanged. The seeds 2030-34 blow-up on `a30_f0p5` is not cured by the curriculum (plain 18.0, guarded 14.8): it is a property of that seed set at that held-out frequency, not of the training schedule. Kept for the paper as a seed-sensitivity warning.

## Stage 14: phase-free spectral loss (technique #11; pre-registered 2026-12-22, before running)

Why. MSE punishes a forecast whose shedding is at the right frequency and strength but slightly out of phase about twice as
hard as one that is simply damped (toy check: phase shift of 1 rad on a unit oscillation, MSE 0.460; half amplitude, MSE 0.125).
So MSE training rewards damping, which is what the baselines and our low-frequency failures look like. The new term compares,
per POD mode, the temporal amplitude spectra |FFT_t| of forecast and truth over the trained horizon, normalised by the truth's
spectral energy. It ignores phase and punishes wrong frequency or amplitude (same toy: 0.021 for the shifted forecast, 0.250 for the damped one).

Change. `galerkin_r30_spec_dense` = `galerkin_r30_dense` + `spec=0.1` (loss = MSE + 0.1 energy match + 0.1 spectral match).
`spec=0` is static and skips the term: a tiny fit reproduces the old code bit-for-bit (checksum 17.931488 before and after).

Jobs. `ugp2-c22-s14-spec` (seeds 2025-29) and `ugp2-c22-s14-spec-seeds` (seeds 2030-34), `lowfreq_a30`, guarded arm.

Prediction. Win rule as in TECHNIQUES.md: A < 0.2644 and B < 0.2406 and (A+B)/2 <= 0.227. My prior for a win is about one in five;
three of the last four ideas failed and the energy-match term already does part of this job.
If it wins, it must also pass `freq_interp` <= 0.0086 and `freq_f0p4` <= 0.0074 before it can touch the submission.

### Stage 14 outcome (2026-12-22): passes the main test, the first idea to do so

`galerkin_r30_spec_dense`, `lowfreq_a30`, guarded arm:

| Seeds | Current | Spectral loss | Windows better |
| --- | --- | --- | --- |
| 2025-29 | 0.2644 | **0.1879** (-29%) | 8 / 8 |
| 2030-34 | 0.2406 | **0.2343** (-3%) | 5 / 8 (f0p1 4/4; f0p05 1/4, a30_f0p05@170 0.118 -> 0.378) |
| two-set mean | 0.2525 | **0.2111** | |

Win rule (A < 0.2644, B < 0.2406, mean <= 0.227) holds. Caveat: the gain is large on one seed set and small on the other, and
at f0p05 the second set is worse in 3 of 4 windows; the gain is concentrated at f0p1. Not yet confirmed (rule 4).

## Stage 15: confirm the spectral loss on the other held-out folds (pre-registered 2026-12-22, before running)

Jobs (copies of Stage 13 with the config swapped): `ugp2-c22-s15-f0p4`, `-interp`, `-extrap-a` (seeds 2025-29), `-extrap-b` (seeds 2030-34).

Rule, unchanged from TECHNIQUES.md and Stage 14: (1) `freq_f0p4` <= 0.0074 and `freq_interp` <= 0.0086, guarded arm;
(2) `extrap-a` finite and mean <= 0.038. (3) `extrap-b` is reported but cannot block adoption, because every model tried so
far blows up there (current 16.96, curriculum 14.80); it only blocks if it is worse than 16.96.
If (1) and (2) hold, the spectral loss is confirmed: train it on all data on Kaggle (driver pattern, new recipe), validate as in
Stage 5 (format check, in-sample check, no blow-up on the blind forecasts), and only then replace the submission, keeping the
current file under `results/submission/previous/v3_5seed/`. If (1) or (2) fails, record it and change nothing.
Prior: about even. The term is phase-free, so where the current model is already near-exact (f0p4, interp) it may add noise.

### Stage 15 outcome (2026-12-22): spectral loss not confirmed for general use; it does cure the blow-up

`galerkin_r30_spec_dense`, guarded arm:

| Fold | Spectral loss | Current | Limit | Verdict |
| --- | --- | --- | --- | --- |
| `freq_f0p4` | 0.0080 (worst 0.0158) | 0.0074 | 0.0074 | fail (+8%) |
| `freq_interp` | 0.0108 (worst 0.0173) | 0.0086 | 0.0086 | fail (+26%) |
| `freq_extrap_f0p5`, seeds 2025-29 | **0.0187** (worst 0.0299) | 0.0253 | 0.038 | pass, 26% better |
| `freq_extrap_f0p5`, seeds 2030-34 | **0.0224** (worst 0.0382) | 16.96 | not blocking | **no blow-up** |

By the rule, (1) fails, so the spectral loss does not replace the main model. Two findings for the paper:
- The phase-free term trades accuracy where the current model is already near-exact (medium frequencies, error < 0.01) for
  accuracy where it is not (low frequency, error ~0.25).
- It removes the seeds 2030-34 divergence at f0p5 that the guard, the curriculum and the 10-seed average could not
  (16.96 / 14.80 / 16.96 -> 0.0224). Penalising excess spectral amplitude appears to keep the ODE on the right attractor.

## Stage 16: spectral loss for unseen low-frequency cases only, on a fresh fold (pre-registered 2026-12-22, before running)

Why. The driver already supports a second model for unseen cases with f < 0.15 (`config_low` in recipe.json). In the blind test
that path is used by exactly two cases, a28_f0p05 and a28_f0p1, the two cases we have been trying to improve. Using the spectral
model only there sidesteps the medium-frequency cost in Stage 15. But its low-frequency evidence comes from `lowfreq_a30`, the test
every idea was screened on, so it needs a fold that no stage has used for selection.

Fresh fold `lowfreq_a25`: hold out a25_f0p05 and a25_f0p1, windows 100/130/170/230 (same as `lowfreq_a30`), guarded arm.
Jobs: `ugp2-c22-s16-base`, `-base-seeds` (current `galerkin_r30_dense`, seeds 2025-29 / 2030-34) and `-spec`, `-spec-seeds`
(`galerkin_r30_spec_dense`). The current model has no score on this fold yet, so it is run alongside at the same seeds.

Rule. Confirmed if the spectral model's guarded mean is below the current model's on `lowfreq_a25` at **both** seed sets.
Then: train `galerkin_r30_spec_dense` on all data as `config_low` (driver, new recipe; main model and every other case unchanged),
validate (format check, in-sample check, a28_f0p05 / a28_f0p1 forecast size vs given frames), and only then replace the
submission, keeping the current file under `results/submission/previous/v3_5seed/`. Otherwise record it and change nothing.
Prior: a little better than even. a25 sits below the 28-degree bifurcation and a30 above it, so a25 is a real test of transfer.

### Stage 16 outcome (2026-12-23): confirmed on the fresh fold

`lowfreq_a25`, guarded arm:

| Seeds | Current `galerkin_r30_dense` | Spectral `galerkin_r30_spec_dense` |
| --- | --- | --- |
| 2025-29 | 0.1001 (worst 0.147) | **0.0892** (worst 0.152), -11% |
| 2030-34 | 0.1006 (worst 0.153) | **0.0792** (worst 0.105), -21% |

The rule (spectral below current at both seed sets) holds. With `lowfreq_a30` (-29% / -3%) the spectral model is now better at
low frequency on two folds, either side of the 28-degree bifurcation, at both seed sets. Confirmed for use on unseen f < 0.15 only.

## Stage 17: submission v4, spectral model for the two unseen low-frequency blind cases (pre-registered 2026-12-23, before running)

Recipe `challenge_2_2/LPVGalerkin/recipe_v4.json` = `recipe.json` + `"config_low": "galerkin_r30_spec_dense"`.
In the blind test this changes only a28_f0p05 and a28_f0p1; every other case keeps its v3 source and forecast.
Run: Kaggle job `ugp2-c22-driver-v4`, driver with `--recipe recipe_v4.json --load-model results/submission/model.pkl` (the v3 main
model is reused; the driver now trains the missing low-frequency model on all data and saves both).

Adopt v4 only if all hold: (a) the format check passes and every value is finite; (b) the in-sample check is unchanged from v3
(mean 0.0025, std 0.0016), since the main model is the same; (c) the 29 other blind forecasts are identical to v3;
(d) for a28_f0p05 and a28_f0p1 the forecast fluctuation size against the 70 given frames is 0.8-1.25 times v3's own value for the same case
(v3: 1.57 and 1.14, so the limits are 1.26-1.96 and 0.91-1.43; measured with `scripts/check_low_swap.py`, size columns). *Amended 2026-12-23 05:50 by Aryamann, while the v4 job was still running and before
any v4 result was seen; the original wording, 0.8-1.25 times the given frames, would have rejected v3 itself at a28_f0p05 (see the note below).*
If they hold, v3 moves to `results/submission/previous/v3_5seed/` and v4 becomes `results/submission/`. Nothing is sent to the organisers.

Note on check (d), added 2026-12-23 05:40 by the scheduled run, before any v4 result was seen (rule unchanged; decision for Aryamann):
v3's own forecasts already fall outside 0.8-1.25 at f0p05. Fluctuation size against the 70 given frames (rms of each series minus its time mean),
measured on the current `results/submission/` file: a28_f0p05 **1.57**, a28_f0p1 1.14, a30_f0p05 1.65, a25_f0p05 1.38 (the Stage 5 measure gave 2.2 for a28_f0p05).
At f0p05 the 70 frames cover a third of a pitching cycle, so a correct forecast swings more than they do. As written, (d) would likely reject a28_f0p05
for any sound model. A version that keeps the "no blow-up, no collapse" intent: 0.8-1.25 times v3's own value for the same case. Aryamann chose this version; (d) above is amended.
Also checked: rerunning the driver on the laptop from `results/submission/model.pkl` reproduces v3 (periodic and replay series identical, model series within
3e-5 of their fluctuation energy, largest a28_f0p6; in-sample 0.0025, std 0.0016).

### Stage 17 outcome (2026-12-23): v4 built; check (d) fails as written, but the check was wrong for slow pitching

Kaggle `ugp2-c22-driver-v4` (commit c628305; first launch crashed at the data mount, fixed and relaunched). The spectral
low-frequency model trained on all data in 25,223 s. Outputs in `results/submission/previous/v4_spec_low/` (h5 gitignored).

| Check | Result |
| --- | --- |
| (a) format check, all finite | pass (driver's `validate_submission_h5`; no non-finite value in any of 65 datasets) |
| (b) in-sample check unchanged | pass (mean 0.0025, std 0.0016, identical to v3) |
| (c) the 29 other blind forecasts identical to v3 | pass (bit-identical; only a28/f0p05 and a28/f0p1 ux, uy differ) |
| (d) a28_f0p05 / a28_f0p1 forecast size 0.8-1.25x the given frames | **fail: 2.20 / 1.35** (v3: 2.21 / 1.34, also outside) |

Why (d) fails. The range came from the f0p6 blow-up check, where 70 frames span several pitch cycles. At f = 0.05 they span a
third of one cycle, so the next 130 frames swing much wider than the given ones even in the real flow. Measured on training
data (true frames, same windows): a25_f0p05 2.13-2.14, a25_f0p1 1.36, a30_f0p05 0.99-1.89, a30_f0p1 0.98-1.22; f0p2 and f0p4 about 1.0-1.08.
Our a28 forecasts (2.20 / 1.35) match the a25 truth, so there is no sign of blow-up, which is what (d) was meant to catch.
The rule as written still fails, so v4 is **not** swapped in automatically; the decision is left to the user.

Size of the change: v4 differs from v3 on these two cases by 0.008 and 0.003 of each forecast's own fluctuation energy (the guard
fell back to unadapted forecasts on 5/5 seeds at a28_f0p05 in v4, 4/5 in v3). Expected effect on the 31-case mean is small.

Decision (2026-12-23): the user chose to adopt v4. `results/submission/` now holds v4; v3 is in `results/submission/previous/v3_5seed/`.
The driver's default `recipe.json` is now the v4 recipe (`recipe_v3.json` keeps the old one), so the open-source driver reproduces v4.
Reproduction check: rerunning the driver on a Mac with the default (v4) recipe and `--load-model results/submission/model.pkl`
gives in-sample 0.0025 ± 0.0016 and a results file equal to the Kaggle one to floating-point precision (largest relative
difference 4.3e-5 at a28_f0p6, where adaptation amplifies rounding; every other case below 1e-11). Rule 6 holds.

## Stage 18: spectral loss + slow curriculum together (technique #16, first combination; pre-registered 2026-12-23, before running)

Why. Only two ideas have beaten the current model on both main-test seed sets: the spectral loss (#11, Stages 14-16, now the
low-frequency model of submission v4) and the slow horizon curriculum (#12, Stage 11, 4% / 7% better but short of the bar).
Per frequency on `lowfreq_a30` (guarded, seeds 2025-29 / 2030-34) they fix different things:

| | f0p05 | f0p1 |
| --- | --- | --- |
| plain MSE model (`galerkin_r30_dense`) | 0.219 / 0.203 | 0.310 / 0.278 |
| spectral (`galerkin_r30_spec_dense`, v4 low path) | 0.175 / **0.270** | **0.201 / 0.199** |
| slow curriculum (`galerkin_r30_curric_dense`) | **0.205 / 0.195** | 0.303 / 0.252 |

The spectral loss fixes f0p1 on both seed sets but is unstable at f0p05 (much worse on seeds 2030-34); the curriculum is the most
stable at f0p05. Hypothesis: training with both keeps the spectral f0p1 gain and the curriculum's f0p05 stability.
Risk: the slower ramp reaches the full 55-step horizon at epoch 240 instead of 120, so the spectral term sees full-length windows
for 60 epochs instead of 180, which may dilute it.

Change. `galerkin_r30_speccurric_dense` = `galerkin_r30_dense` + `spec=0.1` + `ramp=0.8` (both flags already exist; one new line
in `CONFIGS`, no other code change). Tiny local fit: runs, finite, and differs from each single-flag config.

Reference. Since v4 (Stage 17) the blind cases this model could serve (unseen, f < 0.15) use the spectral model, so the
comparison is against the spectral model, not the plain one. Same 10% margin as the old 0.227 bar (TECHNIQUES.md rule 3, amended today).

Jobs (guarded arm, forecasts saved, CPU, about 6.5 h each, launched together):

| Job | Fold | Seeds | Spectral model on the same fold and seeds |
| --- | --- | --- | --- |
| `ugp2-c22-s18-sc` | `lowfreq_a30` (main test) | 2025-29 | 0.1879 |
| `ugp2-c22-s18-sc-seeds` | `lowfreq_a30` (main test) | 2030-34 | 0.2343 |
| `ugp2-c22-s18-sc-a25` | `lowfreq_a25` (confirmation) | 2025-29 | 0.0892 |
| `ugp2-c22-s18-sc-a25-seeds` | `lowfreq_a25` (confirmation) | 2030-34 | 0.0792 |

Rule.
1. Main test win: A < 0.1879 and B < 0.2343 and (A + B) / 2 <= 0.190.
2. Confirmation, counted only if (1) holds: below 0.0892 and 0.0792 on `lowfreq_a25` at both seed sets. The confirmation jobs run
   alongside the main test only to save a day; they cannot rescue a main-test miss. `freq_interp` and `freq_f0p4` (rule 4) are not run,
   because the low-frequency model is never used there (it only serves unseen cases with f < 0.15), as in Stage 16.
3. If (1) and (2) hold: build v5 = `recipe.json` with `config_low` = `galerkin_r30_speccurric_dense`, trained on all data on Kaggle
   with the main model reused (Stage 17 pattern), checked with Stage 17's (a), (b), (c) and amended (d); v4 kept under
   `results/submission/previous/v4_spec_low/`. If (1) holds and (2) fails, or (1) fails, record it and change nothing.

Predictions. (P1) beats the spectral model on both main-test seed sets: about one in three. (P2) also meets the 10% bar: about one
in seven; my central guess is a two-set mean near 0.20 (f0p05 and f0p1 both near 0.20), about 5% better than spectral alone, which
would miss the bar. Per-frequency numbers will be reported either way.
Rule 6 check before launch: rerunning the driver on the Mac (default v4 recipe, `--load-model results/submission/model.pkl`) gives in-sample
0.0025 ± 0.0016 and a file equal to `results/submission/` (largest difference 4.3e-5 of the fluctuation energy at a28_f0p6, as in Stage 17;
a28_f0p05 and a28_f0p1 below 1e-11). The new config line does not touch any existing path.

### Stage 18 outcome (2026-12-24): no win; a small gain on 3 of 4 runs, short of the bar

`galerkin_r30_speccurric_dense`, guarded arm, against the spectral model (v4 low path) at the same fold and seeds. All four jobs ran commit 236db36.

| Fold, seeds | Spectral (v4) | Spectral + curriculum | Change | Windows better |
| --- | --- | --- | --- | --- |
| `lowfreq_a30`, 2025-29 (main) | 0.1879 (worst 0.354) | 0.1912 (worst 0.389) | +2% | 3 / 8 |
| `lowfreq_a30`, 2030-34 (main) | 0.2343 (worst 0.378) | **0.2127** (worst 0.358) | -9% | 8 / 8 |
| main-test two-set mean | 0.2111 | 0.2020 | -4% | bar 0.190 |
| `lowfreq_a25`, 2025-29 (confirmation) | 0.0892 | 0.0851 | -5% | 7 / 8 |
| `lowfreq_a25`, 2030-34 (confirmation) | 0.0792 | 0.0756 | -5% | 5 / 8 |

Rule (1) fails twice: seeds 2025-29 are not below 0.1879, and the two-set mean 0.2020 is above 0.190. The confirmation results
cannot rescue it (pre-registered), so nothing changes; submission v4 stays.
Predictions: P1 (beats spectral on both main-test sets) refuted, narrowly; P2 refuted. The central guess (mean near 0.20, about 5%
better) was right.

Per frequency on `lowfreq_a30` (guarded, seeds 2025-29 / 2030-34): f0p05 0.182 / 0.251 (spectral 0.175 / 0.270, curriculum alone
0.205 / 0.195); f0p1 0.201 / 0.174 (spectral 0.201 / 0.199). So the hypothesis is only half right: the combination keeps and slightly
extends the spectral f0p1 gain, but it does **not** inherit the curriculum's stability at f0p05 on seeds 2030-34 (0.251, not ~0.20).
Seed spread of the guarded arm fell on three of four runs (0.043 -> 0.026, 0.104 -> 0.091, 0.031 -> 0.023; 0.011 -> 0.013 on the fourth).

Reading. Across the four runs the combination is better on 23 of 32 windows, with an average change of about -4%, which is smaller
than the 9% seed-to-seed swing seen before. It is probably a small real improvement, not a step; under the rules it does not
change the submission. Kept as a candidate if a later technique is stacked on top of the spectral model: the base for that should
be this combination only if it is pre-registered as such.
Guard (main test, seeds fired of 5): seeds 2025-29 a30_f0p05 @170 4, @230 1; seeds 2030-34 a30_f0p05 @230 1. About as often as the spectral model
(3+1 and 1); no non-finite seed anywhere.

## Stage 19: reservoir computing (technique #6; pre-registered 2026-12-24, before running)

Why. Every model so far is the same kind: a small learned ODE on 30 POD modes, trained by gradient descent through long rollouts
(about 6.5 h per fold). Reservoir computing (an echo state network) is a different family that is known to be strong on small,
chaotic datasets: a large fixed random recurrent network is driven by the inputs, and only a linear read-out is fitted, in
closed form. Feeding the kinematics in as an extra input channel lets one reservoir follow a changing parameter, which is what
our low-frequency cases need (published "parameter-aware" reservoirs track and extrapolate a slowly varying parameter).
It also trains in minutes, so the answer comes the same day.

Model (`src/c22/esn.py`, config `esn_r30`). Same 30 POD modes and scaling as the current model. Input each step: the POD state
and the two kinematic features; 1000-node tanh reservoir with leak; read-out = ridge regression from [reservoir, input, 1] to
the change of the POD state, fitted with small noise on the fed-back state (so the read-out learns to pull back toward the
data). Forecast: read the 70-frame hindcast into the reservoir, then 130 steps in closed loop with the known future kinematics.
No per-case fine-tuning, so the plain, adapted and guarded arms are the same forecast; a seed whose forecast is non-finite
leaves the ensemble (logged). 5 seeds = 5 random reservoirs, averaged.

Settings are chosen without touching any held-out case: inside each fold's training set the low-frequency training cases
(f < 0.15; a25 for `lowfreq_a30`, a30 for `lowfreq_a25`) are set aside, the read-out is fitted on the other 12 cases, and the
setting with the lowest seed-ensemble error on those cases' windows (100/130/170/230) wins, over
spectral radius {0.5, 0.9, 1.1} x leak {0.2, 0.6, 1.0} x input scale {0.5, 1.5} x noise {0, 0.02} x ridge {1e-5, 1e-3, 1e-1}
(108 settings; any blow-up disqualifies a setting). Then it is refitted on all 14 training cases.
Local tiny check (5 medium-frequency cases, none in today's folds, 200-node reservoir): fits, forecasts finite, 0.4 s.

Job `ugp2-c22-s19-esn`: both folds, both seed sets, in one CPU job (expected well under an hour).

Rule (same as Stage 18; the reference is the v4 spectral model, guarded arm):
1. Main test win: `lowfreq_a30` seeds 2025-29 < 0.1879 and seeds 2030-34 < 0.2343, and their mean <= 0.190.
2. Confirmation, counted only if (1) holds: `lowfreq_a25` below 0.0892 and 0.0792.
3. If both hold: a v5 candidate with `config_low` = `esn_r30`, built as in Stage 17 (main model reused) and checked with (a)-(d);
   v4 kept under `results/submission/previous/v4_spec_low/`. Otherwise record and change nothing.

Prediction. A win is unlikely, about one in twelve: the current model has a physics-shaped structure (energy-conserving
advection, bounded dissipation) and per-case fine-tuning, and reservoirs tend to drift or lose amplitude in long closed loops when
the parameter leaves the training range. My central guess is 0.25-0.40 on the main test (worse than the spectral model), with
f0p05 worse than f0p1. A result near the spectral model would still be worth a follow-up: the "hybrid" reservoir of Pathak et al.
(2018), which feeds the physics-shaped model's own prediction into the reservoir.
Rule 6 check before launch: with the new code, the driver rebuilds v4 from `results/submission/model.pkl` (in-sample 0.0025 ± 0.0016;
largest difference 4.3e-5 at a28_f0p6, identical to Stage 17). Guard unit test passes.

### Stage 19 outcome (2026-12-24): reservoir computing does not work here; no win

`esn_r30`, job `ugp2-c22-s19-esn` (commit 141a65a, about 12 min per seed set). All arms identical as designed; no seed blew up.

| Fold, seeds | Spectral (v4) | Reservoir | Change | f0p05 / f0p1 |
| --- | --- | --- | --- | --- |
| `lowfreq_a30`, 2025-29 (main) | 0.1879 | 0.3440 (worst 0.463) | +83% | 0.337 / 0.351 |
| `lowfreq_a30`, 2030-34 (main) | 0.2343 | 0.3092 (worst 0.478) | +32% | 0.267 / 0.351 |
| `lowfreq_a25`, 2025-29 | 0.0892 | 0.1443 | +62% | 0.143 / 0.146 |
| `lowfreq_a25`, 2030-34 | 0.0792 | 0.1813 | +129% | 0.144 / 0.219 |

Rule (1) fails clearly (main-test mean 0.327 vs bar 0.190); nothing changes. The prediction (0.25-0.40, worse than spectral) held;
"f0p05 worse than f0p1" was wrong (f0p1 is the worse one). It is also worse than the plain MSE model (0.2644 / 0.2406).
Settings chosen on the inner cases: no teacher-forcing noise and the smallest ridge in all four fits, leak 0.2 in three, spectral
radius 0.5-0.9; inner error 0.34-0.48. Forecasts lose amplitude (final amplitude ratio 0.77-0.79 on `lowfreq_a30`) and phase
(final phase cosine 0.55-0.65 vs about 0.79 for spectral). The single-seed errors are large (0.43-0.55) with a large spread, so
averaging the 5 reservoirs does most of the work. Reading: with only 14 training runs, a fixed random reservoir plus a linear
read-out cannot learn the change of shedding with angle as well as the physics-shaped ODE fitted through long rollouts.
The hybrid version (Pathak et al. 2018) is not worth trying on this evidence: the reservoir would need to add to a model that is already much better than it.

## Regime analysis: lock-in, period doubling and the torus fit (2026-12-24, exploratory, no submission change)

Question. Where does the wake lock to the pitching, and does a model-free fit to the 70 given frames beat the trained model anywhere?

1. Lock-in map (training data, frames 200-799, top 10 POD modes of each case, share of spectral energy at harmonics of f_P):
   - a25: 100% at every f except f=0.5 (99.7%; the rest at f/2). No natural shedding below the bifurcation: the wake only follows the forcing.
   - a30: 100% at f=0.05, 0.2, 0.25, 0.3; only 54% at f=0.1, 33% at 0.35, 17% at 0.4, 8% at 0.5. The non-harmonic energy sits at f_s ~0.23 (natural shedding) at 0.1/0.35/0.4, and at exactly f/2 = 0.25 at f=0.5 (period doubling, 1:2 lock-in).
2. v4 held-out error on lowfreq_a30 (stage14 forecasts): 50-65% of error energy below f=0.18 (forced time scale), 25-35% in the shedding band 0.18-0.29. The free shedding mode is not the main error source.
3. Torus fit (harmonics of f_P plus a scanned second frequency, ridge, top 12 POD modes of the hindcast; scripts/regime/torus_fit.py), 11 windows per case:
   - a30_f0p5: 0.000 (fs = 0.250 = f/2) vs 0.96 for the f_P-only harmonic fit.
   - a30_f0p35: 0.118, a30_f0p4: 0.102 (fs ~0.23); the trained model's held-out errors on comparable folds are ~0.01, so no win.
   - a30_f0p1: 1.18 (fails; 0.7 pitch cycles in the hindcast).
4. Blind hindcasts, self-check with period n/f_P, n=1..4 (scripts/regime/subharmonic_check.py): clean period doubling only at a30_f0p5 (already replayed exactly by the analog source). The model-sourced a28 cases (f0p25 0.20, f0p45 0.048 at 2/f, f0p6 0.78) and a30_f0p6 (0.72) are not periodic at any n, consistent with slow transients near the Hopf point at alpha0 ~28 deg.

Verdict: no change to v4. Finding for the paper: a regime map (forced-only at 25 deg; 1:1, 1:2 and quasi-periodic regimes at 30 deg) that places each blind case, and shows that the cases left to the model are the ones with no exact periodic structure.

## Stage 20: the mean angle as a bifurcation parameter (pre-registered 2026-12-24, before running)

Why. The regime analysis (above) shows a Hopf bifurcation between 25 deg (no natural shedding) and 30 deg (natural
shedding at f_s ~0.23). The model sees only the instantaneous angle and rate, so it cannot tell a 25 deg flow from a
30 deg flow at the same instantaneous angle, and must guess across the bifurcation at 28 deg. The six a28 blind cases
are 6 of 31 test cases. A self-check on the blind inputs themselves (scripts/bifurcation_selfcheck.py: frames 0-39
given, frames 40-69 forecast with the plain arm, NMSE vs the training mean) gives, for v4's main model,
0.001-0.004 on seen conditions but 0.0275 mean over the seven a28 cases (a28_f0p25 0.108, a28_f0p6 0.040);
v4's low-frequency model: a28 mean 0.0253. Saved in results/stage20/selfcheck_v4_*.json.

Arm. `galerkin_r30_a0_dense` = galerkin_r30_dense plus one constant input (alpha0 - 27.5) / 2.5 (-1 at 25, +1 at 30,
+0.2 at 28). It enters the growth-rate term mu, the dissipation and the skew operator linearly, so the linear growth
rate of each POD mode varies linearly with alpha0 and the cubic term saturates it: the Hopf normal form, with the
crossing point learned. Seeds 2025-29 (default). Nothing else changes. Old models are unchanged (feature detected
from the trained weights: 3 inputs = alpha0).

Jobs (Kaggle, about 6-7 h each):
1. s20-low30: lowfreq_a30, guarded. Reference galerkin_r30_dense, same seeds: 0.2644.
2. s20-low25: lowfreq_a25, guarded. Reference: 0.1001.
3. s20-interp: freq_interp, guarded. Reference (rule 4): 0.0086.
4. s20-f0p4: freq_f0p4, guarded. Reference (rule 4): 0.0074.
5. s20-full: train on all training data, run the self-check, save the model.

Rule (all must hold to proceed):
- Safety: job 1 <= 0.2644, job 2 <= 0.1001, job 3 <= 0.0086, job 4 <= 0.0074, all finite.
- Benefit: job 5 a28 mean self-check <= 0.0248 (10% below 0.0275), and no single a28 case more than 25% above
  its v4-main value.
If both hold: confirm on seeds 2030-34 (full-data model, same self-check, same bar) before building v5, which would
use the alpha0 model for the model-sourced a28 cases (f0p25, f0p35, f0p45, f0p6) only. The low-frequency a28 cases
keep the spectral model unless a spectral+alpha0 model passes the same checks separately.
If only safety holds: record, no change. If safety fails: drop.
Caveat recorded now: no training data exist near 28 deg, so the self-check (30 steps, plain arm) is a proxy for the
130-step guarded forecast; the frequency folds test only that the input does no harm.
Prediction: about a one-in-four chance of passing both. The bifurcation is real, but with only two angles the model
can learn any interpolation, not necessarily the right one.
Rule 6 check (done after launch, on 24 Dec 22:10 IST, because it was not recorded before): with the Stage 20 code the driver
rebuilds v4 from `results/submission/model.pkl` (in-sample 0.0025 ± 0.0016; largest difference 3.3e-5 of the fluctuation energy at
a28_f0p6, as in Stages 17-19; every other case below 1e-11). Old models take the old path (2 inputs = no memory, no alpha0).

### Stage 20 outcome (2026-12-25): no win, dropped

| Check | galerkin_r30_a0_dense | Reference | Verdict |
| --- | --- | --- | --- |
| lowfreq_a30 (guarded) | 0.6934 | 0.2644 | fail |
| lowfreq_a25 (guarded) | 0.6765 | 0.1001 | fail |
| freq_interp | 0.0088 | 0.0086 | fail |
| freq_f0p4 | 0.0117 | 0.0074 | fail |
| a28 self-check mean | 0.0582 | 0.0275 (bar 0.0248) | fail; all 7 a28 cases >25% worse |

Seen conditions in the self-check are unchanged (e.g. a30_f0p25 0.0008 both), but every unseen condition got worse,
and a30_f0p6 blew up (13.4 vs 0.033). Reading: with an explicit alpha0 input and only two anchor angles, the model
learns separate dynamics per angle instead of sharing one across angles; the angle-blind model's sharing is what
lets it interpolate in frequency and across the bifurcation. Finding for the paper: an explicit bifurcation
parameter fitted on two sides of a Hopf point generalises worse than angle-blind shared dynamics. v4 unchanged.

## Stage 21: spectral model for unseen frequencies above the training range (registered 2026-12-25, before building v5)

Honest status: this rule is chosen after seeing its evidence, so it is weaker than a pre-registered win.
Evidence, from two independent sources:
1. Stage 15 (pre-registered there as the extrapolation fold, f0p5 held out): spectral 0.0187 vs 0.0253 on
   seeds 2025-29, and 0.0224 vs 16.96 (blow-up cured) on seeds 2030-34.
2. The 28-deg self-check on the blind inputs (Stage 20 screen): a28_f0p6 0.0345 vs 0.0403 (-14%),
   a30_f0p6 0.0258 vs 0.0329 (-22%). Same screen: seeds 2030-34 main model blows up at a30_f0p6 (18.6),
   so adding seeds there is ruled out.
Change: recipe_v5.json = recipe_v4.json + "high_f_above": 0.5, i.e. the spectral model (already trained, in
results/submission/model.pkl "low") also forecasts unseen cases with f > 0.5 that the recipe leaves to the model:
a28_f0p6 and a30_f0p6. Arm unchanged (guarded). Everything else must stay bit-identical.
Checks for v5 (as for v4): format check passes, no non-finite values, in-sample check unchanged, only the two
f0p6 model cases differ from v4, and their size ratio (forecast vs given frames) within 0.8-1.25
(fast pitching, several cycles in the hindcast, so this check applies here). Adoption is the user's call.
Pool screen recorded for completeness (a28 self-check mean): v4 main 0.0275, spectral 0.0253, seeds 2030-34
0.0297, main+seeds 0.0277, main+spectral 0.0257, all 15 seeds 0.0263; none reaches the 10% bar.

### Stage 21 outcome (2026-12-25): v5 built locally, all checks pass; adoption left to the user

Built on the Mac from results/submission/model.pkl with recipe_v5.json (173 s). Format check passed, no non-finite
values, in-sample check 0.0025 +- 0.0016 (unchanged). Against the local v4 rebuild, only a28/f0p6 and a30/f0p6
ux/uy differ; everything else bit-identical. Size ratios 0.974 (a28_f0p6) and 1.000 (a30_f0p6), inside 0.8-1.25.
The change is small: 0.2% and 0.4% of each forecast's fluctuation energy (the guard and per-case adaptation damp
the difference that the 30-step plain self-check shows). Files: results/submission/.

Decision (2026-12-25): the user asked for the overall best file; v5 adopted. v4 kept in results/submission/previous/v4_spec_low/; recipe.json is now recipe_v5.json.

## Stage 22: the spectral model trained on 100-step windows (technique #18; pre-registered 28 Dec 2026, before running; designed by Claude on 25 Dec, launched by Claude)

Why. The spectral loss (#11) is the only idea that has won the main test, and the regime analysis puts 50-65% of v4's held-out
error energy below f = 0.18, at the forced (pitching) time scale. But training uses 55-step windows (5.5 time units), so the spectral
term's frequency bins are 1/5.5 = 0.18 wide: the whole forced band of the low-frequency cases (f = 0.05, 0.1) falls in the first bin
with the mean, and the loss cannot see whether that response is right. A 55-step window also covers only 0.28 (f0p05) and 0.55 (f0p1)
of a pitching cycle, while the forecast is 130 steps. 100-step windows halve the bin width (0.10) and show 0.5-1 cycle of the forcing.

Change. `galerkin_r30_speclong_dense` = `galerkin_r30_spec_dense` (the v4/v5 low-frequency model) with 100-step training windows
instead of 55, and window stride 5 instead of 4 to stay under Kaggle's 12 h. One new config option, `horizon` (default 55, so every
existing config and the submission are unchanged). The horizon curriculum still ramps from 10 steps to the full window over the first
40% of epochs. Fine-tuning on the 70-frame hindcast and the 130-step forecast are unchanged.

Jobs (guarded arm, forecasts saved, CPU, about 8-9 h each, launched together):

| Job | Fold | Seeds | Spectral model on the same fold and seeds |
| --- | --- | --- | --- |
| `ugp2-c22-s22-sl` | `lowfreq_a30` (main test) | 2025-29 | 0.1879 |
| `ugp2-c22-s22-sl-seeds` | `lowfreq_a30` (main test) | 2030-34 | 0.2343 |
| `ugp2-c22-s22-sl-a25` | `lowfreq_a25` (confirmation) | 2025-29 | 0.0892 |
| `ugp2-c22-s22-sl-a25-seeds` | `lowfreq_a25` (confirmation) | 2030-34 | 0.0792 |

Rule (same as Stage 18; applied by scripts/stage22_score.py). A, B = main test at seeds 2025-29, 2030-34; C, D = confirmation.
1. Main test win: A < 0.1879 and B < 0.2343 and (A + B) / 2 <= 0.190.
2. Confirmation, counted only if (1) holds: C < 0.0892 and D < 0.0792. The confirmation jobs run alongside only to save a day;
   they cannot rescue a main-test miss.
3. If (1) and (2) hold: Claude builds a v6 candidate with `config_low` = `galerkin_r30_speclong_dense` (Stage 17 pattern, main
   model reused, checks (a)-(d)), v5 kept. Otherwise record and change nothing.

Predictions. (P1) beats the spectral model on both main-test seed sets: about one in three. (P2) also meets the 10% bar: about one
in six. Central guess: two-set mean about 0.20, any gain coming mostly at f0p05. Risks recorded now: stride 5 means about 25% fewer
optimiser steps; gradients through 100-step rollouts of a shedding flow are noisier; seeds 2030-34 at f0p05 were the spectral
model's unstable spot (0.270).
Rule 6 check before launch: a 2-epoch fit of the new config is finite, and the v5 low-frequency model in results/submission/model.pkl
still reproduces the submitted a28_f0p05 forecast (relative difference below 1e-5).

### Stage 22 outcome (28 Dec 2026): no win, dropped

Spectral model trained on 100-step windows (`galerkin_r30_speclong_dense`), scored by `scripts/stage22_score.py` against the rule fixed above.

| Test | Stage 22 | Spectral (55-step) | Rule needs |
| --- | --- | --- | --- |
| A: lowfreq_a30, seeds 2025-29 | 0.2799 | 0.1879 | below 0.1879 |
| B: lowfreq_a30, seeds 2030-34 | 0.3057 | 0.2343 | below 0.2343 |
| C: lowfreq_a25, seeds 2025-29 | 0.1067 | 0.0892 | below 0.0892 |
| D: lowfreq_a25, seeds 2030-34 | 0.0898 | 0.0792 | below 0.0792 |

Two-set mean 0.2928 against 0.2111. Verdict: NO WIN. Longer windows were worse on all four sets (49%, 30%, 20%, 13% higher error), not just noisy. The guess
that a longer window would let the spectral term resolve the slow band was wrong, or the extra rollout noise outweighs it. The submission (v5) is unchanged.

## Stage 23: a batch of the remaining techniques (pre-registered 29 Dec 2026, before running)

User asked (29 Dec) to try all remaining techniques and combine what works. Three pieces, one already finished.

**23a. Post-hoc calibration, technique #15-lite / #8-lite (finished, no training).** If the shedding phase is unpredictable, the MSE-optimal forecast
is a damped one, so I shrank the forecast fluctuation toward the mean of the 70 given frames, `pred' = m + exp(-h/tau)(pred - m)`, on the saved
guarded forecasts of the spectral model (`scripts/stage23_shrink.py`, four held-out sets: a30 and a25, two seed sets each). Result: **every damping makes it
worse, monotonically** (a30 seeds 2025-29: 0.1985 undamped, 0.2251 at tau=400, 0.8506 at tau=30; the other three sets behave the same). A constant
gain of 0.9 or 1.1 is also worse than 1.0 on three of four sets, and blending the forecast mean toward the given-frames mean is much worse (0.30 vs 0.20).
So the ensemble forecasts are already calibrated in amplitude and mean: the remaining error is not a bias that a post-hoc correction, a Gaussian-process
residual of mean or gain type (#8) or averaging over sampled futures (#15; the 5-seed average already does this) can remove. Closed.

**23b. Vorticity-aware POD basis, technique #4 combined with the spectral loss (#16).** The POD inner product is weighted by
`1 + c * (RMS fluctuation vorticity / its maximum)` with c = 2 (weights 1 to 3), so modes favour where the vortices live; code in
`baselines.vorticity_weight`, default off, enabled by `C22_POD_VORT_C`. Same config as the spectral model (`galerkin_r30_spec_dense`), seeds 2025-29 and 2030-34.
Cost to the metric, measured first on held-out a30 cases: reconstruction NMSE at r=30 rises from 0.00445 to 0.00577 (plain POD is optimal in the plain norm).
Prediction: about 1 in 15 that it wins; my expectation is no change within seed noise, because the truncation error is 40 times smaller than the forecast error.

**23c. Stronger spectral weight, technique #16 (tuning the winner).** `galerkin_r30_spec3_dense`: identical to the spectral model except `spec=0.3` instead of 0.1
(checked in code: the only differing key). Seeds 2025-29 and 2030-34. Prediction: about 1 in 6 that it wins; the spectral term is what cured the blow-up, and its
weight was never tuned. Risk: a weight too high lets the loss ignore phase so much that a30 f0p05 gets worse (it was the unstable case).

**Rule (same as Stages 18 and 22, written before any result).** Main test `lowfreq_a30`, guarded arm. Win = beats the spectral model at both seed sets
(A < 0.1879 and B < 0.2343) and two-set mean <= 0.190. Scored by `scripts/stage22_score.py <dir> stage23_vort` and `... stage23_spec3`. A win is then
confirmed on `lowfreq_a25` at both seed sets (spectral: 0.0892 and 0.0792) before a v6 is built; the submission v5 changes only after that and only with the
user's approval. Rule 6 check before launch: the four tests pass, the default (weight off) leaves `PODBasis` unchanged (weight is None), and a 2-epoch fit with
the weighted basis trains and forecasts finite values.

Jobs: `ugp2-c22-s23-vort`, `-vort-seeds`, `-spec3`, `-spec3-seeds` (about 8-9 h each).

### Stage 23b outcome (29 Dec 2026): vorticity-weighted POD, no win, dropped

| Seeds | Weighted POD + spectral | Spectral (plain POD) | Rule needs |
| --- | --- | --- | --- |
| 2025-29 (A) | 0.2596 | 0.1879 | below 0.1879 |
| 2030-34 (B) | 0.2295 | 0.2343 | below 0.2343 |

Two-set mean 0.2445 against 0.2111. Verdict: NO WIN. A is 38% worse and B only 2% better, within seed noise. As predicted, the basis is not the limiting factor.
The 25° confirmation was not run, as the main test failed.

### Stage 23c outcome (29 Dec 2026): spectral weight 0.3, better on both seed sets, but short of the bar

| Seeds | Weight 0.3 | Weight 0.1 (spectral) | Change |
| --- | --- | --- | --- |
| 2025-29 (A) | 0.1818 | 0.1879 | 3% better |
| 2030-34 (B) | 0.2088 | 0.2343 | 11% better |

Two-set mean 0.1953 against 0.2111 (7.5% better); the rule needed 0.190, so by the rule: NO WIN. It is the first stronger-spectral variant that beats the spectral model on
both seed sets, and the gain is larger on the set where the spectral model was unstable (a30 f0p05 on B: 0.211, was 0.270-0.378 in earlier runs). The bar is not moved.

## Stage 24: follow the trend, and check the 25° fold (pre-registered 29 Dec 2026, before running)

24a. `galerkin_r30_spec6_dense`: spectral weight 0.6, otherwise identical to the spectral model (checked in code: only `spec` differs). Seeds 2025-29 and 2030-34.
Prediction: about 1 in 4 that it passes the rule, since 0.1 to 0.3 helped and nothing says the trend stops at 0.3; but weights this high may start to
suppress the amplitude (watch the amplitude ratio).
24b. Weight 0.3 on `lowfreq_a25`, both seed sets. This is information only, for deciding if 0.3 is worth keeping if 0.6 fails. Reference: spectral 0.0892 and 0.0792.

Rule for 24a, unchanged from Stage 22: A < 0.1879 and B < 0.2343 and two-set mean <= 0.190. If it passes, confirm on `lowfreq_a25` before any v6, and ask the user before the submission changes.
For 24b: better than 0.0892 and 0.0792 means the 0.3 gain holds off the main test; worse means it does not. Jobs: `ugp2-c22-s24-spec6`, `-spec6-seeds`, `-spec3-a25`, `-spec3-a25-seeds`.

### Stage 24 outcome (29 Dec 2026): no win by the rule; both stronger weights beat the current model on average

**24a, weight 0.6 on the main test.**

| Seeds | Weight 0.6 | Weight 0.3 | Weight 0.1 (current) |
| --- | --- | --- | --- |
| 2025-29 (A) | 0.1949 | 0.1818 | 0.1879 |
| 2030-34 (B) | 0.1775 | 0.2088 | 0.2343 |
| two-set mean | 0.1862 | 0.1953 | 0.2111 |

Weight 0.6 misses the rule on A (0.1949 is 3.7% worse than 0.1879, and the rule needs both sets better), though its mean (0.1862, 12% better) passes the 0.190 bar. Verdict by the rule: NO WIN.
On B it is the best result of any stage (24% better, and a30 f0p05 is 0.166, no longer the unstable case).

**24b, weight 0.3 on the 25° fold.** 0.0877 (spectral 0.0892) and 0.0756 (0.0792): 1.7% and 4.5% better. So weight 0.3 is better than the current spectral model on all four
held-out sets it was run on (two main, two 25°), by 3%, 11%, 2% and 5%. The gains are small, they are consistent in sign, and the mean fell 2.5 points short of the 10% bar.

Conclusion. The rule, written before the runs, says none of these is a win and v5 stays as submitted. The pattern is nonetheless clear: the spectral weight was
under-tuned at 0.1, and 0.3-0.6 is better on average. Spectral weight 0.3 would be a v6 candidate for the four low-frequency/high-frequency cases that use the low model
(a28 f0p05, f0p1, f0p6 and a30 f0p6), but that is a decision for the user because it relaxes the pre-registered bar. Not adopted.

## Submission v6 candidate: spectral weight 0.3 for the low model (pre-registered 29 Dec 2026, before the job runs)

Decision. The user chose to build it after Stage 24 (weight 0.3 beat the weight-0.1 model on all four held-out sets: 3%, 11%, 2%, 5%; mean 7.5% on the main test,
short of the pre-registered 10% bar). This is a deliberate, recorded relaxation of the bar by the user, not a pre-registered win.
Recipe `recipe_v6.json` = v5 with `config_low = galerkin_r30_spec3_dense`. The main model is reused from `results/submission/model.pkl`; only the low model is retrained on all 31 training
cases (the driver does this when the saved low model's config differs). Cases that use the low model: a28_f0p05, a28_f0p1, a28_f0p6, a30_f0p6. Job: `ugp2-c22-driver-v6`.

Checks, all of which must pass for v6 to replace v5 (v5 is kept as backup either way):
(a) the driver's format check passes, with no non-finite value;
(b) in-sample check 0.0025 +- 0.0016 unchanged (it uses the main model only);
(c) the other 27 cases are identical to v5 (largest difference at most 1e-4 of the fluctuation energy, i.e. Mac-versus-Kaggle rounding; only the four low-model cases may differ);
(d) for the four changed cases the forecast size (fluctuation amplitude relative to the given frames) stays within 10% of v5's, and the 28-degree self-check of the new low model
(`scripts/bifurcation_selfcheck.py`, a28 mean) is at most 0.0278 (10% above the v4 low model's 0.0253).
Prediction: passes; the forecasts change by a few tenths of a percent of the fluctuation energy, as v5's did, since the safety guard absorbs most of a model change.


### Submission v6: outcome (30 Dec 2026)
All four checks passed. (a) format and finite values; (b) in-sample NMSE 0.0025 ± 0.0016, unchanged; (c) the 27 other cases differ from v5 by at most 1e-12 of fluctuation energy; (d) the four changed cases differ by 0.37% (a28_f0p05), 0.36% (a28_f0p1), 0.17% (a28_f0p6) and 0.85% (a30_f0p6), forecast size moves by at most 0.01 of the given-frame size; self-check a28 mean 0.0244 against the 0.0278 limit. v6 adopted; v5 kept in `results/submission/previous/v5_spec01_low/`. The prediction (changes of a few tenths of a percent) held.

## Stage 25a: pooling the spectral-weight models (31 Dec 2026, post-hoc, no training)
Idea: the models trained with spectral weight 0.1, 0.3 and 0.6 make different errors, so their 5-seed ensemble forecasts averaged together (a 15-model ensemble) may beat each alone. Uses saved guarded forecasts on `lowfreq_a30` (both seed sets; weight 0.1 from Stage 14, 0.3 from Stage 23, 0.6 from Stage 24) and on `lowfreq_a25` (weights 0.1 and 0.3 only).
Prediction: the pooled forecast beats the best single weight on both seed sets, by about 3-8%. Pass rule: pooled error is below the weight-0.3 error (0.1818 / 0.2088) on both sets and the two-set mean is at most 0.1862 (the weight-0.6 mean). If it passes, it is only a candidate: it must also pass the 25 degree fold and the four v6 checks before it can replace v6.

### Stage 25a outcome (31 Dec 2026)
Stored-ensemble scores (this scorer reads the saved forecasts; its totals run about 5% above the stage totals, so only compare within the table). Main test, set A / set B: weight 0.1 0.1985 / 0.2469; weight 0.3 0.1922 / 0.2200; weight 0.6 0.2067 / 0.1871; **pooled 0.1892 / 0.2043**. 25 degree fold, set A / set B: weight 0.1 0.0938 / 0.0836; weight 0.3 0.0923 / 0.0798; **pooled (0.1 and 0.3 only) 0.0813 / 0.0745**.
Against v6's weight 0.3: -1.6% and -7.1% on the main test, -12% and -7% on the 25 degree fold. Against v5's weight 0.1: -4.7%, -17%, -13%, -11%. On the main test the pooled two-set mean (0.1968) equals the weight-0.6 mean (0.1969) and the pool is never the worst arm. The pass rule was met (below weight 0.3 on both sets), with the mean bar met only as a tie, so this is a candidate, not a clear win. Needs a weight-0.6 low model trained on all data (about 7 h on Kaggle) and the four v6-style checks before it can become v7.

## Stage 25b: low-model pool (31 Dec 2026)
Build the weight-0.6 low model on all training data (Kaggle job `ugp2-c22-driver-spec6`, about 7 h; training-only helper recipe `recipe_train_spec6.json`). With the existing weight-0.1 (v5 backup) and weight-0.3 (v6) low models, the three form a pool whose forecasts are averaged for the four low-model cases (candidate v7, recipe `config_low_pool`). Pass rules, set before the pool file exists: the four v6 checks (a)-(d) with v6 as the reference file, and the pooled self-check on the 28 degree blind inputs no worse than v6's 0.0244 by more than 10% (<= 0.0268). Prediction: passes; changes from v6 are under 1% of fluctuation energy per case.

Stage 25b procedure (fixed before any result): when `ugp2-c22-driver-spec6` finishes, `scripts/build_pool_model.py` builds `results/candidates/v7_model.pkl` (pool of weights 0.1, 0.3, 0.6; main model unchanged); the Kaggle job `ugp2-c22-driver-v7` runs the driver with `recipe_v7.json` on it and writes the candidate file. Checks (a)-(d) use `scripts/check_low_swap.py` against the v6 file, and the pooled self-check is `scripts/bifurcation_selfcheck.py --part low_pool` (limit 0.0268 on the a28 mean). The member models' own self-checks are also recorded for the paper.

## Stage 26: does the physics structure matter? (pre-registered 31 Dec 2026, before any run)

Question (from Prof. Ranjan: how is our physics-structured neural ODE different from a physics-informed one): our model is
`dz/dt = J(phi) z - L(phi) L(phi)^T z + mu(phi) z + f(phi) + N(z) z - gamma |z|^2 z`, where J and the quadratic factors are skew-symmetric,
so neither the linear rotation nor the quadratic advection can change the energy |z|^2 (verified on the five trained submission seeds: |z.N(z)z| / (|z||N(z)z|) <= 1.7e-16),
L L^T only removes energy, and the cubic term bounds it. A physics-informed neural ODE instead keeps a free network and adds an equation
residual to the loss. We have no equation residual for the 2-D Navier-Stokes in POD coordinates with the moving body, so the fair test is the
one below: same data, POD basis, inputs, RK4 integrator, loss, optimiser, epochs and adaptation, with the structure removed.

Arms (all at stride 15 and 120 epochs, the Stage 3 setting, so all three fit one job):
- `galerkin_r30`: the structured model (11,161 parameters per seed).
- `free_r30`: the same polynomial equation with every constraint removed: full matrices in place of J - L L^T + mu and of the skew quadratic factors, no cubic term (8,370 parameters). It starts from exactly the structured model's initial vector field (unit test: difference 3e-8), so only the constraints differ.
- `mlp_r30`: a black-box neural ODE, dz/dt = MLP(z, phi), two tanh layers of 80 (11,550 parameters).

Folds: near_resonance_f0p25 and freq_interp (inside the training frequency range); freq_extrap_f0p5 and lowfreq_a30 (outside it). Two seed sets
(2025-29 and 2030-34), so four Kaggle jobs: `ugp2-c22-s26-{in,out}-{a,b}`. Arms reported: plain, adapted, guarded (seed-ensemble NMSE) and the number of non-finite seeds.

Predictions: inside the range, the controls are within a factor of 2 of the structured model. Outside it, both controls are at least 1.5 times worse
in the plain arm, or diverge (non-finite or NMSE > 10) on at least one of the ten seeds per fold, while the structured model has no non-finite seed.

Claim rule: "the structure is what makes the model generalise" is written in the paper and to Prof. Ranjan only if the structured model's plain
ensemble NMSE beats both controls on both outside-range folds at both seed sets (8 of 8 comparisons). Otherwise we report the numbers as they
are and say the structure is not shown to be the cause. No submission change follows from this stage.

### Stage 25b outcome (31 Dec 2026): v7 candidate passes every check
`ugp2-c22-driver-v7` (commit 59b4d38). (a) format check passes, all values finite. (b) in-sample NMSE 0.0025 ± 0.0016, unchanged.
(c) the 27 other cases are identical to v6 (change exactly 0). (d) the four low-model cases change by 0.12% (a28_f0p05), 0.06% (a28_f0p1),
0.04% (a28_f0p6) and 0.30% (a30_f0p6) of their fluctuation energy; forecast size moves by at most 0.01; pooled 28-degree self-check
a28 mean 0.0240 (limit 0.0268; v6 0.0244; the weight-0.6 member alone 0.0250). Prediction (changes under 1%) held.
Evidence for adoption: Stage 25a (pool better than weight 0.3 on all four held-out tests, -2% to -12%; on the main test a tie with weight 0.6
on the two-set mean). Not adopted yet: a submission change needs the user's decision. If adopted, v6 is kept in results/submission/previous/.

v7 adopted (31 Dec 2026) on the user's instruction to use the best option. v6 kept in `results/submission/previous/v6_spec3_low/`; `recipe.json` = `recipe_v7.json`.

## Stage 26 first run: controls crashed, rerun (31 Dec 2026)
All four jobs finished, but both controls (free_r30, mlp_r30) crashed after training, in every fold and seed set:
`pipeline.forecast` read the model's input count from `params["mu_W"]`, which only the structured model has.
The structured model's results are valid and are kept. The scorer's first version counted the missing control
results as structured wins and printed "CLAIM HOLDS"; that verdict is void. The scorer now marks a crashed run as
"not evaluable" (a control that runs and diverges still counts as a loss for the control, as pre-registered).

Fix: `pipeline.n_phi_of(params)` reads the input count from any model type; `tests/test_controls.py` now runs the
real forecast path (plain and guarded) on both controls and gates the jobs. Rerun: jobs `ugp2-c22-s26r-{in,out}-{a,b}`,
controls only (`STAGE3_CONFIGS=free_r30,mlp_r30`), same splits, seeds, arms, epochs and data; outputs
`stage26r_*.json`, merged with the structured results by `scripts/stage26_score.py`.
The claim rule and the predictions above are unchanged.

## Stage 26 outcome (31 Dec 2026): claim not shown, 4/8
Plain forecasts, NMSE (seed set A / B). PSNODE = galerkin_r30; free = unconstrained polynomial; mlp = black-box neural ODE.

| fold | PSNODE | free | mlp |
| --- | --- | --- | --- |
| near_resonance_f0p25 (in) | 0.1264 / 0.1504 | every seed diverged | 0.5622 / 0.6162 |
| freq_interp (in) | 0.3423 / 0.3604 | every seed diverged | 0.2683 / 0.1712 |
| freq_extrap_f0p5 (out) | 0.2214 / 0.1986 | every seed diverged | 0.2064 / 0.1980 |
| lowfreq_a30 (out) | 0.5770 / 0.6426 | every seed diverged | 0.4844 / 0.5974 |

Guarded arm (adapted with fall-back), out of range: f0p5 PSNODE 0.0350 / 0.0309 vs mlp 0.0171 / 0.0172; lowfreq_a30
PSNODE 0.4357 / 0.4848 vs mlp 0.6578 / 0.7494.

Rule: PSNODE beats free 4/4 (free diverges) and loses to mlp 4/4 -> 4/8, **claim not shown**. Predictions: "controls within 2x in
range" failed (free diverged; mlp 4.1-4.5x worse near resonance, better on interpolation); "outside, >=1.5x worse or divergent"
held for free and failed for mlp. Conclusion: the constraints are necessary for the polynomial model to be stable; they are not
shown to be what makes the model generalise, since a same-size tanh-bounded black-box ODE is about as accurate. Lead (not
pre-registered, no submission change): the mlp's adapted forecasts halve the f = 0.5 error, while PSNODE is better on slow pitching.
