# Challenge 2.2: main findings (draft for the paper, 2026-12-17)

All numbers are seed-ensemble NMSE (the challenge's per-step metric, lower is better) on parts of the **training** data
held out from training. The blind test scores arrive on 1 March 2027. Every claim below was pre-registered in
[`EXPERIMENTS.md`](./EXPERIMENTS.md) unless marked otherwise.

## 1. Half of the benchmark is solvable without learning, and 70 frames are enough to tell which half

When the wake locks to the pitching, continuing the 70 given frames at the pitching period (`src/c22/periodic.py`, no
training) is almost exact. A self-check uses only the given frames: forecast their last period from the earlier ones.

- On validation, 27 of 36 windows pass the self-check (`<= 0.01`), and their worst forecast NMSE is 0.0015.
  Near resonance the error is about 3e-6, against 0.0047 for our best neural model and 0.66-2.1 for POD-LSTM and DMDc.
- 16 of the 31 blind cases pass, so roughly half the test needs no model at all.
- A public competing plan argues that 70 frames cannot reveal lock-in. They can: the self-check decided it on 27 of 36 windows without a single false pass.

Why it matters: averages over all cases mix a trivial regime with a hard one. We suggest that the benchmark report the
two separately. (The rule to use this in the submission was chosen after seeing validation results; see Stage 3.)

## 2. Test-time adaptation works out of range, but needs a guard

The model is a parameter-varying port-Hamiltonian Galerkin ODE on 30 POD modes, conditioned on the pitching
kinematics. The quadratic term conserves energy exactly, and a cubic Stuart-Landau term bounds it.

- Fine-tuning all weights on each case's 70 frames cuts held-out-regime error about 10x (0.23 to 0.020 for `galerkin_r30`).
- With denser training windows it improves further (leave-regime-out average 0.013; a fresh `f0p4` fold, held out only after the
  method was fixed, 0.0074 against 0.031), but one adapted seed in 30 blew up beyond the training frequency range.
- A parameter-free guard falls back to the unadapted seed when the forecast outgrows the given frames by 1.5x, or is not finite.
  It caught the blow-up and fired on none of the other 119 forecasts in the leave-regime-out and `f0p4` tests.
- Cheaper adaptation (only biases, or only a time rate) fits the 70 frames up to 55x better yet forecasts worse.
  Fitting the hindcast is not the same as learning the dynamics (Stage 4, a refuted prediction).

## 3. A predictability limit at low pitching frequency

At f <= 0.1 the 70 frames cover under one pitching cycle, and three diagnostics show the forecast is hard for a reason:

- The flow is not periodic. The frame one period earlier misses by 1.5-1.9x the fluctuation energy.
- The flow is not a function of the instantaneous angle and rate. A nearest-kinematics lookup scores 2-3.
- The model's remaining error is phase drift, with end-of-horizon phase cosines of 0.35-0.91. Even an oracle rescaling recovers only about 10%.

So the blind `a28_f0p05` and `a28_f0p1` are limited by missing information (no training run at alpha0 = 28, which sits at the
bifurcation), not only by the model. Averaging over phase does not help: pooling adapted and unadapted forecasts scored 0.271
against 0.264 (Stage 6), and a mixture of seven forecasters (more seeds, a linear model, replay) did no better (Stage 7).
Seed-to-seed variation alone moves this test by about 9%, so no single-run gain under 10% means anything here.

## 4. Memory of the bifurcation: real in the flow, hard to use in a forecaster

Shedding strength follows the pitch angle about 7 time units late at f = 0.05 (correlation 1.00 and 0.98 on the two angles, against -0.64 and -0.50
with the current angle). A law fitted on one angle predicts the shedding strength at the other with 38% error, against 49% for the neural model.
Giving the model the delayed angle as input (Stage 8) then helps in a reproducible but unexpected way:

| Slow-pitching test, guarded | f = 0.05 | f = 0.1 |
| --- | --- | --- |
| current model, two seed sets | 0.219 / 0.203 | 0.310 / 0.278 |
| with delayed-angle inputs | 0.349 / 0.360 | 0.192 / 0.184 |

so 34-38% better at f = 0.1, 59-77% worse at f = 0.05, and 2.5x worse at medium frequency. The memory carries information the model does not
otherwise use, but a fixed delay is wrong for most conditions. An attention head that should learn the delay instead (Stage 9) was unstable, with
a diverging seed in one of two seed sets. Open question for the paper: how the delay should scale with the pitching frequency.

## 5. Things that did not work (each pre-registered, each worth one paragraph)

| Idea | Result on the slow-pitching test (current 0.2644 / 0.2406) |
| --- | --- |
| Adapt only a few numbers per case (Stage 4) | 2-4x worse than adapting all weights |
| Pool unadapted and adapted seeds (Stage 6) | 0.271, no gain |
| Mixture of forecasters, equal or fitted weights (Stage 7) | 0.265 and 0.332, no gain |
| Fixed delayed-angle inputs (Stage 8) | 0.270 / 0.272, reproducible split above |
| Attention over the 70 given frames (Stage 9) | 1.69 / 0.387, unstable |
| Noise on the start state in training (Stage 10) | 0.367 / 0.358, about 45% worse |

## 6. The guard cannot repair a model that diverges on its own

Held out `a30_f0p5` and ask for a frequency above any in training (`freq_extrap_f0p5`): seeds 2025-29 give 0.0253, seeds 2030-34 give a mean of 16.96 with a worst
window of 34.96. The adaptation guard fired on 2 of 5 seeds, but the unadapted forecasts it falls back to diverge as well. Which seeds survive depends on the seed set, so
the same method can look fine or fail on identical data. For the paper: report results over several seed sets, and treat extrapolation in the pitching frequency as an open problem.

## 7. What the structure buys (Stage 26, 31 Dec 2026)
With the same data, integrator, loss and training, removing the energy constraints (same polynomial form, full matrices, no cubic
term) made every seed diverge on all four held-out folds. A black-box neural ODE of the same size, bounded by tanh layers, was stable
and about as accurate: better on 4/4 out-of-range plain comparisons (by 0.3-16%), 4x worse near resonance. So structure is necessary
for this model class and gives an interpretable energy budget, but the data do not support "structure is why it generalises".

## Status

- Submission candidate: `results/submission/Challenge2_2_test_LPVGalerkin.h5`, v4 (16 periodic, 4 replay, 11 model; the two unseen slow cases use the spectral-loss model).
  It passes the format check and has not been sent; the code is in the organisers' driver + utilities layout.
- Results due 1 February 2027; paper deadline 1 June 2027 (AIAA Journal virtual collection).


## Regime map (24 Dec 2026)

Below the bifurcation (alpha0 = 25 deg) the wake is fully locked to the pitching at every training frequency. At 30 deg a natural shedding mode at f_s ~0.23 appears: it locks 1:1 for f = 0.2-0.3, locks 1:2 (period doubling) at f = 0.5, and coexists quasi-periodically at f = 0.1, 0.35 and 0.4 (harmonic energy share 54%, 33%, 17%). A fit allowing period n/f_P forecasts the period-doubled case exactly from the 70 given frames, where the standard f_P harmonic fit fails (NMSE 0.000 vs 0.96). None of the blind cases left to the learned model shows such structure, which places them in the transient regime near the Hopf point. Details: EXPERIMENTS.md, 'Regime analysis'.

Stage 20 (25 Dec): giving the model the mean angle as an explicit bifurcation parameter made every unseen condition worse (a28 self-check 0.058 vs 0.028; one blow-up at a30_f0p6), while seen conditions were unchanged. With two anchor angles the explicit parameter lets the model split its dynamics by angle; the angle-blind model shares one dynamics across the bifurcation, and that sharing is what generalises.

Submission v5 (25 Dec): the spectral-loss model also forecasts the two unseen f = 0.6 cases left to the model (a28_f0p6, a30_f0p6); evidence: Stage 15 extrapolation fold on both seed sets and the 28-deg self-check on the blind inputs. Change to those forecasts: 0.2-0.4% of their fluctuation energy.

Submission v6 (30 Dec): the four cases handled by the low model use a spectral-loss weight of 0.3 instead of 0.1. Evidence: weight 0.3 beat weight 0.1 on all four held-out sets (3%, 11%, 2%, 5%) but missed the pre-registered 10% bar, so adoption was the user's decision. Checks all passed: format and finite values; in-sample 0.0025 ± 0.0016; the other 27 cases unchanged (at most 1e-12 of fluctuation energy); the four changed forecasts differ from v5 by 0.2-0.9% of fluctuation energy and keep their size within 0.01 of v5's; 28-degree self-check a28 mean 0.0244 (v4 low model 0.0253, limit 0.0278).

Submission v7 (31 Dec): the four low-model cases use the average of three low models (spectral weights 0.1, 0.3, 0.6). Evidence: Stage 25a, the average beat weight 0.3 on all four held-out tests (-2%, -7%, -12%, -7%) and tied weight 0.6 on the main-test mean. Checks: format, in-sample 0.0025 ± 0.0016, the 27 other cases identical to v6, changes 0.04-0.30% of fluctuation energy, pooled 28-degree self-check 0.0240 (v6 0.0244). Adopted on the user's instruction to use the best option.
