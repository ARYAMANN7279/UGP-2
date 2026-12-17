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
bifurcation), not only by the model. Stage 6 tests whether averaging over phase helps (result pending).

## Status

- Submission candidate: `results/driver/Challenge2_2_test_LPVGalerkin.h5` (16 periodic, 4 replay, 11 model).
  It passes the format check and has not been sent; the code is in the organisers' driver + utilities layout.
- Results due 1 February 2027; paper deadline 1 June 2027 (AIAA Journal virtual collection).
