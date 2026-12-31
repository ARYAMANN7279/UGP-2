# Technique queue: one new idea a day

Goal: find what actually improves the Challenge 2.2 forecasts, one technique (or combination) at a time, until 25 January 2027.
The last week before the 1 February deadline is kept for the submission itself.

## Rules for every experiment

1. Write the prediction and the pass rule in `EXPERIMENTS.md` and commit **before** the run.
2. Main test: `lowfreq_a30`, guarded arm, **two seed sets** (2025-29 and 2030-34). Current model: 0.2644 and 0.2406, mean 0.2525.
   *Since submission v4 (23 Dec), the cases this test stands for use the spectral model: 0.1879 and 0.2343, mean 0.2111. That is the reference from Stage 18 on.*
3. **Win** = beats the current model at the same seeds in both sets, and two-set mean <= 0.227.
   *From Stage 18 on (amended 23 Dec, before any Stage 18 result): beats the spectral model at both seed sets and two-set mean <= 0.190, the same 10% margin.*
4. Trying many ideas on one test finds lucky ones. So a win is only **confirmed** if it is also no worse than the current
   model on two other held-out tests (`freq_interp` 0.0086, `freq_f0p4` 0.0074). Only a confirmed win may change the submission.
   *A model meant only for the low-frequency path (unseen, f < 0.15) is never used on those two tests; it is confirmed instead on
   `lowfreq_a25` at both seed sets (spectral model there: 0.0892 and 0.0792), as in Stage 16.*
5. Record failures too. "Tried it, didn't work, here is why" goes in the paper.
6. Every change must leave the existing submission reproducible from `results/submission/model.pkl`.

## Board

| # | Technique | In one line | Status |
| --- | --- | --- | --- |
| - | Cheaper fine-tuning (Stage 4) | adapt only a few numbers per case | did not work |
| - | Pooled ensemble (Stage 6) | average adapted and unadapted forecasts | did not work |
| - | Mixture of experts (Stage 7) | combine different models with weights | did not work |
| 1 | Fixed bifurcation memory (Stage 8) | tell the model the angle 7 time units ago | did not work overall, but a reproducible split: 35-40% better at f0p1, 60-77% worse at f0p05, 2.5x worse at medium frequency |
| 2 | Attention memory (Stage 9) | let the model look back over all 70 frames and learn the delay | did not work (one seed set diverges; the other is 60% worse) |
| 3 | Data augmentation by time shift | many more 70-frame starting points, noise on the start state | did not work for the noise part (45% worse on both seed sets) |
| 4 | Vortex-aware basis | replace POD with a basis fitted to vorticity, where the vortices live | did not work: Stage 23b, weighted POD + spectral loss, 0.2596 / 0.2295 vs plain POD 0.1879 / 0.2343 (38% worse, 2% better) |
| 5 | Autoencoder coordinates | a small nonlinear compression instead of POD | queued |
| 6 | Reservoir computing (Stage 19) | a large fixed random memory with a linear readout; strong on small chaotic datasets | did not work: main test 0.344 / 0.309 vs v4's 0.188 / 0.234, worse even than the plain model; loses amplitude and phase |
| 7 | Delay embedding (Takens / HAVOK) | build the state from several past frames | queued |
| 8 | Gaussian process residual | learn the model's leftover error as a function of the kinematics | did not work (low-order version): Stage 23a shows the ensemble forecasts are already calibrated in amplitude and mean; no gain from any gain or mean correction |
| 9 | Phase-amplitude coordinates | forecast shedding phase and strength separately | queued |
| 10 | Stuart-Landau with moving parameter | explicit delayed-Hopf equation for the shedding mode | queued |
| 11 | Spectral loss (Stages 14-16) | penalise wrong frequency content during training, ignoring phase | won the main test (mean 0.2111) but 8-26% worse at medium frequency; cures the f0p5 blow-up. Confirmed for low frequency only on a fresh fold (Stage 16: -11% / -21%); **in submission v4** for a28_f0p05 and a28_f0p1 |
| 12 | Curriculum on horizon (Stages 11, 13) | train on short forecasts first, lengthen more slowly | dropped: 4% and 7% better on the main test, but missed `f0p4` by 0.0001 and does not cure the seeds 2030-34 blow-up at f0p5 |
| 13 | Scheduled noise / pushforward | train the model on its own slightly wrong outputs | skipped: training already backpropagates through the full rollout, so the model already learns from its own outputs |
| 14 | Small Fourier neural operator residual | a spatial network corrects what the 30 modes miss | queued |
| 15 | Diffusion over phase | sample many possible futures and average them | did not work (averaging version): Stage 23a, damping the forecast toward the given-frames mean is worse at every strength; the 5-seed average already does the averaging |
| 17 | Mean angle as a bifurcation parameter (Stage 20) | tell the model the case's mean angle, so it can place 28 deg between the no-shedding 25 deg flow and the shedding 30 deg flow | did not work: every check failed (main test 0.693 vs 0.264, a28 self-check 0.058 vs 0.028) |
| 18 | Long training windows (Stage 22) | train the spectral model on 100-step windows instead of 55, so its spectral term can resolve the slow pitching | did not work: slow-pitching error rose 49% and 30% against the 55-step spectral model (0.2799 / 0.3057 vs 0.1879 / 0.2343); also worse on the 25° confirmation (0.1067 / 0.0898). Longer windows hurt |
| 16 | Combine the winners | amalgamate whatever was confirmed above | Stage 18, spectral loss + slow curriculum: **did not win**. Main test 0.1912 / 0.2127 vs v4's 0.1879 / 0.2343 (mean -4%, bar -10%); also -5% / -5% on `lowfreq_a25`. A small gain on 3 of 4 runs, not enough to change the submission |

New ideas from papers can be inserted anywhere. Techniques that need outside data or our own simulations of the test
conditions are **not** allowed without asking the organisers first.

## Daily log

- **17 Dec 2026:** built and launched attention memory (#2). Fixed memory (#1) launched earlier the same day. Results pending.
  Today's slot is used: the daily runner should only check results on 17 Dec and start #3 on 18 Dec.
- **17 Dec 2026, scheduled check (21:40 IST):** nothing new to score. The four deciding jobs are still running (`ugp2-c22-s8-lowfreq`, `ugp2-c22-s8-seeds`,
  `ugp2-c22-s9-att`, `ugp2-c22-s9-att-seeds`), none errored; the Stage 8 `freq_interp` result was already recorded. No new technique today (slot used); #3 is next, on 18 Dec.
- **21 Dec 2026:** weekend runs failed on the weekly usage limit (reset 21 Dec 11:30) and Antigravity's part 2 was not run. Scored Stages 8-10 (all no win, see EXPERIMENTS.md) and launched #12 (Stage 11) myself.

- **21 Dec 2026 (evening):** Stage 11 scored (no win by the rule, better on both sets). Stage 12 10-seed ensemble not adopted: on frequency extrapolation seeds 2030-34 blow up (mean 16.96) and the guard cannot fix it.

- **21 Dec 2026, scheduled run (21:40 IST):** four Stage 13 jobs (`ugp2-c22-s13-f0p4`, `-interp`, `-extrap-a`, `-extrap-b`) are still running, none errored. Nothing to score. No new technique: today's slot is already used (Stage 11 launched, Stage 13 launched at 14:10). Next slot: 22 Dec, after Stage 13 is scored.

- **22 Dec 2026:** Stage 13 scored (curriculum dropped). Launched #11 spectral loss (Stage 14) on both seed sets. #13 marked redundant.
- **22 Dec 2026 (morning):** Stage 14 spectral loss wins the main test, the first win. Confirmation (Stage 15) launched on four folds.
- **22 Dec 2026 (afternoon):** Stage 15: spectral loss fails the medium-frequency checks but removes the seeds 2030-34 blow-up. Stage 16 launched: low-frequency-only use, fresh fold `lowfreq_a25`.
- **23 Dec 2026:** Stage 16 confirms the spectral model for unseen low frequency (fresh fold `lowfreq_a25`, both seed sets). Building submission v4 (Stage 17).
- **22 Dec 2026, scheduled run (ran into 23 Dec 05:40 because the Mac slept):** Stage 16 had already been scored and Stage 17 (`ugp2-c22-driver-v4`) launched by the interactive session,
  so nothing was launched here. Checked: v3 still reproduces from `results/submission/model.pkl`; flagged in EXPERIMENTS.md that Stage 17 check (d) fails v3 itself at a28_f0p05.
  No new technique: the 22 Dec slot was used by #11.
- **23 Dec 2026:** submission v4 adopted (user's decision after check (d) proved mis-specified for slow pitching; see Stage 17). v3 kept in `results/submission/previous/v3_5seed/`.
- **23 Dec 2026, scheduled run (21:35 IST):** nothing was running, so nothing to score. v4 rebuilds from `results/submission/model.pkl` (in-sample 0.0025 ± 0.0016, file equal to the saved one).
  Today's slot: #16, first combination, spectral loss + slow curriculum (Stage 18). Four CPU jobs launched at 21:41 IST (`ugp2-c22-s18-sc`, `-seeds`, `-a25`, `-a25-seeds`), about 6.5 h each,
  so results are due about 04:30 IST on 24 Dec. Main-test reference updated to the v4 spectral model (0.1879 / 0.2343, bar 0.190) before any result.
- **24 Dec 2026 (04:30 IST, on Aryamann's "continue"):** Stage 18 scored: no win (seeds 2025-29 0.1912 vs 0.1879, mean 0.2020 vs bar 0.190), though better on 3 of 4 runs by 5-9%.
  Submission v4 unchanged. No new technique launched in this session; the 24 Dec slot is still free for the 21:30 scheduled run.
- **24 Dec 2026 (morning, Aryamann asked to start the day's technique early):** #6 reservoir computing (Stage 19) launched 07:02, scored 07:56: no win, 32-83% worse than v4 on the main test.
  The 24 Dec slot is used; the 21:30 scheduled run should only check, and start the next technique on 25 Dec.
- **24 Dec 2026, scheduled run (22:03 IST):** nothing finished. The five Stage 20 jobs (#17, mean angle as an input; launched 20:25 IST in an interactive session)
  are all running, none errored; results due about 03:00-04:00 IST on 25 Dec. Rule 6 rechecked with the Stage 20 code (not recorded before that launch):
  the driver rebuilds v4 from `results/submission/model.pkl` (in-sample 0.0025 ± 0.0016; largest difference 3.3e-5 of the fluctuation energy at a28_f0p6,
  below 1e-11 elsewhere). No new technique: the 24 Dec slot was used by #6 and #17. The 25 Dec run scores Stage 20 first; if it passes both safety
  and benefit, its pre-registered seeds 2030-34 confirmation takes the 25 Dec slot.
- **28 Dec 2026 (launched by Claude from the 25 Dec handoff):** #18 long training windows (Stage 22) launched, 4 Kaggle jobs, about 8-9 h each. The scheduled runs of 26 and 27 Dec made no commits. Submission v5 (adopted 25 Dec) unchanged. Other queued techniques (#4, #5, #7, #8, #9, #14, #15) each need new model code; #10 overlaps Stage 20, which failed.
- **28 Dec 2026 (evening):** #18 scored, no win; recorded and nothing changed. Submission v5 unchanged. Queue left: #4, #5, #7, #8, #9, #14, #15, #16.
- **29 Dec 2026:** user asked for all remaining techniques. #8 and #15 closed by the post-hoc calibration test (23a); #4 (vorticity-weighted POD) and a spectral-weight-0.3 variant of #11 (tuning the winner, part of #16) launched as Stage 23, 4 Kaggle jobs. #5, #7, #9, #14 still need new model code.
- **29 Dec 2026 (midday):** Stage 23 scored. #4 weighted POD: no win. Spectral weight 0.3: better on both sets (3% and 11%) but mean 0.1953 vs bar 0.190, so no win. Stage 24 launched: weight 0.6 and the 25-degree check of weight 0.3 (4 jobs).
- **29 Dec 2026 (evening):** Stage 24 scored. Spectral weight 0.6: main test 0.1949 / 0.1775 (mean 0.1862), fails the both-sets rule on A. Weight 0.3 on the 25 deg fold: 0.0877 / 0.0756, better than the current model. Both stronger weights beat the current spectral model on average, but no variant clears the pre-registered rule; v5 unchanged. Remaining queue needs new model code: #5, #7, #9, #14, #15.

- **30 Dec 2026:** submission v6 adopted (user's decision after Stage 24; all four pre-set checks passed). The low model now uses spectral weight 0.3. v5 kept in `results/submission/previous/v5_spec01_low/`. Remaining queue needs new model code: #5, #7, #9, #14, #15.
- **31 Dec 2026:** pooling the spectral-weight models (Stage 25) beat weight 0.3 on all four held-out tests; **submission v7** adopted. Stage 26 (structured model vs unconstrained and black-box controls): claim not shown (4/8). The unconstrained version diverges everywhere; a same-size black-box ODE matches PSNODE out of range and halves the adapted f = 0.5 error. Candidate next: structured core + small bounded black-box correction.
