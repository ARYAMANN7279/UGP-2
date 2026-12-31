# UGP-2: AIAA Community Challenge 2.2 (Parametric Pitching Airfoil)

Workspace for **UGP-2** (AE, IIT Kanpur — Prof. Rajesh Ranjan & Prashant Kumar), targeting **Challenge 2.2: Forecasting of pitching airfoils with parametric variations** from *"Data-Driven Reduced-Complexity Modeling of Fluid Flows: A Community Challenge"* (*AIAA Journal*, `10.2514/1.J066928` / `arXiv:2601.06183`).

## Folder layout

```
README.md          this file: status and how to run
EXPERIMENTS.md     lab notebook: every stage, pre-registered before running, with outcomes
FINDINGS.md        main findings with evidence (draft for the paper)
TECHNIQUES.md      queue of ideas tried one a day, rules and daily log
HANDOFF.md         current task list for Google Antigravity (Fridays)
docs/              background: UGP-1 summary, AIAA challenge overview
challenge_2_2/
  data/            challenge HDF5 files (gitignored): train, grid, parameters, corrected test input
  LPVGalerkin/     our submission code in the organisers' driver + utilities layout, recipe*.json
  DMD/ LSTM/       organisers' baseline code; Challenge2_2_evaluate.m their scorer
src/c22/           the method (POD, LPV Galerkin ODE in JAX, periodic and replay forecasts, metrics)
scripts/           experiment runners and analyses (stage3_jax.py runs one validation split)
tests/             unit tests
kaggle/            one folder per Kaggle job (notebook + metadata), named by stage
results/
  submission/      the current results file (gitignored), its model.pkl, sources.json and logs
    previous/      earlier submissions (v4, v3, v1) for comparison
    extra_models/  other trained models (seeds 2030-34)
  stageN/          scores (JSON) and logs of each validation stage; forecasts (*.npz, gitignored) kept only for stages 14-16 and 20
```

## Downloading Datasets (`*.h5` are gitignored)

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1o-LJC5NSKtCndNWiqAhOCP_Zj_uiBKzF" -O challenge_2_2
```

- Challenge portal: https://fluids-challenge.engin.umich.edu/
- Intent to Participate form: [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfxmy6TsukLyUgyn3Kol4UJuzh8ZYmtOwEIZuZDs5DiqRNduA/viewform?usp=header)

> The Drive files started requiring sign-in (seen 2026-12-14), so `gdown` may fail; download them in a browser from the portal instead.

## Current status (2026-12-26, branch `c22-stage3`)

Model: a parameter-varying port-Hamiltonian Galerkin ODE on 30 POD modes trained on dense windows (`galerkin_r30_dense`),
conditioned on the pitching kinematics. Unseen conditions are fine-tuned on the case's 70 given frames, with a per-seed
guard that falls back to the unadapted forecast when the adapted one outgrows the given frames or is not finite.
Code in `src/c22/`; full history and pre-registered predictions in [`EXPERIMENTS.md`](./EXPERIMENTS.md).

Seed-ensemble NMSE on held-out training conditions (lower is better):

| Test | `galerkin_r30`, adapted | `galerkin_r30_dense`, guarded |
| --- | --- | --- |
| Three leave-regime-out folds, average | 0.020 | 0.013 |
| Fresh `f0p4` fold | 0.031 | 0.0074 |
| Unseen low-frequency `a30` | 0.445 | 0.264 |
| Training conditions, later frames (unadapted) | 0.016 | 0.0030 |

Where the response repeats with the pitching, continuing the given frames at the pitching frequency
(`src/c22/periodic.py`, no training) is far more accurate (about 3e-6). The blind forecasts use it for 16 cases,
replay of a training run for 4 and the model for 11.

**Submission candidate:** `results/submission/Challenge2_2_test_LPVGalerkin.h5` (driver run v7 with `recipe_v7.json` and
`results/submission/model.pkl`, adopted 31 Dec; passes the format check; in-sample check NMSE 0.0025 ± 0.0016). Not yet sent. v7 differs
from v6 only in the four cases that use the low model (`a28_f0p05`, `a28_f0p1`, `a28_f0p6`, `a30_f0p6`): their forecast is now the average
of three low models trained with spectral-loss weights 0.1, 0.3 and 0.6 (Stage 25, `EXPERIMENTS.md`). On held-out tests the average beat
the single weight-0.3 model of v6 by 2-12%; the change to the forecasts is at most 0.3% of a case's fluctuation energy. Earlier files are
kept in `results/submission/previous/` (`v6_spec3_low/`, `v5_spec01_low/`, `v4_spec_low/`, `v3_5seed/`, `v1_galerkin_r30/`).

Since 17 Dec, 13 techniques were tried (see `TECHNIQUES.md`). Only the spectral loss passed its rules, and only for unseen
slow pitching and unseen frequencies above the training range; it is 8-26% worse at medium frequencies, so the main model is unchanged.

Weak spot: the blind `a28` cases, at the Hopf bifurcation between 25 deg (no natural shedding) and 30 deg; a short self-check on
their given frames (`scripts/bifurcation_selfcheck.py`) shows errors 3-30 times those of conditions in the training data.

## Submission driver (driver + utilities layout)

The challenge requires the code in a "driver + utilities" layout like the organisers' baselines:

- [`challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py`](challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py) runs their five steps: read data, train, in-sample check, forecast, write and check the results file.
- [`utils/`](challenge_2_2/LPVGalerkin/utils/__init__.py) exposes the method's code from `src/c22`.
- [`recipe.json`](challenge_2_2/LPVGalerkin/recipe.json) holds the per-case choices fixed by the validation rules in `EXPERIMENTS.md` (v7; `recipe_v6.json`, `recipe_v5.json`, `recipe_v4.json` and `recipe_v3.json` reproduce the earlier files).

```bash
cd challenge_2_2/LPVGalerkin && python Challenge2_2_LPVGalerkin.py --data-dir ../data --test-input ../data/Challenge2_2_test_input.h5
```

It takes about 13 h on a 4-core CPU (training the main and the low-frequency model) and writes `results/Challenge2_2_test_LPVGalerkin.h5`
and the trained weights `results/model.pkl`. Pass `--load-model results/model.pkl` to skip training; the weights used
for the submission candidate are in `results/submission/model.pkl`.

## Local scoreboard (subscores)

`scripts/scores_mcp.py` is an MCP server with per-split and per-case subscores of every past run, and can score new validation predictions. It uses the per-step error of `Challenge2_2_evaluate.m` on held-out parts of the **training** data; the blind truth is withheld, so it cannot score a real submission. Register it with:

```bash
claude mcp add c22-scores -- python3 "$PWD/scripts/scores_mcp.py"
```

`python3` must have `numpy` and `h5py`. Test with `python3 tests/test_scorecard.py`.
