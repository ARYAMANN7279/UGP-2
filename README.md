# UGP-2: AIAA Community Challenge 2.2 (Parametric Pitching Airfoil)

Workspace for **UGP-2** (AE, IIT Kanpur — Prof. Rajesh Ranjan & Prashant Kumar), targeting **Challenge 2.2: Forecasting of pitching airfoils with parametric variations** from *"Data-Driven Reduced-Complexity Modeling of Fluid Flows: A Community Challenge"* (*AIAA Journal*, `10.2514/1.J066928` / `arXiv:2601.06183`).

## Repository Map

- [`UGP1_CONTEXT.md`](./UGP1_CONTEXT.md) — Condensed takeaways, architecture notes, E1–E11 findings, and experimental protocol carried over from UGP-1 (RealPDE Track 1 & Aurora-JAX).
- [`FINDINGS.md`](./FINDINGS.md) — The main findings with their evidence, including what did not work (draft for the paper).
- [`TECHNIQUES.md`](./TECHNIQUES.md) — The queue of ideas tried one at a time, with rules and outcomes.
- [`AIAA_CHALLENGE_CONTEXT.md`](./AIAA_CHALLENGE_CONTEXT.md) — Reference breakdown of the AIAA Community Challenge (all 3 tracks, 6 sub-challenges, baselines, deadlines, and mathematically grounded research directions).
- `challenge_2_2/` — Official Challenge 2.2 baseline code (`DMD/`, `LSTM/`, `Challenge2_2_evaluate.m`, `utils/`) and HDF5 datasets (`data/`, gitignored).

## Downloading Datasets (`*.h5` are gitignored)

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1o-LJC5NSKtCndNWiqAhOCP_Zj_uiBKzF" -O challenge_2_2
```

- Challenge portal: https://fluids-challenge.engin.umich.edu/
- Intent to Participate form: [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfxmy6TsukLyUgyn3Kol4UJuzh8ZYmtOwEIZuZDs5DiqRNduA/viewform?usp=header)

> The Drive files started requiring sign-in (seen 2026-12-14), so `gdown` may fail; download them in a browser from the portal instead.

## Current status (2026-12-21, branch `c22-stage3`)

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

**Submission candidate:** `results/driver/Challenge2_2_test_LPVGalerkin.h5` (driver run v5, built from the saved v4 models with
`recipe_v5.json`, adopted 25 Dec; passes the format check; in-sample check NMSE 0.0025 ± 0.0016). Not yet sent. v5 differs from v4 only
in `a28_f0p6` and `a30_f0p6` (unseen frequencies above the training range), which now also use the spectral-loss model (Stage 21 in
`EXPERIMENTS.md`); v4 differs from v3 only in `a28_f0p05` and `a28_f0p1` (Stages 14-17). Earlier files are kept in
`results/driver/v4_spec_low/`, `results/driver/v3_5seed/` and `results/driver/v1_galerkin_r30/`.

Since 17 Dec, ten techniques were tried on the slow `a28` cases (see `TECHNIQUES.md`). Only the spectral loss passed its pre-registered
rules, and only for unseen slow pitching (f < 0.15): it is 8-26% worse at medium frequencies, so the main model is unchanged.

Weak spot: the blind `a28_f0p05` and `a28_f0p1` (unseen angle, under one pitching cycle in the given frames);
expect errors around 0.3 there.

## Submission driver (driver + utilities layout)

The challenge requires the code in a "driver + utilities" layout like the organisers' baselines:

- [`challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py`](challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py) runs their five steps: read data, train, in-sample check, forecast, write and check the results file.
- [`utils/`](challenge_2_2/LPVGalerkin/utils/__init__.py) exposes the method's code from `src/c22`.
- [`recipe.json`](challenge_2_2/LPVGalerkin/recipe.json) holds the per-case choices fixed by the validation rules in `EXPERIMENTS.md` (v5; `recipe_v4.json` and `recipe_v3.json` reproduce the earlier files).

```bash
cd challenge_2_2/LPVGalerkin && python Challenge2_2_LPVGalerkin.py --data-dir ../data --test-input ../data_fixed/Challenge2_2_test_input.h5
```

It takes about 13 h on a 4-core CPU (training the main and the low-frequency model) and writes `results/Challenge2_2_test_LPVGalerkin.h5`
and the trained weights `results/model.pkl`. Pass `--load-model results/model.pkl` to skip training; the weights used
for the submission candidate are in `results/driver/model.pkl`.

## Local scoreboard (subscores)

`scripts/scores_mcp.py` is an MCP server with per-split and per-case subscores of every past run, and can score new validation predictions. It uses the per-step error of `Challenge2_2_evaluate.m` on held-out parts of the **training** data; the blind truth is withheld, so it cannot score a real submission. Register it with:

```bash
claude mcp add c22-scores -- python3 "$PWD/scripts/scores_mcp.py"
```

`python3` must have `numpy` and `h5py`. Test with `python3 tests/test_scorecard.py`.
