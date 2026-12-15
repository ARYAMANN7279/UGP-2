# UGP-2: AIAA Community Challenge 2.2 (Parametric Pitching Airfoil)

Workspace for **UGP-2** (AE, IIT Kanpur — Prof. Rajesh Ranjan & Prashant Kumar), targeting **Challenge 2.2: Forecasting of pitching airfoils with parametric variations** from *"Data-Driven Reduced-Complexity Modeling of Fluid Flows: A Community Challenge"* (*AIAA Journal*, `10.2514/1.J066928` / `arXiv:2601.06183`).

## Repository Map

- [`UGP1_CONTEXT.md`](./UGP1_CONTEXT.md) — Condensed takeaways, architecture notes, E1–E11 findings, and experimental protocol carried over from UGP-1 (RealPDE Track 1 & Aurora-JAX).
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

## Current status (2026-12-14, branch `c22-stage3`)

Model: a parameter-varying port-Hamiltonian Galerkin ODE on 30 POD modes, conditioned on the pitching kinematics and fine-tuned on each case's 70 given frames. Code in `src/c22/`, run by `scripts/stage3_jax.py`; full history and predictions in [`EXPERIMENTS.md`](./EXPERIMENTS.md).

Seed-ensemble NMSE averaged over three leave-regime-out folds:

| Model | Not adapted | Adapted |
| --- | --- | --- |
| Linear, r=30 | 0.667 | 0.033 |
| Galerkin, r=30 (selected) | 0.230 | 0.020 |
| Galerkin, r=60 | 49 (unstable) | 35 (unstable) |

Where the response repeats with the pitching, simply continuing the hindcast at the pitching frequency (`src/c22/periodic.py`, no training) is far more accurate than the model: about 3e-6 against 0.0047 near resonance. It fails on several `alpha0 = 30` cases at higher frequency. The blind forecasts therefore use it for 16 cases, replay of a training run for 4 and the model for 11.

Open points: no validation fold tests the blind `a28` cases; dense-window training was never run.

Weak spot: with `a30` at `f <= 0.1` held out, the model scores about 0.45 NMSE even with adaptation, so expect large errors on the blind `a28_f0p05` and `a28_f0p1`.

## Submission driver (driver + utilities layout)

The challenge requires the code in a "driver + utilities" layout like the organisers' baselines:

- [`challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py`](challenge_2_2/LPVGalerkin/Challenge2_2_LPVGalerkin.py) runs their five steps: read data, train, in-sample check, forecast, write and check the results file.
- [`utils/`](challenge_2_2/LPVGalerkin/utils/__init__.py) exposes the method's code from `src/c22`.
- [`recipe.json`](challenge_2_2/LPVGalerkin/recipe.json) holds the per-case choices fixed by the validation rules in `EXPERIMENTS.md`.

```bash
cd challenge_2_2/LPVGalerkin && python Challenge2_2_LPVGalerkin.py --data-dir ../data --test-input ../data_fixed/Challenge2_2_test_input.h5
```

It takes about 1.5 h on a 4-core CPU and writes `results/Challenge2_2_test_LPVGalerkin.h5`.

## Local scoreboard (subscores)

`scripts/scores_mcp.py` is an MCP server with per-split and per-case subscores of every past run, and can score new validation predictions. It uses the per-step error of `Challenge2_2_evaluate.m` on held-out parts of the **training** data; the blind truth is withheld, so it cannot score a real submission. Register it with:

```bash
claude mcp add c22-scores -- python3 "$PWD/scripts/scores_mcp.py"
```

`python3` must have `numpy` and `h5py`. Test with `python3 tests/test_scorecard.py`.
