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
