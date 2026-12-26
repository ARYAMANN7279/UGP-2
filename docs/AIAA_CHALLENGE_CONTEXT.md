# AIAA Community Challenge Context (`10.2514/1.J066928` / `arXiv:2601.06183`)

> **Paper:** *"Data-Driven Reduced-Complexity Modeling of Fluid Flows: A Community Challenge"* — Oliver T. Schmidt, Aaron Towne, Adrián Lozano-Durán, Scott T. M. Dawson, and Ricardo Vinuesa (*AIAA Journal*, Vol. 64, No. 11, pp. 6179–6194, Oct 14, 2026; preprint `arXiv:2601.06183v1`, Jan 7, 2026).
> **Portal:** [fluids-challenge.engin.umich.edu](https://fluids-challenge.engin.umich.edu) (protected by Cloudflare managed check in automated HTTP fetches; access via browser)
> **Local PDF copy:** `/Users/aryamannsrivastava/.gemini/antigravity/brain/fbb36f7d-67a5-4f02-a7ef-59063d4c0814/scratch/2601.06183.pdf`

---

## 1. Challenge Structure, Timeline & Evaluation Protocol

- **Three Tracks, Six Sub-Challenges:** Compression (1.1, 1.2), Forecasting (2.1, 2.2), and Sensing / State Estimation (3.1, 3.2). All six are standalone benchmarks, yet together form the core components of reduced-complexity fluid / climate modeling (compressing high-dimensional state $\rightarrow$ forecasting latent/reduced dynamics $\rightarrow$ reconstructing full state from sparse measurements).
- **Rules & Code Standard:**
  - Purely data-driven methods are eligible; open-source code using the challenge's standardized `driver + utilities` layout is expected.
  - **Blind evaluation:** Test inputs are provided; test ground-truth targets are withheld and scored after submission to the corresponding track point of contact (POC).
  - **Publication policy:** *AIAA Journal* Virtual Collection + AIAA SciTech / Aviation special sessions. Publishability is **not** contingent on beating baselines; well-analyzed negative results and failure modes are explicitly welcomed.
  - **Data & Baselines:** Distributed as HDF5 files with Python and MATLAB baseline scripts; underlying databases build largely on Towne et al., *AIAA J.* 61(7), 2023 (`10.2514/1.J062203`).
- **Key Deadlines (from official portal summary):**
  - Intent to participate: **September 1, 2026**
  - Results files due: **February 1, 2027**
  - Error results returned to participants: **March 1, 2027**
  - Paper submission deadline: **June 1, 2027**
- **Primary Error Metric (shared across tracks):**
  $$\mathrm{NMSE} \;\; e = \frac{\mathbb{E}\big\{\|\tilde{q} - q\|^2\big\}}{\mathbb{E}\big\{\|q\|^2\big\}}, \qquad \text{or } \%\sqrt{\mathrm{NMSE}} \text{ in Track 1}$$

---

## 2. Track & Sub-Challenge Breakdown

### Track 1: Data Compression
Optimize three competing objectives simultaneously relative to the space-only POD baseline: reconstruction error (`%√NMSE`), asymptotic latent-only **Compression Ratio**, and normalized **Compression + Reconstruction Runtime**.

1. **Challenge 1.1 — 2D Turbulent Boundary Layer (TBL):**
   - **Data:** DNS of zero-pressure-gradient (ZPG) incompressible TBL (`BL2` case), $\mathrm{Re}_\tau \approx 480\text{–}1020$, $\Delta t^+ \approx 4$, 7.4 eddy turnovers. `5,000` train + `1,000` test planar $(x\text{–}y)$ snapshots; 3 velocity fluctuation components $(u, v, w)$ on a `4000 × 148` grid.
   - **Baselines:** Space-only POD ($N = 4 \dots 4096$ modes) vs. 2D-CNN-AE (2 conv blocks, 16/32 filters + $2\times 2$ maxpool $\rightarrow$ FC latent $N$ $\rightarrow$ FC + transposed convs).
   - **Observed Baseline Bottleneck:** 2D-CNN-AE gets ~10×–100× higher compression ratio at matched error, **but saturates and never drops below `~40%` `%√NMSE`** as latent size $N$ grows, while POD reaches `~10%` at $N=4096$ and is faster across the tested range.

2. **Challenge 1.2 — 3D TBL Streamwise Fluctuations:**
   - **Data:** Subdomain of the same `BL2` DNS at $\mathrm{Re}_\tau \approx 920\text{–}945$: `500` train + `50` test 3D snapshots of streamwise $u$ on `256 × 64 × 256` $(x, y, z)$.
   - **Baselines:** Snapshot POD ($N = 50, 100, 200, 400$, rank-capped at $\le 500$ by training snapshot count) vs. 3D-CNN-AE (`16→256` encoder blocks + avgpool to `[8, 2, 8]` + $3\times 3\times 3$ bottleneck $N$ channels).
   - **Observed Baseline Bottleneck:** Both achieve `~20%` `%√NMSE` around `~10^4` compression ratio, and AE error plateaus at `~18.5–19.5%` from $N=128$ to $N=12,800$ — proving the **convolutional encoder/decoder layers (spectral bias / pooling), not latent dimension, bottleneck reconstruction**.

---

### Track 2: Forecasting

3. **Challenge 2.1 — Turbulent Open-Cavity Flow (Experimental TR-PIV):**
   - **Data:** Planar TR-PIV ($L/D=6, W/D=3.85, \mathrm{Re}_D \approx 3.3\times 10^5, M=0.6, f_s=16\text{ kHz}, \Delta t = 6.25\times 10^{-5}\text{ s}$) on a `154 × 51` grid, `(u, v)`. Exhibits broadband turbulence + tonal Rossiter modes + low-frequency centrifugal modes. `12,800` train + `3,200` test frames (32 test sequences of 100 frames: **given 70, forecast next 30**).
   - **Physical Predictability Horizon:** Freestream flow-through $\approx 12\Delta t$; shear-layer convection ($120\text{ m/s}$ isoline) $\approx 21\Delta t$ $\Rightarrow$ local convective features decorrelate around `~20` steps unless global/low-frequency modes are modeled cleanly.
   - **Baselines & Failure Mode:** Per-segment Exact DMD ($N=25$ modes fit on the 70 context frames) vs. global POD ($N=25$) + closed-loop LSTM (128 units). Both exceed `NMSE = 1` by lead step `~13`. DMD keeps sharper visual structures, while POD-LSTM achieves slightly lower NMSE over steps 2–17 via modal smoothing; retaining more POD modes made LSTM optimization harder.

4. **Challenge 2.2 — Laminar Pitching Airfoil with Parametric Variations (DNS):**
   - **Data:** Immersed-boundary DNS of flat plate at $\mathrm{Re}_c = 100$, pitching $\alpha(t) = \alpha_0 - \alpha_P \sin(2\pi f_P t)$ with $\alpha_P = 5^\circ$, natural shedding $f_N \approx 0.24$ at $\alpha_0 = 30^\circ$ (steady below $\alpha_0=25^\circ$, oscillatory for $\alpha_0 > 27^\circ$). Downsampled 4× to `60 × 60`, `(u, v)`, $\Delta t = 0.1$, 800 frames/case. **Given 70 frames + known kinematics $(\alpha(t), \dot\alpha(t))$ across all 200 steps, forecast 130 steps.**
   - **Splits:** 16 training regimes at $\alpha_0 \in \{25^\circ, 30^\circ\}$ across $f_P \le 0.5$; test includes in-distribution + **15 OOD $(\alpha_0, f_P)$ cases** including intermediate bifurcation angle $\alpha_0 = 28^\circ$, intermediate frequencies, and extrapolation $f_P = 0.6$.
   - **Baselines & Failure Mode:** Global DMDc ($r=20$ POD modes, $u_k = [\alpha_k, \dot\alpha_k]$) vs. POD-LSTM ($r=20$). **DMDc blows up on OOD frequencies near natural shedding** ($f_P \in \{0.23, 0.27\}$) due to lock-in/resonance; **LSTM spuriously damps oscillations**, gaming NMSE downward while missing periodic shedding physics.

---

### Track 3: Sensing (State Estimation)

5. **Challenge 3.1 — Turbulent Axisymmetric Jet from Sparse Near-Nozzle Probes:**
   - **Data:** `CharLES` LES of isothermal subsonic jet ($M_j=0.9, \mathrm{Re}_j \approx 10^6$, 16M CVs, `10,000` snapshots, $\Delta t = 0.2\,c_\infty/D$).
   - **Sensors $\rightarrow$ Target:** 4 Gaussian-weighted ($\sigma/D=0.1$) probes of axisymmetric $u$ at $(x/D, r/D) \in \{(0.25,0),(0.5,0),(0.25,0.5),(0.5,0.5)\}$ $\mapsto$ axisymmetric $u$ along centerline ($r/D=0$) and lip line ($r/D=0.5$) for $x/D \in [0.5, 10]$, $\Delta x/D = 0.25$ (39 stations × 2 lines). `8,000` train + `2,000` test (first 200 reserved for causal buffer). **Strictly causal** (past & current sensor readings only).
   - **Baselines & Key Result:** Causal Wiener-Hopf filter (Welch CSD, 200-step history, 0.1% reg) vs. 200-step time-delay MLP (3×512, linear or `tanh` + 20% dropout). **Neither MLP beats the exact causal Wiener filter!** Error grows monotonically downstream and shows a slope break at the end of the potential core ($x/D \approx 5.5$).

6. **Challenge 3.2 — Near-Wall Velocity ($y^+ = 15$) from Instantaneous Wall Shear Stress:**
   - **Data:** DNS ZPG TBL (`BL1` case; exact `Re_tau` digits obscured in local PDF OCR — verify from dataset/clean text before citing), `507 × 150` $(x\text{–}z)$ grid, `1,000` train + `250` test. **Strictly instantaneous** mapping $\tau_w(x,z,t_j) \mapsto u'(x, y^+=15, z, t_j)$.
   - **Baselines & Key Result:** Linear Stochastic Estimation / LSE (equivalent to EPOD) vs. 17-layer stride-1 hourglass CNN (`4→32→4→1` channels, `tanh`, linear output). Test NMSE drops sharply from **LSE `0.912`** (misses streaky modulation amplitudes) to **CNN `0.239`**.

---

## 3. Direct Bridges to UGP-1 & Mathematically Grounded Directions (Prashant's Mandate)

1. **Direct UGP-1 Synergy:**
   - **UGP-1 Part I (RealPDE 2D PIV) $\leftrightarrow$ 2.1 (TR-PIV Cavity) & 2.2 (Pitching Airfoil):** Same non-solenoidal 2D slice physics ($\partial_x u + \partial_y v = -\partial_z w \neq 0$, measured `−9 pts` penalty in RealPDE when forcing 2D $\nabla \cdot \mathbf{u}=0$), experimental noise, ~15–20-step convective predictability horizon, and OOD flight-parameter generalization. UGP-1's *Ordered-History Encoder* and *Boundary-Aware Non-Solenoidal Local Spatial Branch* (`docs/UGP1_CONTEXT.md` §5) translate directly.
   - **UGP-1 Part II (Aurora-JAX E1–E11) $\leftrightarrow$ All 3 Tracks:**
     - **E10** proved neural models concentrate error in high wavenumbers ($|k| \ge 18\text{–}24$) — explaining 1.1/1.2 CNN-AE saturation (`~20–40%` `%√NMSE`) and motivating spectral/wavelet multi-scale representation.
     - **E1/E3/E4** diagnosed **amplitude damping vs. blow-up** as the true cause of rollout failures (the exact failure mode seen in 2.2 LSTM!) and established **closeness in forcing/bifurcation regime** as decisive for OOD transfer (crucial for 2.2 $\alpha_0 = 28^\circ, f_P = 0.6$).
     - **E11** verified that exact operator structure ($\omega \mapsto u,v,p$) beats unconstrained regression by `12.6%` over 20 steps **when and only when** data strictly obeys the 2D PDE (valid for 2.2 flat-plate DNS and 1.1/1.2 ZPG DNS derivatives, invalid for 2.1 2D PIV slice).

2. **Candidate Mathematically Grounded Directions by Track (to narrow with Prashant):**
   - **Track 1 (Compression):** *Orthogonal-Residual / Spectral-Sobolev Autoencoders* — replace strided pooling + plain MSE with (i) multi-scale **orthogonal wavelet or truncated-POD residual split** ($\tilde{q} = q_{\text{POD}} + \mathcal{D}_\theta(z)$, orthogonal in $L^2$ by construction so AE never loses low-$k$ energy and converges to `<10%` error at moderate latent dim) + (ii) **Parseval/Sobolev ($H^s$) loss** weighting $|k|^{2s} |\hat{e}(k)|^2$ so high-$k$ eddies found in UGP-1 E10 are not smoothed out, with quantized/entropy-coded latents for fair bit-rate/compression comparison.
   - **Track 2 (Forecasting):**
     - **2.1 (Turbulent Cavity PIV):** *Spectral Proper Orthogonal Decomposition (SPOD) / Resolvent-Informed Frequency-Band Separation + Phase-Amplitude Decoupled Dynamics* — mathematically separate narrowband tonal Rossiter + low-frequency centrifugal modes from broadband convective turbulence in frequency-wavenumber space, using causal Hankel-DMD / Koopman on coherent modes + bounded stochastic/neural closure on the residual, evaluated with UGP-1's decoupled phase/amplitude metrics.
     - **2.2 (Parametric Pitching Airfoil):** *Bifurcation-Aware Bilinear / Linear-Parameter-Varying (LPV) Koopman Operator (or Weak-Form SINDy + Floquet/Stuart-Landau Normal Form)* — in linear DMDc $\tilde{q}_{k+1} = K q_k + B u_k$, forcing $u_k$ enters only additively and cannot shift eigenfrequencies/growth rates across the $\alpha_0 \approx 27^\circ$ Hopf bifurcation or prevent lock-in blow-up; parameterizing $K(\alpha_k, \dot\alpha_k) = K_0 + \alpha_k K_1 + \dot\alpha_k K_2$ (bilinear Koopman / LPV) with **Hurwitz/Schur spectral-radius stability bounds** directly models parametric frequency shifts and Hopf transitions without LSTM damping.
   - **Track 3 (Sensing):**
     - **3.1 (Causal Jet Sensing):** *Generalized Wiener-Hopf + Nonlinear Volterra / Resolvent-Operator Kernel* — explain why a generic 200-step MLP fails to beat exact LTI Wiener-Hopf (high-dim collinearity + Wiener spectral factorization already captures 2nd-order causal statistics optimally), then construct a **causal Wiener baseline + sparse/rank-factorized bilinear/quadratic Volterra residual** aligned with convective shear-layer group velocity $\tau_x \approx x/U_c$ (enforcing causality + convective light-cone support).
     - **3.2 (Instantaneous $\tau_w \mapsto u'|_{y^+=15}$):** *Translational/Scaling Equivariant Inner-Outer Scale-Interaction Operator* — ground the nonlinear improvement over LSE (`0.912 -> 0.239`) mathematically in Marusic-Mathis-Hutchins inner-outer amplitude/frequency modulation (predictive model decomposition into superposition linear filter $H_L(k_x, k_z)$ + quadratic amplitude-modulation envelope operator $\mathcal{M}_\theta(\tau_w)$ obeying wall-parallel translation equivariance and exact linear LSE recovery in the zero-nonlinearity limit).

## Related work found on 2026-12-15 (for the paper; links checked by search, not all read in full)

- **Other 2.2 entries:** the only public one found is github.com/Syphonicc/challenge-2p2 (pre-data plan, Sep 2026). It proposes a Stuart-Landau amplitude plus Adler phase model with coefficients in (alpha0, f), and claims from a synthetic test that lock-in cannot be classified from 70 frames. Our periodic self-check (frames 55-69) passed on 27 of 36 validation windows with worst NMSE 0.0015, so that claim does not hold for our test, but it is a point to address in the paper.
- **Do not interpolate POD bases across the Hopf point:** Sato & Schmidt, JFM 2025 (arXiv 2502.03754), subspace sensitivity diverges near shedding onset. Supports our single global basis.
- **Cheaper per-case adaptation:** CoDA (Kirchmeyer et al., ICML 2022, arXiv 2202.01889), a low-rank context vector instead of fine-tuning all weights; arXiv 2608.07189 reports 95-98% of wake rollout error is linear phase drift, fixable with one parameter per latent.
- **Parametric alternatives / extra ensemble members:** affine-parametric operator inference (arXiv 2110.07653), parametric DMD (arXiv 2110.09155), gLaSDI (arXiv 2204.12005).
- **Forced mean-field and phase models:** Vojkovic et al. arXiv 2410.03330 (forced Stuart-Landau near resonance); Godavarthi, Kawamura & Taira JFM 2023 (arXiv 2306.11864); Fukami, Nakao & Taira JFM 2024 (arXiv 2403.00263).
- **Avoiding amplitude damping:** mpEDMD (arXiv 2209.02244), trapping SINDy (PRF 6, 094401), stabilised neural ODEs (arXiv 2203.15706).
- **Not verified:** Hemati, Dawson & Rowley, LPV models of a pitching airfoil, AIAA J (doi 10.2514/1.J055193) — title only.
