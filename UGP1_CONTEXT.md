# UGP-1 Context & Reference Guide (for UGP-2)

> **Source archive:** `/Users/aryamannsrivastava/Desktop/IMPORTANT/Courses/UGP-1/`
> - `part_a/` — UGP-I: NeurIPS 2026 RealPDE Competition, Track 1 (Sim2Real) (`github.com/ARYAMANN7279/RealPDE-Track1`)
> - `part_b/` — UGP-II: Aurora from Scratch in JAX (`github.com/ARYAMANN7279/aurora-from-scratch-jax`)
> - `final_combined/` — Combined AE496 Undergraduate Project-1 report (`UGP_Final_Report.md` / `.pdf`) & 40-slide deck (`UGP_Final_Presentation.pptx` / `.pdf`)
>
> **Supervisor:** Prof. Rajesh Ranjan (ACAL, Dept. of Aerospace Engineering, IIT Kanpur) · **Co-advisor:** Prashant Kumar (PhD)

---

## 1. High-Level Synthesis

UGP-1 studied how to build accurate, well-calibrated neural PDE forecasters in two connected parts:

1. **Part I (`part_a`, Jul–Sep 2026):** Competed in the NeurIPS 2026 RealPDE Challenge (Track 1: Sim2Real) forecasting 20 future frames + uncertainty bounds of a real PIV airfoil wake (`NACA 4418`) under strict size (256 MB) and runtime (3 min) caps. Rose from the baseline `72.65` to `80.081` (dev) / `75.087` (private Decision Phase), finishing outside the top 50 of ~182 teams. Left open whether *pretraining* on large related simulation datasets would overcome the 81-trajectory data limit.
2. **Part II (`part_b`, Sep–Nov 2026):** Rebuilt Microsoft's Aurora foundation model (`5.11M` params) from scratch in pure JAX, validated a 2-D pseudo-spectral Kolmogorov flow solver (`float64`), and ran **11 pre-registered experiments (291 training runs)** to isolate which properties of pretraining data produce its advantage, diagnose remaining errors, and embed physical constraints cleanly.

### Four Cross-Cutting Conclusions
1. **Closeness beats quantity:** Near-target data (matching regime / forcing wavenumber $k_f$) drives pretraining gains far more than volume or regime diversity at fixed compute. Simulation pretraining gave no accuracy benefit on real PIV measurements once real data had a full budget.
2. **Build physics in only where the data obeys it:** Enforcing 2-D incompressibility ($\nabla \cdot \mathbf{u} = 0$) cost **−9 points** on real 2-D PIV slices of a 3-D flow (Part I), whereas deriving $(\mathbf{u}, p)$ from predicted $\omega$ cut 20-step rollout drift by **12.6%** on exact 2-D Kolmogorov flow (Part II, E11).
3. **Know what you are scored on:** Recovering hidden metric weights revealed uncertainty (`sps`) was 24.7% of the dev score and did not require bands to be centered on the point forecast; rollout MSE can be dominated by amplitude blow-up rather than phase tracking.
4. **Pre-register predictions before running:** Writing numeric expectations in git/logs beforehand turned negative outcomes into diagnostic measurements.

---

## 2. Part I Summary — RealPDE Track 1 (`part_a`)

### 2.1 Task & Hard Constraints
- **Input / Output:** Given 20 consecutive frames of 2-D velocity $(u, v)$ on a `32 × 64` PIV grid behind a NACA 4418 airfoil, predict the next 20 frames **plus** per-scalar `[lower, upper]` bounds.
- **Data:** 81 real experimental trajectories (~69,085 frames; $\text{Re} \in [3750, 26700]$, $\text{AoA} \in [0^\circ, 20^\circ]$) + 100 simulated trajectories (velocity + pressure). Test set includes unseen conditions up to $\text{Re} = 27975$ (out-of-range extrapolation; neither Re nor geometry is given).
- **Packaging Limits:** `≤ 256 MB` total zip (official FNO3d fp16 backbone alone is `201.4 MB`), `≤ 300 s` / 3-min container runtime (including model load), PyTorch & NumPy only, no internet, 1 scored submission/day.

### 2.2 Scoring Rules (Recovered & Exact)
- Per-error subscore: $\text{score}(e) = \frac{100}{1 + 0.5 e}$; speed subscore: $\text{time} = \frac{100}{1 + \sqrt{t / 728.96}}$.
- Uncertainty (`sps`): $\mathrm{sps} \approx 100 \cdot \mathbb{E}\big[W \cdot e^{-w/\sigma} \cdot \mathbf{1}(\text{truth} \in [l, u])\big]$ with $\sigma = 0.0563870259$. Optimal half-width satisfies $f(h)/F(h) = 2/\sigma$ (~70% coverage, much narrower than 90–95% conformal intervals).
- **Development-phase weights** (recovered by least squares over 40 public leaderboard rows to within 0.005):
  $$\text{final} = 0.46743\,\mathrm{rel\_l2} + 0.10027\,\mathrm{tke} + 0.09420\,\mathrm{mvpe} + 0.09689\,\mathrm{time} + 0.24737\,\mathrm{sps} + 0.9119$$
- **Decision-phase score:** Unweighted arithmetic mean of the 5 channels.

### 2.3 Results (`submission_STACK.zip`, ~240 MB)
| Configuration / Phase | `rel_l2` | `tke` | `mvpe` | `time` | `sps` | **Combined** |
|---|---:|---:|---:|---:|---:|---:|
| Kit FNO Baseline | 94.17 | 74.03 | 92.84 | 92.66 | 14.08 | 72.65 |
| **Final Dev Banked** (`STACK`) | 93.977 | 78.623 | 93.244 | 90.771 | 39.558 | **80.081266** |
| **Decision Phase** (private data, same zip) | 91.158 | 59.882 | 91.598 | 78.952 | 53.847 | **75.087416** |

- Top-10 dev cutoff: `81.90124`; Top-50 dev cutoff: `80.58205`; Winner (`np-user` in retrained Decision Phase): `82.9555`.
- **Oracle bound:** Even with mathematically perfect uncertainty bands on our forecast, dev score would reach `81.73` (< top-10 cutoff), proving the **point forecast** (not bounds) was the bottleneck.

### 2.4 Final Pipeline Architecture (`part_a/shipped/submission.py`)
1. **Point Forecast:** Official FNO3d backbone (`201.4 MB` fp16) fine-tuned on `train_real` with $L = \mathrm{rel\_l2} + w\,\mathrm{tke\_rel\_l2}$ ($w \in [0.05, 0.15]$, LR $10^{-5}$ to $3 \times 10^{-6}$), combined via **weight-space model soup** (explicitly averaging the 16 complex spectral tensors as complex numbers).
2. **TKE Head (`_tke/`):** Small auxiliary network restoring lost fluctuation energy (fine-tuned FNO retains ~74% of true TKE; missing TKE is 97.5% spatial shape). Worth `+2.2` `tke`.
3. **Time-Constant Bias Correction (`build_tmean.py`):** Adds time-mean residual correction; algebraically preserves `tke` (`+0.000000` change) while lifting `mvpe` (`+0.27`).
4. **Decoupled Uncertainty Pipeline (`~42 MB` U-Nets + LUT):** U-Net takes 80 channels (20 input + 20 forecast frames for $u,v$) $\rightarrow$ predicts residual magnitude $s(x)$ and center shift $c(x)$. $s(x)$ indexes a 24-bin empirical lookup table (calibrated to live error scale, narrowed by `0.80`) to emit $[\hat{y} + \alpha c - h, \hat{y} + \alpha c + h]$. Leaves `prediction` bit-identical (`rel_l2`, `tke`, `mvpe` unaffected).
5. **Engineering:** Uncompressed archive + direct device load (`7.8 s` runtime); `145 s` clock guard from import with persistence fallback if triggered.

### 2.5 Key Negative Results & Measurement-Operator Argument
Let $q$ be the true 3-D flow and $y = M(q) + \varepsilon$ the 2-D PIV slice + ~2.8% noise:
- **Divergence-free projection (`−9 pts`):** $\partial u/\partial x + \partial v/\partial y = -\partial w/\partial z \neq 0$; 45% of PIV fluctuation energy is non-solenoidal (measured $|\mathrm{div}| = 0.00677$ vs forecast $0.00599$).
- **2-D vorticity-transport loss (no gain):** Explains only $R^2 = 0.044\text{–}0.115$ of observed $\partial\omega/\partial t$.
- **POD / Spectral / Wiener filtering (no gain):** Discarded tail has lag-1 spatial correlation `0.75` and temporal `0.79`; 225–364 modes needed for 99% energy (removes turbulence, not noise).
- **Wrong proxy dataset trap:** Public HuggingFace RealPDEBench copy had different grid/masks/Re/spread (`1.3%` vs `47%` in competition `train_real`), invalidating 6 early local proxies.
- **Other closed directions:** Learned per-element bounds head overfit (`−1.0 pt`); 24 $\rightarrow$ 4096 LUT bins (`+0.008`); U-Net forecaster (`−16%`); MWT (`−60%`); joint sim+real & sim pretraining (no gain); cross-architecture ensemble (blocked by 256 MB cap); learned forecast center shift (`tke −2.5`); CUDA graphs (no effect, batch 48 optimal).
- **HiPC 2026 SRS Paper (`part_a/hipc_srs/`):** Submitted 1 Oct 2026; not accepted (Nov 2026), source & measurements remain reusable.

---

## 3. Part II Summary — Aurora from Scratch in JAX (`part_b`)

### 3.1 Testbed: 2-D Kolmogorov Flow & Solver (`src/kolmogorov/`)
- **PDE:** $\partial_t \omega + \mathbf{u}\cdot\nabla\omega = \nu\nabla^2\omega - \alpha\omega - A k_f \cos(k_f y)$ on $[0, 2\pi)^2$ periodic domain ($\alpha = 0.1$), regimes defined by $(\mathrm{Re}, k_f)$.
- **Solver (Stage 1):** Pseudo-spectral JAX (`float64`), 2/3 dealiasing, Lawson integrating-factor RK4.
  - Energy budget residual $\le 1.7 \times 10^{-9}$; enstrophy residual $\le 1.1 \times 10^{-9}$; temporal order `3.998–4.015`.
  - Forward-cascade spectral slope at $\mathrm{Re}=1000$: `−4.38 ± 0.03`.
  - Largest Lyapunov exponents: `0.39` ($\mathrm{Re}=100$), `0.47` ($\mathrm{Re}=300$), `0.57` ($\mathrm{Re}=1000$).
  - Grid convergence rule ($10^{-3}$ doubling threshold): `128²` ($\mathrm{Re}=100$), `256²` ($\mathrm{Re}=300$), `512²` ($\mathrm{Re}=1000$).
- **Datasets (`src/kdata/`, saved after 50-unit spin-up for 100 units at $\Delta t = 0.2$, 501 frames of `(u, v, p, ω)`):**
  - `acc_v1`: $\mathrm{Re} \in \{100, 300, 1000\}, k_f=4$, 8 trajs each at `64²` & `128²`.
  - `e1_v1`: 326 trajectories across 33 regimes ($\mathrm{Re} \in \{125,160,200,250,350,450,560,700\} \times k_f \in \{3,4,5,6\}$ nested $2 \subset 8 \subset 32$, plus target $\mathrm{Re}=300, k_f=4$) at `64²`.
  - `e2f1_v1`: adds $\mathrm{Re}=30$ and $\mathrm{Re}=3000$.
  - *Reproducibility note (Stage 2):* Chaos amplifies rounding differences by $\sim e^{28}$ over Re 1000 spin-up; bitwise trajectory regeneration requires **single-threaded XLA CPU** execution.

### 3.2 Model Architecture (`src/aurora/`, `5,106,688` params, ~1.3 GFLOP/pass)
- **Inputs/Outputs:** Two snapshots $X(t-\Delta t), X(t)$ of 4 normalized fields `(u, v, p, ω)` on `64×64` $\rightarrow$ predicts residual $\Delta$ so output $= X(t) + \Delta$ (heads zero-initialized $\Rightarrow$ persistence at step 0).
- **Spectral Levels (`levels.py`):** Splits each field via FFT into $C=5$ octave bands ($\|k\|_\infty \in [0,2),[2,4),[4,8),[8,16),[16,32)$ at `64²`; reconstructs to `1.9e-14`).
- **Embed (`patches.py`, `embed.py`, `encodings.py`):** `4×4` patches (`T=256`), per-variable linear embed summed over variables, position/area/level encodings, two snapshots summed with learned `frame[0/1]` vectors. *(Known limitation: symmetric sum erases frame order.)*
- **Perceiver (`perceiver.py`):** Compresses $C$ spectral levels $\rightarrow L=3$ latent levels (`D=64`, 4 heads) and decodes back.
- **Backbone (`backbone.py`, `swin.py`):** 3-stage Swin3D U-Net (`3×16×16` $\rightarrow$ `3×8×8` $\rightarrow$ `3×4×4` and back; widths `64, 128, 256`; depths `(2,2,2)/(2,2,2)`; heads `(2,4,8)`; windows `3×4×4`, periodic wrap-around shifts `(0,2,2)`). Matches Microsoft Aurora block to `2.8e-7` (fp32) and backbone to `3.1e-16` (fp64). 67% of params live in the deepest stage.
- **AdaLN:** Conditions every Swin block on lead-time encoding of $\Delta t$.
- **Extensions:** Optional `rel_pos_bias`, `qk_norm`, `LoRA` (`rank=4`, `43,008` params = `0.84%`), and `derive_from_omega` (E11).

### 3.3 Stages 1–12 & Harness (`src/aurora/harness.py`, `137` CPU tests)
- **Harness:** Config-driven (`experiments/run.py`), SHA-256 config hash, mechanically blocks runs without a written `prediction` or with target regime leakage into training splits.
- **Key Stage Findings:**
  - **Stage 4 (Perceiver):** Failed at 6k steps, **met** at 192k steps (32×) with cosine LR decay (`0.008/0.002/0.001/0.001` rel error at $C=3,5,6,8$).
  - **Stage 9 (Pushforward):** Failed at 3k steps, **met** in E4 at 10k steps across 3 seeds (`−45% / −47%` 50-step drift at matched compute).
  - **Stage 10 (LoRA):** Not met (`20%` bar too high once base is well-trained; LoRA helps strongly only when base is systematically wrong, e.g. `−71%` at $\mathrm{Re}=30$).
  - **Stage 12 (Speed):** Step is host/launch-bound (`~6 TFLOP/s` on lab GPU). Using `lax.scan` over 50 steps + on-device batching gives **2.07×** speedup over E-run loop and **1.52×** over PyTorch + CUDA graphs. TF32 breaks 3 fp32 gates; always use `JAX_DEFAULT_MATMUL_PRECISION=highest`.

### 3.4 Experiment Findings (E1–E11, 291 Runs, Pre-registered Predictions)
- **E1 (Volume vs Diversity, 57 runs, `n ∈ {2,8,32} × T ∈ {32,64,128}`):**
  - Pretraining halves 1-step error everywhere (`0.150` scratch $\rightarrow$ `0.076–0.087`, `41.8–49.8%` advantage).
  - Neither regime diversity (`−3.4 pts` from 2$\rightarrow$32) nor trajectory volume (`+1.4 pts` from 32$\rightarrow$128) moves fine-tuned accuracy at fixed 20k+2k compute.
  - Zero-shot depends on **nearest-neighbor distance in $k_f$**, not regime count (`0.080–0.089` for $n=32$ which includes $k_f=4$, vs `0.184–0.190` for $n=2,8$).
  - **Rollout reversal:** Fine-tuned models drift **51–123% more** than scratch over 20 steps because predicted amplitude blows up to `2.7–3.8×` truth by step 20 (all models lose chaotic phase tracking by step 15–17).
- **E2 + E2 F1 (Heterogeneous Fusion, 60 runs):**
  - Simple **pad-and-mask** beats Perceiver on upsampled resolution source by **23%** (and **7–10%** at $\mathrm{Re}=30/3000$ in F1); fusion degrades Perceiver even on unchanged-format sources (`13–39%` originally). Per-source encoders help low-Re source in F1 (`34–45%`).
- **E3 (OOD Transfer, 33 runs):**
  - Pretrained on $\mathrm{Re} \in [125,250] \times k_f \in \{3..6\}$, tested up to $\mathrm{Re}=700$ (`2.8×` band max). Zero-shot degrades slowly (`0.30× → 0.41×` persistence); fine-tuned advantage stays `36–41%` at all distances. Having $k_f=4$ beats enclosing $\mathrm{Re}$ without $k_f=4$.
- **E4 (Component Ablations, 27 runs):**
  - Pushforward cuts 50-step drift `45–47%` at matched compute (costs `21.5%` 1-step error); depth `6→12→24` changes 1-step error `+9.8%, 0%, −6.7%`; MAE does **not** blow up across 3 seeds (overturning single-seed Stage 8); shifted windows help modestly; latent count $L$ has no clear effect.
- **E5 (Scarce Target Data & LoRA, 39 runs):**
  - Pretraining advantage shrinks from **41%** (1 target traj) to **5%** (6 target trajs). Zero-shot is already within `6%` of full fine-tuning; LoRA (`r=4`) gains `≤ 1.7%` (full `≤ 5.3%`).
- **E6 + F1 (Sim2Real on Part I RealPDE Foil, 15+ runs):**
  - Scratch Aurora on 65 real trajectories reaches `rel_l2` subscore `94.71` (within `0.8` of fine-tuned FNO `95.47`, despite 2 input frames vs FNO's 20).
  - Simulation pretraining + 2k fine-tune is `21–23%` worse; given scratch's full 22k real steps (F1), pretrained matches scratch (`+0.4±1.8%` / `+2.0±0.9%`), yielding **zero net benefit** from simulation pretraining here.
- **E7–E9 (Window Attention, 30 runs):**
  - `rel_pos_bias`: `−6.9% ± 0.7%` 1-step (`+0.27%` params); `qk_norm`: `−7.3% ± 0.7%` 1-step (fixes near-uniform fine-stage / one-hot coarse-stage attention); combined (`E9`): **`−8.9% ± 0.4%`** (0.136 vs 0.150), gains fade to ~0 by rollout step 30.
- **E10 (Diagnostics of E1 Checkpoints, 0 training runs):**
  - $\omega$ holds **62–76%** of 1-step error; error lives in small scales (`<1%` of signal for $|k|\le 4$, exceeds signal for $|k|\ge 18\text{–}24$).
  - Output heads are converged (`<0.1%` exact least-squares refit gain).
  - Scratch overfits/memorizes (`32×` eval/train MSE ratio vs `1.2×` for pretrained).
  - Predicted velocity is `9–15%` divergent; $\omega$ disagrees with $\nabla \times \mathbf{u}$ by `10–17%`.
- **E11 (Predict $\omega$ Only, Derive $u,v,p$ via Exact Spectral Operators, 9 runs):**
  - Enforces $\nabla \cdot \mathbf{u} = 0$ and curl consistency to float32 round-off (`0.140 → 6e-7`), **7% faster** training, pressure error **−38%**, velocity **−5 to −7%**.
  - **Loss over all 4 derived fields (`W`):** 20-step drift **`−12.6% ± 2.3%`** (best overall on E1 scratch task, beating pushforward), 1-step `−3.7%`.
  - **Loss on $\omega$ only (`WO`):** 1-step **`−8.7% ± 1.1%`** (`0.137`), but 50-step drift `+9.8%`.

---

## 4. Carry-Over Protocol & Infrastructure Rules (`part_b/project_memory.md` §2–§3)

1. **Disjoint splits by regime, never by sample:** In-sample fits over-predict (~2×); correlated trajectory frames leak memorization.
2. **Pre-register predictions in writing (in git) before running:** Never erase or explain away misses; keep dated amendments alongside original verdicts.
3. **Use $\ge 3$ seeds and paired controls:** Single-seed leads (Stage 8 MAE, Stage 9 pushforward) repeatedly failed to replicate.
4. **Separate tracking from amplitude in rollouts:** Chaotic trajectories decorrelate in ~15–17 steps; check amplitude growth alongside L2 drift.
5. **Verify data obeys physics before hard-coding constraints.**
6. **Lab VM rules (if used again):** Idle cards only (`<85°C`, exclude card 0), launch via `glane3.sh` (skips `~/.bashrc` `CUDA_VISIBLE_DEVICES=0`), unset `LD_LIBRARY_PATH`, set `JAX_DEFAULT_MATMUL_PRECISION=highest`, scratch under project dir (never `/tmp`), sync git via Mac.

---

## 5. Open Directions & Next Proposals Left by UGP-1 (Starting Points for UGP-2)

From `final_combined/UGP_Final_Report.md` §24 and `part_b/FINAL_REPORT.md` Appendix D:

1. **Ordered-History Encoder (Immediate Priority):**
   - Replace symmetric two-frame token sum with separate projections of $X(t)$ and $X(t) - X(t-\Delta t)$ (or concatenated temporal patch projection), retaining current-frame residual + adding a temporal-swap gate.
   - Follow with a 2-frame vs 20-frame history-length ablation against FNO's 20-frame input budget.
2. **Boundary-Aware Local Residual Spatial Branch (for RealPDE / non-periodic PIV):**
   - Parallel small spatial conv encoder/decoder with non-periodic padding exchanging multi-scale features with Swin, zero-initialized output residual, **without** enforcing 2-D incompressibility on $(u, v)$. Compare against replacing FFT spectral bands with a spatial multiscale pyramid.
3. **Extending Physics-Consistent Prediction (E11 follow-ups):**
   - Combine `derive_from_omega` (E11) with pushforward and/or E9 attention (`rel_pos_bias + qk_norm`).
   - Test loss weighting between E11 `W` (all fields, best rollout) and `WO` ($\omega$-only, best 1-step), or high-$k$ spectral weighting targeting the small-scale error found in E10.
4. **Decoupling Diversity, Distance, and Compute in Pretraining:**
   - Distance-matched 32-regime vs 2-regime E1 control with pretraining steps scaled by data volume.
   - Downward-in-Re and explicit $k_f$-distance arms for E3; wider resolution gap and unseen test format for E2.
5. **Rollout-Preserving Fine-Tuning:**
   - Fine-tuning recipes (e.g., pushforward during fine-tuning) that prevent the `2.7–3.8×` amplitude blow-up seen in E1/E3 rollouts, scored with decoupled tracking + amplitude metrics.
