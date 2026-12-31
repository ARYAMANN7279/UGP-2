# Physics-structured vs physics-informed neural ODEs (note for Prof. Ranjan, 31 Dec 2026)

**Short answer.** A physics-informed neural ODE (PINODE) keeps a free neural network for the dynamics and *penalises* it in the
loss for violating a known equation. Our physics-structured neural ODE (PSNODE) has no equation in the loss: the physics is in the
*form* of the equation the network is allowed to be. So energy bookkeeping holds exactly for every value of the weights, before and
after training, at any angle or frequency, including ones never seen. PINODE needs the governing equation in a form you can evaluate
at sample states. PSNODE needs only data, plus knowledge of which structure the true equations have.

## 1. Our model

The flow is reduced to r = 30 POD coefficients z (99.9% of the fluctuation energy) and evolved by

    dz/dt = [J(phi) - L(phi) L(phi)^T + diag(mu(phi))] z + f(phi) + N(z) z - gamma |z|^2 z

where phi = (alpha, alphadot) is the known pitching motion. Every term is a learned function of phi, but each has a fixed form taken
from the Galerkin projection of the incompressible Navier-Stokes equations:

| Term | Form imposed | Physical meaning | What it guarantees |
| --- | --- | --- | --- |
| J(phi) z | J skew-symmetric (J = W - W^T) | convection / rotation between modes | z . Jz = 0: moves energy between modes, never creates it |
| N(z) z | quadratic, built from skew-symmetric factors | nonlinear advection (the u.grad u term) | z . N(z)z = 0 exactly, as in the projected Navier-Stokes |
| -L L^T z | positive semi-definite | viscous / turbulent dissipation | can only remove energy |
| mu(phi) z | bounded, abs(mu) <= 0.5 | energy production from the pitching (Hopf growth) | growth rate cannot run away |
| -gamma abs(z)^2 z | gamma > 0, integrated exactly | Stuart-Landau / Landau saturation | amplitude stays bounded |
| f(phi) | linear in phi | direct forcing by the moving body | none needed |

**Energy equation.** With E = abs(z)^2 / 2, the two skew terms drop out exactly, and

    dE/dt = -abs(L^T z)^2 + sum_i mu_i z_i^2 + z . f - gamma abs(z)^4 .

The quartic term wins at large abs(z), so every trajectory enters a bounded ball and stays there, for any input phi and any trained
weights. This is the Schlegel-Noack trapping argument for energy-preserving quadratic Galerkin models (Schlegel & Noack, JFM 2015),
here built into a neural ODE. Checked on the five trained seeds in our submission: the advection term satisfies
abs(z . N(z)z) / (abs(z) abs(N(z)z)) <= 1.7e-16, i.e. zero to machine precision, and gamma = 0.018-0.019 on every seed.

**What it does not guarantee.** Bounded is not the same as accurate. Holding out f = 0.5 and asking for it, one seed set gave
NMSE 0.025 and another 17 (FINDINGS.md, section 6). The trajectories stayed bounded but went to the wrong state. The structure
removes blow-up to infinity. It does not remove wrong dynamics.

## 2. PINODE (Sholokhov, Liu, Mansour & Nabi, Scientific Reports 13:10166, 2023)

- Autoencoder (x to z and back) plus a neural ODE dz/dt = h(z), where h is an unconstrained fully connected network.
- Loss = data terms (reconstruction, multi-step prediction) + a physics term at collocation states x_i. These are states chosen
  by the user, not necessarily observed. The term makes h agree with the known full equation dx/dt = F(x) pushed through the
  encoder: abs(h(enc(x_i)) - grad enc(x_i) F(x_i))^2. Here F must be evaluable at any sampled state, and the encoder Jacobian is needed.
- Physics is a soft constraint. It holds approximately, and only where collocation points were placed. No stability or
  boundedness guarantee is claimed.
- Tested on a lifted Duffing oscillator (2 latent dims in 128) and 1-D Burgers. Reported gains over pure data are about 5x with
  scarce data, 10x with noise and 200x far out of distribution (authors' numbers).

## 3. The difference, side by side

| | PINODE | PSNODE (ours) |
| --- | --- | --- |
| Where physics enters | loss (penalty) | architecture (form of the equation) |
| What you must know | the full governing equation F(x), evaluable at chosen states | only which structure F has: quadratic, energy-preserving advection, dissipation, saturation |
| Guarantee | approximate, where collocated | exact for every weight value: energy-neutral advection, bounded trajectories |
| Out of range | depends on collocation coverage | structure holds everywhere; accuracy still not guaranteed (Stage 26: a same-size black-box ODE was as accurate) |
| Cost | extra Jacobian and residual evaluations per step | none; the model is smaller (11k parameters per seed) |
| Can it learn unmodelled physics? | yes, the network is free | only within the imposed form |

**Why we chose structure here.** Our state is POD coefficients of a flow around a moving body. The governing equation in those
coordinates involves the moving boundary and is not available in a form we can evaluate at arbitrary states, so the collocation
term of PINODE cannot be written directly. The structural facts (quadratic advection that conserves energy, dissipation,
saturation near a Hopf bifurcation) survive the projection. That makes them the physics we can use with confidence.

The two ideas are not exclusive. A PINODE-style residual could be added to our model using the vorticity transport equation on
the grid, away from the body. That is a candidate extension.

## 4. Evidence: the controlled test (Stage 26)

We trained three models with the same data, integrator, loss, optimiser and 120 epochs, on four held-out folds at two seed
sets (5 seeds each), and wrote down beforehand what would count:

- **PSNODE** (ours, the structured model above);
- **unconstrained**: the same polynomial equation with every constraint removed (full matrices, no cubic term), started from
  the identical initial vector field;
- **black-box**: a neural ODE dz/dt = MLP(z, phi) with tanh layers and about the same number of parameters (11.6k vs 11.2k).

Forecast error (NMSE over 130 steps, lower is better), plain forecasts with no per-case adaptation:

| Held-out fold | Seeds | PSNODE | Unconstrained | Black-box |
| --- | --- | --- | --- | --- |
| near resonance f = 0.25 (in range) | A / B | **0.126 / 0.150** | diverged | 0.562 / 0.616 |
| frequency interpolation (in range) | A / B | 0.342 / 0.360 | diverged | **0.268 / 0.171** |
| f = 0.5 extrapolation (out of range) | A / B | 0.221 / 0.199 | diverged | **0.206 / 0.198** |
| slow pitching at 30 deg (out of range) | A / B | 0.577 / 0.643 | diverged | **0.484 / 0.597** |

What this shows:

1. **The constraints are what make the polynomial model work.** Removing them, with nothing else changed, made every seed blow up
   on every case. The energy structure is not decoration: without it this model class is unusable.
2. **It does not show that the structure is what makes the model generalise.** Our pre-set rule needed PSNODE to beat both controls
   in all 8 out-of-range comparisons. It beat the unconstrained model 4/4, but the black-box network matched or beat it 4/4
   (by 0.3% to 16%). A black-box model whose output is bounded by tanh layers is also stable here, for a different reason.
3. **PSNODE is clearly better near resonance** (4 to 4.5 times lower error), the in-range regime where the wake locks to the pitching.
4. **With per-case adaptation (what the submission uses) the picture is mixed:** at f = 0.5 the black-box model halves the error
   (0.017 vs 0.031 to 0.035); on slow pitching PSNODE is better (0.44 to 0.50 vs 0.79 to 0.96), where adapting the black-box model makes it worse.

So the honest claim is: structure buys guaranteed stability and interpretability (energy budget, growth and saturation terms you can
read off), and accuracy comparable to an equally sized black-box model, better near resonance and worse in some extrapolation cases.
Combining them, for example a structured core with a small bounded black-box correction, is the natural next test.

Earlier evidence, from Stage 3: removing only the quadratic advection (`linear_r30`) raised the held-out error from 0.230 to 0.667
(plain), and more modes with the same structure (r = 60) blew up at f = 0.5 (NMSE 148), so structure does not replace choosing the dimension.

## 5. Applications beyond the pitching airfoil

The model needs three things: (i) a few coherent structures carry most of the energy, (ii) the nonlinearity is quadratic and
energy-preserving, as for any incompressible convective flow, and (iii) a known, time-varying input drives the flow.

- **Aeroelastic flutter and buffet.** Limit-cycle oscillations born at a Hopf bifurcation, which is exactly our mu z - gamma abs(z)^2 z
  core. Data-driven normal-form models of flutter already exist (Lee et al., arXiv 2011.02041), and a 2025 transonic-buffet study
  identifies negative effective damping as the lock-in mechanism (arXiv 2510.22216).
- **Gust encounters.** Extreme vortex-gust / airfoil interactions, with gust size and position as the input (Fukami, Nakao & Taira, arXiv 2403.00263).
- **Flow control.** Actuated wakes for model-predictive control. The cylinder-wake reduced models with slowly varying forcing (arXiv
  2410.03330) and Galerkin models with actuation modes for LCO suppression have the same input-driven form. Bounded predictions matter
  most inside a controller.
- **Flapping-wing and fin propulsion.** A design space of kinematics, as in parametric LSTM models (Karbasian & van Rees, 2025).
  Our model generalises across kinematics through phi.
- **Flow-induced vibration.** Elastically mounted pitching wings (arXiv 2312.08561). Here the motion is no longer prescribed, so
  alpha would become a state coupled to the flow, a natural extension.
- **Climate and geophysical reduced models.** Quasi-geostrophic and Lorenz-type models have the same energy-preserving quadratic
  advection, so the same boundedness argument applies. This links to the compression/forecasting/sensing pipeline of the challenge.
- **Back to UGP-1 (RealPDE PIV wake).** The structure could replace the free network there. Caveat: those 2-D slices of a 3-D flow
  are about 45% non-solenoidal, so the energy argument is a modelling choice there, not an exact property of the data.

## Sources

- Sholokhov et al. 2023, PINODE: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10287651/
- Kaptanoglu et al. 2021, trapping SINDy (builds on Schlegel & Noack 2015): https://ar5iv.labs.arxiv.org/html/2105.01843
- Goyal, Pontes Duff & Benner, guaranteed stable quadratic models: https://arxiv.org/pdf/2308.13819v2.pdf
- Energy-preserving operator inference: https://arxiv.org/abs/2401.02889
- Flutter normal forms: https://arxiv.org/pdf/2011.02041 ; transonic buffet: https://arxiv.org/pdf/2510.22216
- Vortex gusts: https://arxiv.org/pdf/2403.00263 ; cylinder wake control: https://arxiv.org/html/2410.03330v1
- Actuated Galerkin LCO: https://par.nsf.gov/servlets/purl/10250502 ; flapping fins: https://vanreeslab.mit.edu/wp-content/papercite-data/pdf/karbasian-2025.pdf
- Pitching-wing flow-induced oscillations: https://arxiv.org/html/2312.08561v2
