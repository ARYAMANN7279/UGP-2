"""Stage 26 controls: same start and integrator as the structured model, comparable size, finite training."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c22 import jax_lpv as J  # noqa: E402

r, key, rng = 30, jax.random.PRNGKey(1), np.random.default_rng(0)
size = lambda p: sum(int(np.size(v)) for v in p.values())
s, free, mlp = J.init_params(key, r, 2, 6, True), J.init_control(key, r, 2, 6, "free"), J.init_control(key, r, 2, 6, "mlp")
z0 = jnp.asarray(rng.standard_normal((4, r)) / np.sqrt(r), jnp.float32)
phi = jnp.asarray(rng.uniform(-1, 1, (4, 12, 2)), jnp.float32)
# With the cubic term off, "free" must reproduce the structured model at initialisation (same vector field, same integrator).
nocubic = dict(s, beta_sat=jnp.array(-40.0))
d = float(jnp.abs(J.rollout(nocubic, z0, phi, 0.1) - J.rollout(free, z0, phi, 0.1)).max())
assert d < 1e-5, d
assert abs(size(mlp) / size(s) - 1) < 0.1, (size(mlp), size(s))
tgt = J.rollout(s, z0, phi, 0.1)
for kind in ("free", "mlp"):
    q = J.fit(np.asarray(z0), np.asarray(phi), np.asarray(tgt), r=r, n_quad=6, quad=True, seeds=[1, 2], epochs=3, lr=1e-3, dt=0.1, control=kind)
    a = J.adapt(q, np.asarray(rng.standard_normal((40, r)) * 0.1, np.float32), np.zeros((40, 2), np.float32), dt=0.1, steps=2)
    out = J.predict(a, z0, phi, 0.1)
    assert out.shape == (2, 4, 11, r) and np.isfinite(np.asarray(out)).all()
print("ok", {"structured": size(s), "free": size(free), "mlp": size(mlp)}, "init mismatch", d)

# The real forecast path (pipeline.forecast, plain and guarded) must run on the controls: Stage 26's first run
# trained them and then crashed here because the forecast read the input count from a structured-only parameter.
from c22 import pipeline as P  # noqa: E402
from c22.baselines import PODBasis  # noqa: E402
from c22.data import CaseTrajectory  # noqa: E402

ny = nx = 6
nt = 220
t = np.arange(nt) * 0.1
case = CaseTrajectory("a30", "f0p2", 30.0, 0.2, rng.standard_normal((nt, ny, nx)), rng.standard_normal((nt, ny, nx)),
                      30 - 5 * np.sin(2 * np.pi * 0.2 * t), -10 * np.pi * 0.2 * np.cos(2 * np.pi * 0.2 * t),
                      np.zeros((nt, 51)), np.zeros((nt, 51)))
modes = np.linalg.qr(rng.standard_normal((2 * ny * nx, r)))[0]
basis = PODBasis(np.zeros(2 * ny * nx), modes, np.ones(r))
for kind in ("free", "mlp"):
    q = J.fit(np.asarray(z0), np.asarray(phi), np.asarray(tgt), r=r, n_quad=6, quad=True, seeds=[1, 2], epochs=1, lr=1e-3, dt=0.1, control=kind)
    assert P.n_phi_of(q) == 2, (kind, P.n_phi_of(q))
    for arm in ("plain", "guarded"):
        out = P.forecast(q, basis, 1.0, case, 0, 0.1, adapt=arm)
        assert len(out) >= 1 and np.isfinite(np.asarray(out[0][0])).all(), (kind, arm)
print("ok forecast path", "n_phi structured", P.n_phi_of(J.init_params(key, r, 2, 6, True)))
