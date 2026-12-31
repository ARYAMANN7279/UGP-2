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
