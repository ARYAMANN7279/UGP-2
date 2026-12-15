"""Stage 4 checks: the time-scale hook is inert at zero, and subset adaptation moves only its parameters."""
import os, sys
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import jax, jax.numpy as jnp, numpy as np
from c22 import jax_lpv

r, n_phi, dt = 6, 2, 0.1
params = jax.vmap(lambda s: jax_lpv.init_params(jax.random.PRNGKey(s), r, n_phi, 3, True))(jnp.arange(2))
rng = np.random.default_rng(0)
phi = rng.normal(size=(70, n_phi)).astype(np.float32) * 0.5
truth = dict(jax.tree_util.tree_map(lambda x: x[0], params), log_tau=jnp.array(0.15), mu_b=jnp.full(r, 0.2))
z = np.asarray(jax_lpv.rollout(truth, jnp.asarray(rng.normal(size=(1, r)), jnp.float32), jnp.asarray(phi[None]), dt))[0]

# 1. log_tau = 0 gives the same rollout as no log_tau.
p0 = jax.tree_util.tree_map(lambda x: x[0], params)
a = jax_lpv.rollout(p0, jnp.asarray(z[:1]), jnp.asarray(phi[None, :21]), dt)
b = jax_lpv.rollout(dict(p0, log_tau=jnp.array(0.0)), jnp.asarray(z[:1]), jnp.asarray(phi[None, :21]), dt)
assert float(jnp.abs(a - b).max()) == 0.0

def hind_loss(p):
    preds = jax_lpv.predict(p, jnp.asarray(z[:1]), jnp.asarray(phi[None]), dt)
    return float(jnp.mean((preds[:, 0, :-1] - z[1:]) ** 2))

before = hind_loss(params)
for arm, keys in jax_lpv.SUBSET_ARMS.items():
    out = jax_lpv.adapt_subset(params, z, phi, arm, dt=dt)
    for k, v in params.items():
        same = bool(jnp.all(out[k] == v))
        assert same == (k not in keys), (arm, k)
    after = hind_loss(out)
    print(f"{arm}: hindcast mse {before:.4g} -> {after:.4g}", "log_tau" in out and np.round(np.asarray(out["log_tau"]), 3))
    assert after < before, arm
print("ok")
