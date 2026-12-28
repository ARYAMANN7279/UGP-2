"""Stage 23 (technique #15-lite): horizon-dependent shrinkage of the forecast fluctuation toward the given-frames mean.

If the shedding phase is unpredictable, the MSE-optimal forecast is the conditional mean, which has a smaller amplitude than
any single trajectory. Test: pred' = m + s(h) * (pred - m), m = mean of the 70 given frames, s(h) = exp(-h/tau) clipped to [smin,1].
Fit tau on one fold, evaluate on the others. No retraining. Reads saved forecasts (results/stageN/*.preds.npz)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c22.data import load_cases_h5  # noqa: E402
from c22.metrics import compute_rollout_metrics, compute_train_velocity_mean  # noqa: E402

TRAIN = load_cases_h5(ROOT / "challenge_2_2/data/Challenge2_2_train.h5")
MEAN = compute_train_velocity_mean(TRAIN)
BY_NAME = {f"{c.alpha_name}_{c.freq_name}": c for c in TRAIN.values()}


def items(npz, tag_prefix):
    z = np.load(npz, allow_pickle=True)
    out = []
    for k in z.keys():
        arm, rest = k.split("|")
        if arm != tag_prefix:
            continue
        name, w = rest.split("@"); w = int(w); c = BY_NAME[name]
        out.append((name, w, z[k].astype(np.float64), c))
    return out


def shrink(pred, c, w, tau, smin):
    m_u = c.ux[w:w + 70].mean(0); m_v = c.uy[w:w + 70].mean(0)
    h = np.arange(pred.shape[1])
    s = np.clip(np.exp(-h / tau), smin, 1.0)[:, None, None] if np.isfinite(tau) else 1.0
    return m_u + s * (pred[0] - m_u), m_v + s * (pred[1] - m_v)


def nmse(its, tau, smin):
    e = []
    for name, w, p, c in its:
        u, v = shrink(p, c, w, tau, smin)
        e.append(compute_rollout_metrics(u, v, c.ux[w + 70:w + 200], c.uy[w + 70:w + 200], *MEAN)["mean_nmse"])
    return float(np.mean(e))


if __name__ == "__main__":
    sets = {
        "a30_seeds1 (stage14)": ("results/stage14/stage14_lowfreq_a30.preds.npz", "guarded"),
        "a30_seeds2 (stage14)": ("results/stage14/stage14_seeds_lowfreq_a30.preds.npz", "guarded"),
        "a25_seeds1 (stage16)": ("results/stage16/stage16_spec_lowfreq_a25.preds.npz", "guarded"),
        "a25_seeds2 (stage16)": ("results/stage16/stage16_spec_seeds_lowfreq_a25.preds.npz", "guarded"),
    }
    data = {k: items(ROOT / p, arm) for k, (p, arm) in sets.items()}
    taus = [np.inf, 400, 200, 120, 80, 50, 30]
    print("tau      " + "  ".join(f"{k[:14]:>14s}" for k in data))
    for t in taus:
        print(f"{t:<8}" + "  ".join(f"{nmse(v, t, 0.0):14.4f}" for v in data.values()))
