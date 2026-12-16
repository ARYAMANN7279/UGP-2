"""Stage 5 guard: fires only on a forecast that outgrows the hindcast, and swaps in plain for that seed only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c22.guard import finite_seeds, guard_fires, guarded  # noqa: E402


def _osc(amp, n, r=4, phase=0.0):
    t = np.arange(n)[:, None]
    return amp * np.sin(0.3 * t + phase + np.arange(r)[None]) + 2.0  # offset: the guard must centre on zbar


def test_guard():
    hind = _osc(1.0, 70)
    ok, big, mild = _osc(1.0, 130, phase=1.0), _osc(4.0, 130), _osc(1.4, 130)
    z_adapt = np.stack([ok, big, mild])
    z_plain = np.stack([ok * 0, ok * 0 + 7, ok * 0 + 9])
    assert guard_fires(hind, z_adapt).tolist() == [False, True, False]
    z, fired = guarded(hind, z_plain, z_adapt)
    assert fired.tolist() == [False, True, False]
    assert np.array_equal(z[0], ok) and np.array_equal(z[1], z_plain[1]) and np.array_equal(z[2], mild)
    # A NaN forecast must fire too (NaN > x is False), and finite_seeds must flag it.
    nan = ok.copy(); nan[50:] = np.nan
    assert guard_fires(hind, np.stack([ok, nan])).tolist() == [False, True]
    z, _ = guarded(hind, np.stack([ok, ok * 0]), np.stack([ok, nan]))
    assert np.isfinite(z).all()
    assert finite_seeds(np.stack([ok, nan])).tolist() == [True, False]
    print("ok")


if __name__ == "__main__":
    test_guard()
