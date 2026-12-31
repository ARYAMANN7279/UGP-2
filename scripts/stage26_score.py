"""Stage 26: structured model vs its two controls, scored against the pre-registered claim rule.

Usage: python scripts/stage26_score.py results/stage26
Reads stage26_{a,b}_<splits>.json written by scripts/stage3_jax.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("galerkin_r30", "free_r30", "mlp_r30")
IN, OUT = ("near_resonance_f0p25", "freq_interp"), ("freq_extrap_f0p5", "lowfreq_a30")
d = Path(sys.argv[1])
res = {}
# stage26r_* (the control-only rerun) sorts after stage26_* and overrides its crashed control entries
for f in sorted(d.glob("stage26*_*.json")):
    seedset = f.name.split("_")[1]
    for split, cfgs in json.loads(f.read_text()).items():
        res.setdefault((seedset, split), {}).update(cfgs)


def get(seedset, split, cfg, arm):
    r = res.get((seedset, split), {}).get(cfg, {})
    if arm not in r:
        return float("nan"), "missing" if not r else r.get("error", "")[-80:]
    nonfinite = sum(sum(g[3]) for g in r.get("guarded", {}).get("guard_log", []))
    return r[arm]["ensemble"]["mean_nmse"], nonfinite


print(f"{'set':3s} {'split':22s} {'arm':8s} " + " ".join(f"{c:>14s}" for c in ARMS))
for split in IN + OUT:
    for s in ("a", "b"):
        for arm in ("plain", "adapted", "guarded"):
            row = [get(s, split, c, arm) for c in ARMS]
            print(f"{s:3s} {split:22s} {arm:8s} " + " ".join(f"{v:10.4f}{'':4s}" if np.isfinite(v) else f"{str(v):>14s}" for v, _ in row))
        print(f"{'':3s} {'':22s} {'nonfin':8s} " + " ".join(f"{str(get(s, split, c, 'guarded')[1]):>14s}" for c in ARMS))

wins, total, crashed = 0, 0, []
for split in OUT:
    for s in ("a", "b"):
        g = get(s, split, "galerkin_r30", "plain")[0]
        for c in ARMS[1:]:
            r = res.get((s, split), {}).get(c, {})
            if "plain" not in r and "every seed non-finite" in r.get("error", ""):
                v = float("inf")  # every seed diverged: a real divergence, so the control loses (pre-registered)
            elif "plain" not in r:  # the run crashed or never ran: no result, so it cannot count for either side
                crashed.append(f"{s}/{split}/{c}")
                continue
            else:
                v = r["plain"]["ensemble"]["mean_nmse"]  # a non-finite value here is a real divergence: the control loses
            total += 1
            win = bool(np.isfinite(g) and (not np.isfinite(v) or g < v))
            wins += win
            print(f"  {s} {split:18s} vs {c:8s}: structured {g:.4f}  control {v:.4f}  -> {'structured' if win else 'control'}")
verdict = "NOT EVALUABLE (runs crashed: " + ", ".join(crashed) + ")" if crashed else (
    "CLAIM HOLDS" if wins == total == 8 else "claim not shown")
print(f"\nclaim rule (structured beats both controls, plain arm, outside-range folds, both seed sets): {wins}/{total} -> "
      + verdict)
for split in IN:
    for s in ("a", "b"):
        g = get(s, split, "galerkin_r30", "plain")[0]
        print(f"in-range {s} {split}: control / structured = "
              + ", ".join(f"{c} {get(s, split, c, 'plain')[0] / g:.2f}" for c in ARMS[1:]))
