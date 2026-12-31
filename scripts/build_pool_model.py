"""Assemble the v7 model file: the saved main model plus a pool of three low models (spectral weight 0.1, 0.3, 0.6).

Usage: python scripts/build_pool_model.py SPEC6_MODEL_PKL OUT_PKL
  weight 0.1 low model: results/submission/previous/v5_spec01_low/model.pkl  ("low")
  weight 0.3 low model: results/submission/model.pkl (v6)                    ("low", also the main model)
  weight 0.6 low model: SPEC6_MODEL_PKL (output of the Kaggle job ugp2-c22-driver-spec6, its "low")
"""
import json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # the pickles hold c22.baselines.PODBasis objects
spec6_path, out = Path(sys.argv[1]), Path(sys.argv[2])
v6 = pickle.loads((ROOT / "results/submission/model.pkl").read_bytes())
v5 = pickle.loads((ROOT / "results/submission/previous/v5_spec01_low/model.pkl").read_bytes())
s6 = pickle.loads(spec6_path.read_bytes())
assert v6["recipe"]["config_low"] == "galerkin_r30_spec3_dense" and v5["recipe"]["config_low"] == "galerkin_r30_spec_dense"
assert s6["recipe"]["config_low"] == "galerkin_r30_spec6_dense", s6["recipe"]["config_low"]
recipe = json.loads((ROOT / "challenge_2_2/LPVGalerkin/recipe_v7.json").read_text())
out.write_bytes(pickle.dumps({
    "recipe": recipe, "main": v6["main"], "low": v6["low"],
    "low_pool": [v5["low"], v6["low"], s6["low"]],
    "low_pool_configs": recipe["config_low_pool"],
}))
print("wrote", out, recipe["config_low_pool"])
