"""Utilities for the Challenge 2.2 LPV-Galerkin driver.

The method's code lives in the repository's `src/c22` package, which the experiments also use; this
module puts it on the path and exposes what the driver needs:

- data:      `load_cases_h5`, `load_grid_and_params` (read the challenge HDF5 files)
- model:     `fit_pod_basis` (POD), `train_config` (LPV port-Hamiltonian Galerkin ODE, JAX, 5 seeds),
             `forecast` (130-step rollout, optional per-case adaptation on the 70 given frames)
- recipe:    `make_forecasts` (periodic extrapolation, replay of a matching training run, or the model,
             per blind case, as `recipe.json` specifies)
- metrics:   `compute_train_velocity_mean`, `compute_rollout_metrics` (the official NMSE)
- output:    `write_submission_h5`, `validate_submission_h5` (the results file to send)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from c22.baselines import fit_pod_basis  # noqa: E402
from c22.data import load_cases_h5, load_grid_and_params  # noqa: E402
from c22.metrics import (  # noqa: E402
    compute_rollout_metrics,
    compute_train_velocity_mean,
    validate_submission_h5,
    write_submission_h5,
)
from c22.pipeline import CONFIGS, GUARD_LOG, forecast, make_forecasts, train_config  # noqa: E402

__all__ = [
    "GUARD_LOG",
    "CONFIGS", "compute_rollout_metrics", "compute_train_velocity_mean", "fit_pod_basis", "forecast",
    "load_cases_h5", "load_grid_and_params", "make_forecasts", "train_config", "validate_submission_h5",
    "write_submission_h5",
]
