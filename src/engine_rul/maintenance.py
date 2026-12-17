"""Turning RUL predictions into maintenance decisions.

Compares two strategies on run-to-failure engines the model never saw in training:

* Fixed-interval (time-based) maintenance: remove every engine at the same cycle count,
  set to the shortest life seen in the training fleet, so no engine should fail in service.
* Predictive (condition-based) maintenance: inspect every `interval` cycles and remove the
  engine once its predicted RUL drops to `threshold` cycles or below.

The key numbers are in-service failures (must be zero) and how much of each engine's
useful life is actually used before removal.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

RED = 30     # predicted RUL at or below this: ground for maintenance
AMBER = 60   # plan maintenance soon


def status(pred_rul: float) -> str:
    if pred_rul <= RED:
        return "Remove"
    if pred_rul <= AMBER:
        return "Plan"
    return "Serviceable"


@dataclass
class PolicyResult:
    strategy: str
    engines: int
    failures: int
    avg_wasted_cycles: float
    life_used_pct: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _summarize(strategy: str, lives: np.ndarray, removal: np.ndarray) -> PolicyResult:
    """`removal` is the removal cycle per engine, or NaN if it ran to failure."""
    failed = np.isnan(removal)
    used = np.where(failed, lives, removal)
    wasted = lives - used
    return PolicyResult(
        strategy=strategy,
        engines=len(lives),
        failures=int(failed.sum()),
        avg_wasted_cycles=round(float(wasted.mean()), 1),
        life_used_pct=round(float(100 * used.sum() / lives.sum()), 1),
    )


def fixed_interval(lives: pd.Series, removal_cycle: int) -> PolicyResult:
    lives_arr = lives.to_numpy(dtype=float)
    removal = np.where(lives_arr > removal_cycle, float(removal_cycle), np.nan)
    return _summarize(f"Fixed interval ({removal_cycle} cycles)", lives_arr, removal)


def predictive(predictions: pd.DataFrame, threshold: float, interval: int = 10) -> PolicyResult:
    """`predictions` has columns unit, cycle, pred_RUL for full run-to-failure histories.
    An engine fails after its last recorded cycle unless it was removed earlier."""
    lives, removals = [], []
    for _, g in predictions.groupby("unit"):
        life = g["cycle"].max()
        checks = g[(g["cycle"] % interval == 0) & (g["cycle"] < life)]
        hit = checks[checks["pred_RUL"] <= threshold]
        lives.append(life)
        removals.append(float(hit["cycle"].iloc[0]) if len(hit) else np.nan)
    return _summarize(f"Predictive (RUL <= {threshold:g}, check every {interval})",
                      np.array(lives, dtype=float), np.array(removals))


def threshold_sweep(predictions: pd.DataFrame, thresholds=range(5, 65, 5), interval: int = 10):
    rows = []
    for t in thresholds:
        r = predictive(predictions, t, interval)
        rows.append({"threshold": t, "failures": r.failures, "life_used_pct": r.life_used_pct,
                     "avg_wasted_cycles": r.avg_wasted_cycles})
    return pd.DataFrame(rows)
