# Turbofan Engine Predictive Maintenance (RUL Prediction)

Predicting the **remaining useful life (RUL)** of turbofan engines from their sensor data, and
using those predictions to plan **condition-based maintenance** instead of fixed-interval removals.

Built on NASA's **C-MAPSS** turbofan degradation dataset: 709 simulated engines run to failure
for training and 707 test engines, under different flight conditions and fault modes
(HPC and fan degradation).

![Python](https://img.shields.io/badge/Python-3.12-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)

![Fleet health dashboard](docs/dashboard.png)

## Key results

**Prediction accuracy** on NASA's test engines (error in flight cycles):

| Dataset | Conditions | Fault modes | Random forest RMSE | Gradient boosting RMSE | Linear baseline RMSE |
|---|---|---|---|---|---|
| FD001 | 1 | HPC | 12.2 | 12.1 | 15.9 |
| FD002 | 6 | HPC | 13.0 | 13.4 | 16.6 |
| FD003 | 1 | HPC + fan | 12.9 | 12.3 | 16.6 |
| FD004 | 6 | HPC + fan | 14.2 | 12.9 | 19.1 |

These are in the range reported for deep-learning models in the C-MAPSS literature
(roughly 12–16 cycles RMSE on FD001), using classic machine learning plus physics-aware features.

**Maintenance impact** on held-out engines the model never saw (remove the engine when predicted
RUL ≤ 30 cycles, inspecting every 10 cycles):

| Dataset | Fixed-interval maintenance | Predictive maintenance | In-service failures |
|---|---|---|---|
| FD001 | 60.4% of engine life used | **90.1%** | 0 |
| FD002 | 63.1% | **89.5%** | 0 |
| FD003 | 59.3% | **90.5%** | 0 |
| FD004 | 52.3% | **91.1%** | 0 |

Predictive maintenance uses about **30% more of each engine's life** before removal, with no
engine failing in service. The fixed-interval baseline removes every engine at the shortest life
seen in the training fleet (a safe-life approach).

![Maintenance policy](reports/figures/maintenance_policy.png)

## How it works

1. **Data**: 21 sensor channels per flight cycle (temperatures, pressures, spool speeds, fuel flow,
   bleed) plus 3 operating settings (altitude, Mach number, throttle angle).
2. **Labels**: RUL counts down to failure. It is capped at 125 cycles, because early in life
   there is no visible wear to learn from (the standard "piecewise linear" target).
3. **Operating-regime normalization**: FD002/FD004 mix 6 flight conditions. Each reading is
   standardized against its own flight condition, which removes the condition effect and leaves
   the degradation trend.
4. **Feature engineering**: per engine, using only past data (no look-ahead): rolling means
   (10 and 30 cycles), rolling standard deviation, and the rolling slope of each sensor, i.e. how
   fast it is drifting. Sensors with no information are dropped automatically.
5. **Models**: Ridge regression baseline, random forest, and gradient boosting, split by engine so
   no engine is in both training and validation.
6. **Evaluation**: RMSE, MAE and NASA's **PHM08 score**, which penalizes late predictions (too much
   life predicted) more than early ones, since a late prediction means a possible in-service failure.
7. **Maintenance simulation**: replays each held-out engine's life, applies the removal rule at
   each inspection, and counts failures and unused life.

![Sensor drift](reports/figures/sensor_drift.png)
![Predicted vs true RUL](reports/figures/predicted_vs_true.png)
![Engine trajectories](reports/figures/engine_trajectories.png)

The most informative signals are the smoothed LPT outlet temperature (T50), bypass ratio (BPR) and
HPC outlet static pressure (Ps30), followed by engine age and the LPC/HPC outlet temperatures and
coolant bleeds. A degrading compressor needs more work, so hot-section temperatures and pressures
rise: this matches the simulated HPC degradation.

![Feature importance](reports/figures/feature_importance.png)

## Getting started

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # install dependencies
uv run rul download          # get the NASA C-MAPSS data (12 MB) into data/raw/
uv run rul report            # full analysis: compare models, simulate maintenance, charts,
                             # and the fleet health page (reports/fleet_health.html), ~90 s
uv run rul predict --top 10  # engines closest to removal, with maintenance status
uv run rul train --model gradient_boosting   # train and save another model
uv run rul evaluate          # score saved models on the test set
uv run pytest                # 18 tests (use synthetic data, no download needed)
```

## Project structure

```
src/engine_rul/
  data.py          download, load, RUL labels, engine-wise split
  features.py      regime normalization, rolling and slope features
  models.py        models, metrics (RMSE, PHM08 score), training, save/load
  maintenance.py   fixed-interval vs predictive maintenance simulation
  report.py        full analysis, charts, fleet health HTML page
  cli.py           `rul` command
reports/           results tables, charts and the fleet health page
tests/             unit tests on synthetic run-to-failure engines
```

## Limitations

- C-MAPSS is **simulated** data. Real engines add sensor faults, maintenance actions (washes,
  part replacements) and much less run-to-failure history.
- The maintenance comparison uses 20–52 held-out engines per dataset, and the removal threshold
  (30 cycles) and inspection interval (10 cycles) are illustrative, not optimized for a real
  operator's costs.
- Predicted RUL is capped at 125 cycles, so the model says "healthy" rather than giving long
  forecasts for new engines.

## Data source

A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", *International Conference on Prognostics and Health Management*, 2008.
NASA Prognostics Center of Excellence data repository.
