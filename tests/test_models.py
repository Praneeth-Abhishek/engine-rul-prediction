import numpy as np
import pandas as pd
import pytest

from engine_rul import maintenance as mx
from engine_rul.data import split_units
from engine_rul.models import RULModel, evaluate, phm_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_phm_score_penalizes_late_predictions_more():
    early = phm_score([50], [40])   # predicted 10 cycles too few
    late = phm_score([50], [60])    # predicted 10 cycles too many
    assert late > early > 0
    assert phm_score([50], [50]) == 0


@pytest.mark.parametrize("name", ["linear", "random_forest", "gradient_boosting"])
def test_models_learn_degradation(fleet, name):
    fit, hold = split_units(fleet, holdout=0.25)
    model = RULModel.train(fit, "TEST", name)
    test = hold[hold["cycle"] <= hold.groupby("unit")["cycle"].transform("max") - 20]
    true_rul = hold.groupby("unit")["cycle"].max() - test.groupby("unit")["cycle"].max()
    result = evaluate(model, test, true_rul)
    assert result["rmse"] < 30            # far better than guessing
    assert result["engines"] == 3


def test_save_and_load(fleet, tmp_path):
    model = RULModel.train(fleet, "TEST", "linear")
    model.save(tmp_path)
    loaded = RULModel.load("TEST", "linear", tmp_path)
    pd.testing.assert_series_equal(model.predict_latest(fleet), loaded.predict_latest(fleet))


def test_maintenance_status():
    assert [mx.status(v) for v in (10, 30, 45, 100)] == ["Remove", "Remove", "Plan",
                                                         "Serviceable"]


def test_fixed_interval_policy():
    lives = pd.Series([100, 150, 200])
    r = mx.fixed_interval(lives, 120)
    assert r.failures == 1                          # the 100-cycle engine fails first
    assert r.life_used_pct == pytest.approx(100 * (100 + 120 + 120) / 450, abs=0.1)


def test_predictive_policy_removes_at_threshold():
    preds = pd.DataFrame({"unit": 1, "cycle": range(1, 101),
                          "pred_RUL": [100 - c for c in range(1, 101)]})
    r = mx.predictive(preds, threshold=30, interval=10)
    assert r.failures == 0
    assert r.avg_wasted_cycles == 30               # removed at cycle 70 of 100

    blind = preds.assign(pred_RUL=125)            # a model that never sees wear
    assert mx.predictive(blind, threshold=30).failures == 1
