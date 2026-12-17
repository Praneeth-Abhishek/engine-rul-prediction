import numpy as np
import pandas as pd

from engine_rul.features import FeatureBuilder, last_cycle, regime_key


def test_constant_sensors_are_dropped(fleet):
    fb = FeatureBuilder().fit(fleet)
    assert "T2" not in fb.sensors and "P2" not in fb.sensors
    assert "T50" in fb.sensors


def test_regime_normalization_removes_operating_condition_offsets(multi_regime_fleet):
    fb = FeatureBuilder().fit(multi_regime_fleet)
    norm = fb.normalize(multi_regime_fleet)
    by_regime = norm["Nf"].groupby(regime_key(multi_regime_fleet)).mean()
    assert np.allclose(by_regime.to_numpy(), 0, atol=1e-6)
    assert regime_key(multi_regime_fleet).nunique() == 3


def test_features_use_only_past_data(fleet):
    """Truncating an engine's history must not change features of earlier cycles."""
    fb = FeatureBuilder().fit(fleet)
    full = fb.transform(fleet)
    cut = fleet[~((fleet["unit"] == 1) & (fleet["cycle"] > 50))]
    part = fb.transform(cut)
    idx = fleet[(fleet["unit"] == 1) & (fleet["cycle"] <= 50)].index
    pd.testing.assert_frame_equal(full.loc[idx], part.loc[idx])


def test_slope_detects_rising_sensor(fleet):
    fb = FeatureBuilder().fit(fleet)
    X = fb.transform(fleet)
    end = last_cycle(fleet).loc[X.index]
    assert X.loc[end, "T50_slope30"].mean() > 0
    assert abs(X.loc[end, "Nf_slope30"].mean()) < X.loc[end, "T50_slope30"].mean()


def test_feature_names_match_transform(fleet):
    fb = FeatureBuilder().fit(fleet)
    assert list(fb.transform(fleet).columns) == fb.feature_names
    assert not fb.transform(fleet).isna().any().any()
