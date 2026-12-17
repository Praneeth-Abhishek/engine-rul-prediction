"""Feature engineering.

1. Operating-regime normalization: FD002/FD004 mix 6 flight conditions (altitude, Mach,
   throttle). Sensor readings depend strongly on the condition, so each reading is
   standardized with the mean and std of its own regime. This leaves the degradation trend.
2. Sensors that carry no information (constant within every regime) are dropped.
3. Per-engine time-series features: rolling means, rolling std, and the rolling slope
   (rate of degradation), computed from each engine's history only (no look-ahead).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import SENSORS

WINDOWS = (10, 30)
SLOPE_WINDOW = 30
MIN_STD = 1e-6


def regime_key(df: pd.DataFrame) -> pd.Series:
    """Operating regime from the rounded operating settings (altitude, Mach, TRA)."""
    return (
        df["op1"].round().astype(int).astype(str)
        + "_" + (df["op2"] * 100).round().astype(int).astype(str)
        + "_" + df["op3"].round().astype(int).astype(str)
    )


@dataclass
class FeatureBuilder:
    windows: tuple[int, ...] = WINDOWS
    slope_window: int = SLOPE_WINDOW
    sensors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        regimes = regime_key(df)
        all_sensors = list(SENSORS)
        grouped = df[all_sensors].groupby(regimes)
        self.stats = {
            "mean": grouped.mean(),
            "std": grouped.std().fillna(0),
            "global_mean": df[all_sensors].mean(),
            "global_std": df[all_sensors].std().fillna(0),
        }
        # keep sensors that vary within at least one regime
        self.sensors = [s for s in all_sensors if (self.stats["std"][s] > 1e-4).any()]
        self.feature_names = list(self.transform(df.head(50)).columns)
        return self

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        regimes = regime_key(df)
        mean = self.stats["mean"].reindex(regimes)[self.sensors]
        std = self.stats["std"].reindex(regimes)[self.sensors]
        # regimes not seen in training fall back to global statistics
        mean = mean.fillna(self.stats["global_mean"][self.sensors])
        std = std.fillna(self.stats["global_std"][self.sensors])
        values = df[self.sensors].to_numpy() - mean.to_numpy()
        values = values / np.maximum(std.to_numpy(), MIN_STD)
        return pd.DataFrame(values, columns=self.sensors, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["unit", "cycle"])
        norm = self.normalize(df)
        groups = norm.groupby(df["unit"])
        parts = [norm.add_suffix("_now")]

        for w in self.windows:
            roll = groups.rolling(w, min_periods=1)
            parts.append(roll.mean().reset_index(level=0, drop=True).add_suffix(f"_mean{w}"))
        w0 = self.windows[0]
        std = groups.rolling(w0, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
        parts.append(std.add_suffix(f"_std{w0}"))
        parts.append(self._slopes(norm, df["unit"], df["cycle"]))

        out = pd.concat(parts, axis=1).loc[df.index]
        out.insert(0, "cycle", df["cycle"])
        return out

    def _slopes(self, norm: pd.DataFrame, unit: pd.Series, cycle: pd.Series) -> pd.DataFrame:
        """Least-squares slope over the last `slope_window` cycles, vectorized via rolling
        moments: slope = cov(x, t) / var(t)."""
        w = self.slope_window
        t = cycle.astype(float)
        frame = norm.copy()
        frame["_t"] = t
        frame["_tt"] = t * t
        for s in self.sensors:
            frame[f"_xt_{s}"] = norm[s] * t
        m = frame.groupby(unit).rolling(w, min_periods=3).mean().reset_index(level=0, drop=True)
        var_t = m["_tt"] - m["_t"] ** 2
        slopes = {}
        for s in self.sensors:
            cov = m[f"_xt_{s}"] - m[s] * m["_t"]
            slopes[f"{s}_slope{w}"] = (cov / var_t.where(var_t > 0)).fillna(0)
        return pd.DataFrame(slopes, index=norm.index)


def last_cycle(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of each engine's last recorded cycle."""
    return df["cycle"] == df.groupby("unit")["cycle"].transform("max")
