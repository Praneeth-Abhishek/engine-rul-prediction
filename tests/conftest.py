import numpy as np
import pandas as pd
import pytest

from engine_rul.data import SENSORS, add_rul


def make_fleet(n_units=12, seed=0, regimes=1):
    """Small synthetic run-to-failure fleet: a few sensors drift upward near end of life,
    so tests run without the NASA files and in CI."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(120, 200))
        for cycle in range(1, life + 1):
            regime = int(rng.integers(regimes)) if regimes > 1 else 0
            wear = max(0.0, (cycle - life * 0.4) / life) ** 2
            row = {"unit": unit, "cycle": cycle,
                   "op1": [0, 10, 20][regime], "op2": [0, 0.25, 0.7][regime], "op3": 100}
            for i, s in enumerate(SENSORS):
                base = 500 + 10 * i + 40 * regime
                drift = 8 * wear if s in ("T30", "T50", "Ps30") else 0
                noise = 0 if s in ("T2", "P2") else rng.normal(0, 0.3)
                row[s] = base + drift + noise
            rows.append(row)
    return add_rul(pd.DataFrame(rows))


@pytest.fixture(scope="session")
def fleet():
    return make_fleet()


@pytest.fixture(scope="session")
def multi_regime_fleet():
    return make_fleet(regimes=3, seed=1)
