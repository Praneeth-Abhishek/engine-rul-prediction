"""Models, metrics and training."""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import RUL_CAP
from .features import FeatureBuilder, last_cycle

MODEL_DIR = Path("models")


def make_model(name: str, seed: int = 42):
    if name == "linear":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, max_features=0.3, max_samples=0.5,
            n_jobs=-1, random_state=seed,
        )
    if name == "gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(f"Unknown model {name!r}")


MODEL_NAMES = ("linear", "random_forest", "gradient_boosting")


# ----------------------------------------------------------------------- metrics

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred) - np.asarray(y_true))))


def phm_score(y_true, y_pred) -> float:
    """NASA PHM08 scoring function. Late predictions (predicting more life than the engine
    really has) are penalized more than early ones, because they risk an in-service failure."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


# ----------------------------------------------------------------------- model wrapper

@dataclass
class RULModel:
    dataset: str
    model_name: str
    features: FeatureBuilder
    model: object
    cap: int = RUL_CAP

    @classmethod
    def train(cls, train_df: pd.DataFrame, dataset: str, model_name: str = "gradient_boosting"):
        fb = FeatureBuilder().fit(train_df)
        X = fb.transform(train_df)
        y = train_df.loc[X.index, "RUL"]
        model = make_model(model_name)
        model.fit(X, y)
        return cls(dataset, model_name, fb, model)

    def predict_all(self, df: pd.DataFrame) -> pd.Series:
        """Predicted RUL for every cycle of every engine."""
        X = self.features.transform(df)
        pred = np.clip(self.model.predict(X), 0, self.cap)
        return pd.Series(pred, index=X.index, name="pred_RUL")

    def predict_latest(self, df: pd.DataFrame) -> pd.Series:
        """Predicted RUL at each engine's most recent cycle, indexed by unit."""
        pred = self.predict_all(df)
        mask = last_cycle(df).loc[pred.index]
        return pd.Series(pred[mask].to_numpy(), index=df.loc[pred.index[mask], "unit"],
                         name="pred_RUL")

    def save(self, model_dir: Path = MODEL_DIR) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / f"{self.dataset}_{self.model_name}.pkl"
        path.write_bytes(pickle.dumps(self))
        return path

    @staticmethod
    def load(dataset: str, model_name: str = "gradient_boosting",
             model_dir: Path = MODEL_DIR) -> "RULModel":
        path = model_dir / f"{dataset}_{model_name}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `uv run rul train` first.")
        return pickle.loads(path.read_bytes())


def evaluate(model: RULModel, test_df: pd.DataFrame, true_rul: pd.Series) -> dict:
    """Score predictions at each test engine's last cycle against NASA's true RUL.
    True RUL is capped the same way as the training target, as is standard for C-MAPSS."""
    pred = model.predict_latest(test_df).sort_index()
    truth = np.minimum(true_rul.loc[pred.index], model.cap)
    return {
        "dataset": model.dataset,
        "model": model.model_name,
        "engines": len(pred),
        "rmse": round(rmse(truth, pred), 2),
        "mae": round(mae(truth, pred), 2),
        "phm_score": round(phm_score(truth, pred), 1),
    }
