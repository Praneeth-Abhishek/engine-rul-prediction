"""Loading the NASA C-MAPSS turbofan engine degradation dataset.

Each row is one flight cycle of one engine: 3 operating settings and 21 sensor readings.
Training engines run until failure; test engines stop some time before failure, and the
true remaining life at that point is given in RUL_FDxxx.txt.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DEFAULT_DATA_DIR = Path("data/raw")
DATASETS = ("FD001", "FD002", "FD003", "FD004")

DATASET_INFO = {
    "FD001": "1 operating condition, HPC degradation",
    "FD002": "6 operating conditions, HPC degradation",
    "FD003": "1 operating condition, HPC + fan degradation",
    "FD004": "6 operating conditions, HPC + fan degradation",
}

# C-MAPSS sensor channels (Saxena et al., 2008)
SENSORS = {
    "T2": "Total temperature at fan inlet (°R)",
    "T24": "Total temperature at LPC outlet (°R)",
    "T30": "Total temperature at HPC outlet (°R)",
    "T50": "Total temperature at LPT outlet (°R)",
    "P2": "Pressure at fan inlet (psia)",
    "P15": "Total pressure in bypass duct (psia)",
    "P30": "Total pressure at HPC outlet (psia)",
    "Nf": "Physical fan speed (rpm)",
    "Nc": "Physical core speed (rpm)",
    "epr": "Engine pressure ratio (P50/P2)",
    "Ps30": "Static pressure at HPC outlet (psia)",
    "phi": "Ratio of fuel flow to Ps30 (pps/psi)",
    "NRf": "Corrected fan speed (rpm)",
    "NRc": "Corrected core speed (rpm)",
    "BPR": "Bypass ratio",
    "farB": "Burner fuel-air ratio",
    "htBleed": "Bleed enthalpy",
    "Nf_dmd": "Demanded fan speed (rpm)",
    "PCNfR_dmd": "Demanded corrected fan speed (rpm)",
    "W31": "HPT coolant bleed (lbm/s)",
    "W32": "LPT coolant bleed (lbm/s)",
}
SETTINGS = ["op1", "op2", "op3"]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

# Early in life degradation is not visible, so the target is capped ("piecewise linear RUL").
RUL_CAP = 125


def download(data_dir: Path = DEFAULT_DATA_DIR) -> list[Path]:
    """Download the dataset from NASA and extract the text files."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL, timeout=120) as resp:
        payload = resp.read()
    saved = []
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in zf.namelist():
            if name.endswith(".txt"):
                target = data_dir / Path(name).name
                target.write_bytes(zf.read(name))
                saved.append(target)
    return saved


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run rul download` first.")
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def add_rul(df: pd.DataFrame, final_rul: pd.Series | None = None, cap: int | None = RUL_CAP):
    """Add the RUL column. `final_rul` is the remaining life at each unit's last cycle
    (zero for run-to-failure training data)."""
    last = df.groupby("unit")["cycle"].transform("max")
    offset = 0 if final_rul is None else df["unit"].map(final_rul).to_numpy()
    rul = (last - df["cycle"]).to_numpy() + offset
    df = df.copy()
    df["RUL"] = np.minimum(rul, cap) if cap else rul
    return df


def load_train(dataset: str, data_dir: Path = DEFAULT_DATA_DIR, cap: int | None = RUL_CAP):
    return add_rul(_read(data_dir / f"train_{dataset}.txt"), cap=cap)


def load_test(dataset: str, data_dir: Path = DEFAULT_DATA_DIR):
    """Test sensor data and the true RUL at each engine's last recorded cycle."""
    df = _read(data_dir / f"test_{dataset}.txt")
    true_rul = pd.read_csv(data_dir / f"RUL_{dataset}.txt", header=None).iloc[:, 0]
    true_rul.index = np.arange(1, len(true_rul) + 1)
    true_rul.index.name = "unit"
    return df, true_rul.rename("RUL")


def split_units(df: pd.DataFrame, holdout: float = 0.2, seed: int = 42):
    """Split by engine (never by row) so no engine appears in both parts."""
    units = df["unit"].unique()
    rng = np.random.default_rng(seed)
    held = set(rng.choice(units, size=max(1, int(len(units) * holdout)), replace=False))
    mask = df["unit"].isin(held)
    return df[~mask].copy(), df[mask].copy()
