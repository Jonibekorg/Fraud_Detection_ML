"""Load the course split and build the same features as the notebook."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RAW_FEATURE_COLS, V_COLS


def load_splits(data_dir):
    data_dir = Path(data_dir)
    paths = {name: data_dir / f"{name}.csv" for name in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing data files:\n  "
            + "\n  ".join(missing)
            + "\nPut train.csv, val.csv, and test.csv in the data/ folder. "
            "See data/README.md."
        )

    train = pd.read_csv(paths["train"])
    val = pd.read_csv(paths["val"])
    test = pd.read_csv(paths["test"])

    if "Class" in train.columns or "Class" in test.columns:
        raise ValueError("Class must exist only in val.csv. Do not train on labels.")
    if "Class" not in val.columns:
        raise ValueError("val.csv must contain Class for evaluation.")
    return train, val, test


def drop_train_duplicates(train):
    """Drop exact feature duplicates from train only. Never drop val or test rows."""
    cleaned = train.drop_duplicates(subset=RAW_FEATURE_COLS).reset_index(drop=True)
    return cleaned


def engineer_features(df):
    out = df.copy()
    out["Log_Amount"] = np.log1p(out["Amount"])
    hour = (out["Time"] // 3600) % 24
    out["Hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["Hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["Is_Zero_Amount"] = (out["Amount"] == 0).astype(float)
    out["V_L2_Norm"] = np.sqrt((out[V_COLS] ** 2).sum(axis=1))
    return out
