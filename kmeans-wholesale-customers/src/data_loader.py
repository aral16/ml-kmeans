# src/data_loader.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


DEFAULT_ID_COLS = ("Channel", "Region")


@dataclass(frozen=True)
class DatasetBundle:
    df_raw: pd.DataFrame
    df_features: pd.DataFrame
    df_meta: Optional[pd.DataFrame]


def load_wholesale_csv(
    csv_path: str | Path,
    id_cols: Sequence[str] = DEFAULT_ID_COLS,
) -> DatasetBundle:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    present_meta = [c for c in id_cols if c in df.columns]
    df_meta = df[present_meta].copy() if present_meta else None

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in present_meta]

    if not feature_cols:
        raise ValueError(
            "No numeric feature columns found. Ensure CSV has numeric spending columns."
        )

    df_features = df[feature_cols].copy()
    return DatasetBundle(df_raw=df, df_features=df_features, df_meta=df_meta)


def save_dataframe(df: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def load_dataframe(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)
