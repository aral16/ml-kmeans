# src/preprocess.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import read_yaml, get_paths, ensure_dir
from src.data_loader import load_wholesale_csv, save_dataframe


@dataclass(frozen=True)
class PreprocessResult:
    X: np.ndarray
    feature_names: list[str]
    scaler: StandardScaler
    df_processed: pd.DataFrame
    raw_survivors: pd.DataFrame


def preprocess_for_kmeans(
    df_features: pd.DataFrame,
    *,
    log_transform: bool = True,
    clip_quantile: Optional[float] = 0.999,
    scaler: Optional[StandardScaler] = None,
) -> PreprocessResult:
    if df_features.empty:
        raise ValueError("df_features is empty.")

    df = df_features.copy()
    feature_names = df.columns.tolist()

    for c in feature_names:
        df[c] = pd.to_numeric(df[c], errors="coerce")  # Here, it converts values to numeric. Any non-numeric junk becomes NaN (errors="coerce").

    df = df.dropna(axis=0, how="any") # Here, Removes any row that has a missing value in any feature.
    if df.empty:
        raise ValueError("All rows dropped after numeric coercion/NaN removal.")

    if clip_quantile is not None: # Use this only when clusters change wildly across random seeds
        if not (0.5 < clip_quantile < 1.0):
            raise ValueError("clip_quantile must be in (0.5, 1.0) or None.")
        upper = df.quantile(clip_quantile) # Here, it computes the upper quantile per feature (e.g., 99.9th percentile).replace extreme values with a cutoff, instead of removing them. 
        df = df.clip(upper=upper, axis=1) # For example, if the 99.9th percentile of 'Fresh' column is 30,000,any value above 30,000 becomes exactly 30,000.

    if log_transform:
        df = np.log1p(df)

    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(df.values)
    else:
        X = scaler.transform(df.values)

    # rows that survived NaN-drop etc., in ORIGINAL space (for profiling)
    raw_survivors = df_features.loc[df.index].copy()

    return PreprocessResult(
        X=X,
        feature_names=feature_names,
        scaler=scaler,
        df_processed=df,
        raw_survivors=raw_survivors,
    )


def save_scaler(scaler: StandardScaler, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_path)


def load_scaler(path: str | Path) -> StandardScaler:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Scaler not found: {path}")
    return joblib.load(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocess Wholesale Customers (YAML-driven)")
    p.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = read_yaml(args.config)
    paths = get_paths(cfg)

    ensure_dir(paths["processed_dir"])
    ensure_dir(paths["models_dir"])

    data_cfg = cfg.get("data", {})
    pre_cfg = cfg.get("preprocess", {})

    csv_path = data_cfg["csv"]
    id_cols = data_cfg.get("id_cols", ["Channel", "Region"])

    log_transform = bool(pre_cfg.get("log_transform", True))
    clip_quantile = pre_cfg.get("clip_quantile", 0.999)
    clip_q = None if clip_quantile in (None, 0, 0.0) else float(clip_quantile)

    bundle = load_wholesale_csv(csv_path, id_cols=id_cols)
    
    prep = preprocess_for_kmeans(
    bundle.df_features,
    log_transform=log_transform,
    clip_quantile=clip_q,
    scaler=None,
    )

    # Now access fields by name
    X = prep.X
    scaler = prep.scaler
    df_processed = prep.df_processed
    raw_survivors = prep.raw_survivors


    # Save artifacts for later stages
    save_dataframe(df_processed.reset_index(drop=True), paths["processed_dir"] / "features_processed.csv")
    save_dataframe(raw_survivors.reset_index(drop=True), paths["processed_dir"] / "features_raw_survivors.csv")
    save_scaler(scaler, paths["models_dir"] / "scaler.joblib")

    # Also save X for convenience (optional)
    np.save(paths["processed_dir"] / "X_scaled.npy", X)

    print("✅ Preprocess complete")
    print(f"Saved: {paths['processed_dir'] / 'features_processed.csv'}")
    print(f"Saved: {paths['processed_dir'] / 'features_raw_survivors.csv'}")
    print(f"Saved: {paths['models_dir'] / 'scaler.joblib'}")
    print(f"Saved: {paths['processed_dir'] / 'X_scaled.npy'}")


if __name__ == "__main__":
    main()
