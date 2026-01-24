# src/evaluate.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.config import read_yaml, get_paths, ensure_dir
from src.data_loader import load_dataframe
from src.preprocess import load_scaler
import joblib

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA



@dataclass(frozen=True)
class EvalMetrics:
    k: int
    inertia: float
    silhouette: Optional[float]
    calinski_harabasz: Optional[float]
    davies_bouldin: Optional[float]



def _save_fig(path: Path, dpi: int = 200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_pca_clusters(X: np.ndarray, labels: np.ndarray, fig_dir: Path, *, k: int, dpi: int = 200, fmt: str = "png") -> None:
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    plt.figure()
    plt.scatter(X2[:, 0], X2[:, 1], c=labels, s=20)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title(f"PCA projection of clusters (k={k})")
    _save_fig(fig_dir / f"pca_clusters_k{k}.{fmt}", dpi=dpi)


def plot_cluster_profile_heatmap(profile_df: pd.DataFrame, fig_dir: Path, *, k: int, dpi: int = 200, fmt: str = "png") -> None:
    # Expect profile_df has columns: cluster, cluster_size, and features...
    df = profile_df.copy().set_index("cluster")
    if "cluster_size" in df.columns:
        df = df.drop(columns=["cluster_size"])

    # Heatmap using matplotlib only
    plt.figure(figsize=(10, 4))
    plt.imshow(df.values, aspect="auto")
    plt.yticks(range(df.shape[0]), df.index.astype(str))
    plt.xticks(range(df.shape[1]), df.columns, rotation=45, ha="right")
    plt.colorbar(label="Mean spend")
    plt.title(f"Cluster profile heatmap (k={k})")
    _save_fig(fig_dir / f"cluster_profile_heatmap_k{k}.{fmt}", dpi=dpi)


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    inertia: float,
    k: int,
) -> EvalMetrics:
    unique = np.unique(labels)
    if len(unique) < 2:
        return EvalMetrics(k=k,inertia=float(inertia),silhouette=None,calinski_harabasz=None,davies_bouldin=None) # return None for metrics that can’t be computed

    sil = float(silhouette_score(X, labels))
    ch = float(calinski_harabasz_score(X, labels))
    db = float(davies_bouldin_score(X, labels))

    return EvalMetrics(k=k,inertia=float(inertia),silhouette=sil,calinski_harabasz=ch,davies_bouldin=db)


def cluster_profile(
    df_original_numeric: pd.DataFrame,
    labels: np.ndarray,
    *,
    agg: str = "mean",
) -> pd.DataFrame:
    df = df_original_numeric.copy()
    df["cluster"] = labels

    if agg not in {"mean", "median"}:
        raise ValueError("agg must be 'mean' or 'median'.")

    if agg == "mean":
        prof = df.groupby("cluster").mean(numeric_only=True)
    else:
        prof = df.groupby("cluster").median(numeric_only=True)

    sizes = df["cluster"].value_counts().sort_index()
    prof.insert(0, "cluster_size", sizes.values)
    return prof.reset_index()


def stability_across_seeds(
    X: np.ndarray,
    *,
    k: int,
    seeds: list[int],
    n_init: int = 20,
) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        model = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
        labels = model.fit_predict(X)
        inertia = float(model.inertia_)
        sil = None
        if len(np.unique(labels)) > 1:
            sil = float(silhouette_score(X, labels))
        rows.append({"seed": seed, "k": k, "inertia": inertia, "silhouette": sil})
    return pd.DataFrame(rows)


def save_metrics_table(df: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate K-Means + profiling (YAML-driven)")
    p.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    p.add_argument("--k", type=int, default=None, help="Override K (otherwise infer from labels/model files)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = read_yaml(args.config)
    paths = get_paths(cfg)

    ensure_dir(paths["reports_dir"])
    ensure_dir(paths["processed_dir"])
    ensure_dir(paths["models_dir"])

    km_cfg = cfg.get("kmeans", {})
    stab_cfg = cfg.get("stability", {})

    n_init = int(km_cfg.get("n_init", 20))
    seeds = [int(s) for s in stab_cfg.get("seeds", [1, 2, 3, 4, 5])]

    # Load artifacts
    df_processed = load_dataframe(paths["processed_dir"] / "features_processed.csv")
    raw_survivors = load_dataframe(paths["processed_dir"] / "features_raw_survivors.csv")
    scaler = load_scaler(paths["models_dir"] / "scaler.joblib")
    X = scaler.transform(df_processed.values)

    # Infer K and load labels/model
    if args.k is not None:
        k = int(args.k)
        labels_path = paths["processed_dir"] / f"labels_k{k}.csv"
        model_path = paths["models_dir"] / f"kmeans_k{k}.joblib"
    else:
        # Try to find any labels_k*.csv
        label_files = sorted(paths["processed_dir"].glob("labels_k*.csv"))
        if not label_files:
            raise FileNotFoundError("No labels_k*.csv found. Run clustering stage first.")
        labels_path = label_files[-1]
        # Extract k from filename
        k = int(labels_path.stem.replace("labels_k", ""))
        model_path = paths["models_dir"] / f"kmeans_k{k}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    labels = load_dataframe(labels_path)["cluster"].to_numpy()
    model: KMeans = joblib.load(model_path)

    # Metrics
    inertia = float(model.inertia_)
    m = compute_clustering_metrics(X, labels, inertia=inertia, k=k)
    metrics_df = pd.DataFrame([m.__dict__])
    metrics_out = paths["reports_dir"] / f"final_metrics_k{k}.csv"
    save_metrics_table(metrics_df, metrics_out)

    # Profiling
    profile_df = cluster_profile(raw_survivors, labels, agg="mean")
    profile_out = paths["reports_dir"] / f"cluster_profile_k{k}.csv"
    save_metrics_table(profile_df, profile_out)

    plots_cfg = cfg.get("plots", {})
    if plots_cfg.get("enabled", True):
        fig_dir = (paths["out_dir"] / plots_cfg.get("fig_dir", "reports/figures"))
        dpi = int(plots_cfg.get("dpi", 200))
        fmt = str(plots_cfg.get("format", "png"))

        plot_pca_clusters(X, labels, fig_dir, k=k, dpi=dpi, fmt=fmt)
        plot_cluster_profile_heatmap(profile_df, fig_dir, k=k, dpi=dpi, fmt=fmt)


    # Stability
    stab_df = stability_across_seeds(X, k=k, seeds=seeds, n_init=n_init)
    stab_out = paths["reports_dir"] / f"stability_k{k}.csv"
    save_metrics_table(stab_df, stab_out)

    print("✅ Evaluation complete")
    print(f"K: {k}")
    print(f"Saved: {metrics_out}")
    print(f"Saved: {profile_out}")
    print(f"Saved: {stab_out}")


if __name__ == "__main__":
    main()
