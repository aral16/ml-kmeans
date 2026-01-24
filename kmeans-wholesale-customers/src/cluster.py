# src/cluster.py
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


from src.config import read_yaml, get_paths, ensure_dir
from src.data_loader import load_dataframe
from src.preprocess import load_scaler
from src.evaluate import compute_clustering_metrics, save_metrics_table


@dataclass(frozen=True)
class ClusterResult:
    model: KMeans
    labels: np.ndarray
    inertia: float


def _save_fig(path: Path, dpi: int = 200) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()


def plot_k_search(metrics_df: pd.DataFrame, fig_dir: Path, *, dpi: int = 200, fmt: str = "png") -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1) Elbow plot (Inertia)
    plt.figure()
    plt.plot(metrics_df["k"], metrics_df["inertia"], marker="o")
    plt.xlabel("k")
    plt.ylabel("Inertia (SSE)")
    plt.title("Elbow Method: Inertia vs k")
    _save_fig(fig_dir / f"elbow_inertia.{fmt}", dpi=dpi)

    # 2) Scores plot (Silhouette/CH/DB)
    plt.figure()
    if "silhouette" in metrics_df.columns:
        plt.plot(metrics_df["k"], metrics_df["silhouette"], marker="o", label="Silhouette (↑)")
    if "calinski_harabasz" in metrics_df.columns:
        plt.plot(metrics_df["k"], metrics_df["calinski_harabasz"], marker="o", label="Calinski-Harabasz (↑)")
    if "davies_bouldin" in metrics_df.columns:
        plt.plot(metrics_df["k"], metrics_df["davies_bouldin"], marker="o", label="Davies-Bouldin (↓)")
    plt.xlabel("k")
    plt.ylabel("Score")
    plt.title("Clustering Scores vs k")
    plt.legend()
    _save_fig(fig_dir / f"k_search_scores.{fmt}", dpi=dpi)



def fit_kmeans(
    X: np.ndarray,
    *,
    k: int,
    random_state: int = 42,
    n_init: int = 20,
    max_iter: int = 300,
) -> ClusterResult:
    if k < 2:
        raise ValueError("k must be >= 2.")
    model = KMeans(n_clusters=k,random_state=random_state,n_init=n_init,max_iter=max_iter)
    labels = model.fit_predict(X) # Here, it's trains + returns cluster assignments.
    return ClusterResult(model=model, labels=labels, inertia=float(model.inertia_)) # model.inertia_ is the within-cluster SSE (sum of squared distances).


def fit_kmeans_range( # This function Trains multiple KMeans models across a K range.
    X: np.ndarray,
    k_values: Iterable[int],
    *,
    random_state: int = 42,
    n_init: int = 20,
    max_iter: int = 300,
) -> dict[int, ClusterResult]:
    results: dict[int, ClusterResult] = {}
    for k in k_values:
        results[int(k)] = fit_kmeans(
            X, k=int(k), random_state=random_state, n_init=n_init, max_iter=max_iter
        )
    return results


def save_model(model: KMeans, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)


def choose_best_k(metrics_df: pd.DataFrame, method: str) -> int:
    df = metrics_df.copy()

    if method == "silhouette": # Silhouette measures how well-separated clusters are. Higher is better.
        df = df.dropna(subset=["silhouette"])
        return int(df.sort_values("silhouette", ascending=False).iloc[0]["k"])

    if method == "calinski_harabasz": # Ratio of between-cluster dispersion to within-cluster dispersion. Higher is better.
        df = df.dropna(subset=["calinski_harabasz"])
        return int(df.sort_values("calinski_harabasz", ascending=False).iloc[0]["k"])

    if method == "davies_bouldin": # Measures average similarity between each cluster and its most similar other cluster. Lower is better.
        df = df.dropna(subset=["davies_bouldin"])
        return int(df.sort_values("davies_bouldin", ascending=True).iloc[0]["k"])

    if method == "elbow":
        ks = df["k"].to_numpy()
        inertias = df["inertia"].to_numpy()
        if len(ks) < 3:
            return int(ks[np.argmin(inertias)])
        second = inertias[:-2] - 2 * inertias[1:-1] + inertias[2:]
        best_idx = int(np.argmax(second)) + 1 # it Finds the point of highest “curvature” in the inertia curve
        return int(ks[best_idx])

    raise ValueError(f"Unknown selection.choose: {method}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit K-Means (YAML-driven)")
    p.add_argument("--config", type=str, required=True, help="Path to config.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = read_yaml(args.config)
    paths = get_paths(cfg)

    ensure_dir(paths["reports_dir"])
    ensure_dir(paths["models_dir"])
    ensure_dir(paths["processed_dir"])

    km_cfg = cfg.get("kmeans", {})
    sel_cfg = cfg.get("selection", {})

    k_min = int(km_cfg.get("k_min", 2))
    k_max = int(km_cfg.get("k_max", 10))
    random_state = int(km_cfg.get("random_state", 42))
    n_init = int(km_cfg.get("n_init", 20))
    max_iter = int(km_cfg.get("max_iter", 300))
    choose_method = sel_cfg.get("choose", "silhouette")

    k_values = list(range(k_min, k_max + 1))

    # Load preprocessed artifacts
    df_processed = load_dataframe(paths["processed_dir"] / "features_processed.csv") # features_processed.csv is in log/clipped space (from preprocess).
    scaler = load_scaler(paths["models_dir"] / "scaler.joblib") # scaler.joblib is the fitted scaler from preprocess
    X = scaler.transform(df_processed.values) # Here, i'm recomputing X by applying scaler to the processed values

    k_results = fit_kmeans_range(X,k_values=k_values,random_state=random_state,n_init=n_init,max_iter=max_iter)

    rows = []
    for k in k_values:
        res = k_results[k]
        m = compute_clustering_metrics(X, res.labels, inertia=res.inertia, k=k)
        rows.append(asdict(m))
    metrics_df = pd.DataFrame(rows).sort_values("k").reset_index(drop=True) # metrics_df look like this: | k | inertia | silhouette | calinski_harabasz | davies_bouldin |


    metrics_csv = paths["reports_dir"] / "k_search_metrics.csv"
    save_metrics_table(metrics_df, metrics_csv)

    plots_cfg = cfg.get("plots", {})
    if plots_cfg.get("enabled", True):
        fig_dir = (paths["out_dir"] / plots_cfg.get("fig_dir", "reports/figures"))
        dpi = int(plots_cfg.get("dpi", 200))
        fmt = str(plots_cfg.get("format", "png"))
        plot_k_search(metrics_df, fig_dir, dpi=dpi, fmt=fmt)


    best_k = choose_best_k(metrics_df, choose_method) # This Automates the “pick K” decision based on the chosen strategy (silhouette | calinski_harabasz | davies_bouldin | elbow).

    best_res = fit_kmeans(X,k=best_k,random_state=random_state,n_init=n_init,max_iter=max_iter) # Retraining with the best K

    model_path = paths["models_dir"] / f"kmeans_k{best_k}.joblib"
    save_model(best_res.model, model_path)

    labels_path = paths["processed_dir"] / f"labels_k{best_k}.csv"
    pd.DataFrame({"cluster": best_res.labels}).to_csv(labels_path, index=False)

    summary = {
        "config_path": str(Path(args.config).resolve()),
        "choose_method": choose_method,
        "best_k": best_k,
        "k_range": [k_min, k_max],
        "outputs": {
            "metrics_csv": str(metrics_csv),
            "model": str(model_path),
            "labels": str(labels_path),
        },
    }
    with open(paths["reports_dir"] / "cluster_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("✅ Clustering complete")
    print(f"Best K: {best_k} (choose={choose_method})")
    print(f"Saved: {metrics_csv}")
    print(f"Saved: {model_path}")
    print(f"Saved: {labels_path}")
    print(f"Saved: {paths['reports_dir'] / 'cluster_summary.json'}")


if __name__ == "__main__":
    main()
