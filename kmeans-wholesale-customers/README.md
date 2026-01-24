# K-Means Customer Segmentation — Wholesale Customers (UCI)

This repository performs **unsupervised customer segmentation** using **K-Means** on the UCI *Wholesale customers* dataset.  
The goal is to discover natural customer groups based on annual product-category spending and produce a **reproducible**, **GitHub-ready** analysis with saved artifacts (metrics, plots, cluster profiles, stability checks).

---

## 1) Problem Statement

**Task:** Cluster customers into groups based on spending behavior (no labels).  
**Output:**  
- A defensible choice of the number of clusters (**K**)  
- A stable clustering solution  
- Interpretable customer segments (“personas”) based on raw spending profiles

---

## 2) Dataset

**UCI — Wholesale customers dataset**

Spending features used for clustering:

- `Fresh`
- `Milk`
- `Grocery`
- `Frozen`
- `Detergents_Paper`
- `Delicassen`

Some versions may include metadata columns (e.g., `Channel`, `Region`).  
These are **not used** for clustering features by default because K-Means distance should reflect *spending patterns*, not dataset coding.

---

## 3) Pipeline Overview (Reproducible)

The project is split into pipeline stages that can run independently using a single config file.

### Run order (recommended)

```bash
python -m src.preprocess --config config.yaml
python -m src.cluster --config config.yaml
python -m src.evaluate --config config.yaml

## 4) Preprocessing (Why These Steps Matter)

K-Means relies on **Euclidean distance**, so preprocessing is critical to ensure distances reflect meaningful similarity.

### Steps applied

**1) Numeric coercion**  
- Coerce all feature columns to numeric (invalid values become `NaN`)

**2) Row filtering**  
- Drop rows with missing values (K-Means cannot handle NaNs)

**3) Outlier clipping (winsorization)**  
- Clip extreme values above a chosen quantile (default `0.999`)  
- Reduces the influence of extreme spenders that can dominate centroid placement

**4) Log transform (`log1p`)**  
- Spending variables are heavily right-skewed  
- `log1p` compresses extreme values and makes distances more comparable

**5) Standardization (`StandardScaler`)**  
- Ensures each category contributes fairly to distance  
- Prevents large-scale categories from dominating clustering

### Artifacts saved
- `data/processed/features_processed.csv`
- `data/processed/features_raw_survivors.csv`
- `data/processed/X_scaled.npy` (optional convenience)
- `models/scaler.joblib`

---

## 5) Model Selection: Choosing K

K-Means is trained for a range of cluster counts `k = 2..10`.

For each `k`, we compute:

- **Inertia (SSE)** — lower is better, used for elbow method
- **Silhouette Score** — higher is better, measures separation/compactness
- **Calinski–Harabasz** — higher is better
- **Davies–Bouldin** — lower is better

### Artifacts saved
- `reports/k_search_metrics.csv`
- `reports/figures/elbow_inertia.png`
- `reports/figures/k_search_scores.png`

---

## 6) Final Solution Selected (k=2)

### Final evaluation metrics (k=2)

Saved to: `reports/final_metrics_k2.csv`

- **Inertia (SSE):** `1843.5746`
- **Silhouette:** `0.2903`  
  Interpretation: moderate separation — clusters are meaningful but not perfectly separated.
- **Calinski–Harabasz:** `189.2163`
- **Davies–Bouldin:** `1.3514`  
  Interpretation: reasonable compactness/separation tradeoff.

---

## 7) Visual Diagnostics

### 7.1 Elbow Curve (Inertia vs K)

The elbow plot shows strong improvement from `k=2` onward, with diminishing returns as `k` increases.

### 7.2 Metric Curves vs K

Silhouette/CH/DB trends help confirm that the strongest global split is captured early (low K).

### 7.3 PCA Projection (k=2)

PCA provides a 2D visualization of the clustering structure.  
The plot shows a clear separation driven largely by the first principal component, with some overlap (consistent with silhouette ≈ 0.29).

---

## 8) Cluster Interpretation (Profiles + Personas)

Cluster means are computed in **raw spending units** for interpretability (not in log/scaled space).  
Saved to: `reports/cluster_profile_k2.csv`

### Cluster mean profile table

| Cluster | Size | Fresh | Milk | Grocery | Frozen | Detergents_Paper | Delicassen |
|--------:|-----:|------:|-----:|--------:|-------:|-----------------:|-----------:|
| 0 | 252 | 13973.13 | 2401.75 | 2918.71 | 3705.67 | 491.94 | 1038.04 |
| 1 | 188 | 9355.87 | 10346.36 | 14697.06 | 2222.45 | 6084.51 | 2177.43 |

### Heatmap view
- `reports/figures/cluster_profile_heatmap_k2.png`

### Persona interpretation

**Cluster 0 (n=252): “Fresh-focused buyers”**
- Very high **Fresh**
- Moderate **Frozen**
- Very low **Detergents_Paper**
- Interpretation: customers primarily purchasing fresh goods; pattern often aligns with food-service style purchasing.

**Cluster 1 (n=188): “Retail-style buyers”**
- Very high **Grocery**, **Milk**, and **Detergents_Paper**
- Interpretation: customers purchasing more packaged goods and household-related products; retail-like purchasing behavior.

---

## 9) Stability Check (Robustness Across Seeds)

K-Means can vary due to random initialization.  
We validate stability by fitting K-Means across multiple seeds and comparing metrics.

Saved to: `reports/stability_k2.csv`

**Result:**  
Seeds 1–5 produced **identical inertia and silhouette** for `k=2`  
→ This indicates the clustering is **highly stable and reproducible**.

---

## 10) Outputs & Artifacts

### Data
- `data/raw/Wholesale customers data.csv`
- `data/processed/features_processed.csv`
- `data/processed/features_raw_survivors.csv`
- `data/processed/labels_k2.csv`

### Models
- `models/scaler.joblib`
- `models/kmeans_k2.joblib`

### Reports
- `reports/k_search_metrics.csv`
- `reports/final_metrics_k2.csv`
- `reports/cluster_profile_k2.csv`
- `reports/stability_k2.csv`

### Figures
- `reports/figures/elbow_inertia.png`
- `reports/figures/k_search_scores.png`
- `reports/figures/pca_clusters_k2.png`
- `reports/figures/cluster_profile_heatmap_k2.png`

---

## 11) Limitations

- Silhouette score is moderate (~0.29), meaning clusters overlap in feature space.
- K-Means assumes roughly spherical clusters in the transformed feature space.
- The dataset may contain sub-structure that could appear at `k=3..5`.

---

## 12) Next Steps / Improvements

- Compare clustering methods:
  - **Gaussian Mixture Models (GMM)** (soft assignments / elliptical clusters)
  - **Agglomerative Clustering** (hierarchical structure)
  - **DBSCAN/HDBSCAN** (density-based + outliers)
- Try `k=3..5` and evaluate interpretability of sub-segments.
- Add validation through metadata:
  - `Channel/Region` distribution by cluster (if available)
- Add per-cluster top-feature bar charts for clearer storytelling in the README.
