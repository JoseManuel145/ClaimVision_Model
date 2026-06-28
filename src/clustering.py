import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix,
)
from pathlib import Path
import json


def evaluate_k_range(X, k_min=2, k_max=12, n_init=10, seed=42):
    results = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        results.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": sil,
            "davies_bouldin": db,
        })
    return pd.DataFrame(results)


def train_kmeans(X, k, n_init=10, seed=42):
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    km.fit(X)
    return km


def evaluate_clustering(X, labels, true_labels):
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "ari": float(adjusted_rand_score(true_labels, labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, labels)),
    }


def build_contingency_matrix(true_labels, cluster_labels, save_path=None):
    true_vals = sorted(set(true_labels))
    pred_vals = sorted(set(cluster_labels))
    n_true = len(true_vals)
    n_pred = len(pred_vals)
    cm = np.zeros((n_true, n_pred), dtype=int)
    true_to_idx = {v: i for i, v in enumerate(true_vals)}
    pred_to_idx = {v: i for i, v in enumerate(pred_vals)}
    for t, p in zip(true_labels, cluster_labels):
        cm[true_to_idx[t], pred_to_idx[p]] += 1
    df_cm = pd.DataFrame(
        cm,
        index=[f"Real {v}" for v in true_vals],
        columns=[f"Cluster {v}" for v in pred_vals],
    )
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df_cm.to_csv(save_path)
    return df_cm


def analyze_cluster_representatives(df, cluster_labels, k):
    df = df.copy()
    df["cluster"] = cluster_labels
    summary = []
    for c in range(k):
        subset = df[df["cluster"] == c]
        summary.append({
            "cluster": c,
            "count": len(subset),
            "pct": len(subset) / len(df) * 100,
            "dominant_label": int(subset["label"].mode().iloc[0]),
            "dominant_pct": subset["label"].value_counts(normalize=True).iloc[0] * 100,
        })
    return pd.DataFrame(summary)
