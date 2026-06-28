import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
import umap
import plotly.express as px
import plotly.graph_objects as go


def plot_k_metrics(df_k, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(df_k["k"], df_k["inertia"], "bo-")
    axes[0].set_xlabel("K"); axes[0].set_ylabel("Inertia"); axes[0].set_title("Método del Codo")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df_k["k"], df_k["silhouette"], "rs-")
    axes[1].set_xlabel("K"); axes[1].set_ylabel("Silhouette Score"); axes[1].set_title("Silhouette")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df_k["k"], df_k["davies_bouldin"], "g^-")
    axes[2].set_xlabel("K"); axes[2].set_ylabel("Davies-Bouldin"); axes[2].set_title("Davies-Bouldin")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_latent_space_pca(X, labels, title="PCA del Espacio Latente", save_path=None):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10",
                         alpha=0.6, s=10, edgecolors="none")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title(title)
    plt.colorbar(scatter, ax=ax, label="Cluster")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig, X_pca


def plot_latent_space_tsne(X, labels, perplexity=30, title="t-SNE del Espacio Latente", save_path=None):
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    X_tsne = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=labels, cmap="tab10",
               alpha=0.6, s=10, edgecolors="none")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_latent_space_umap(X, labels, title="UMAP del Espacio Latente", save_path=None):
    reducer = umap.UMAP(random_state=42)
    X_umap = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X_umap[:, 0], X_umap[:, 1], c=labels, cmap="tab10",
               alpha=0.6, s=10, edgecolors="none")
    ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_latent_space_3d(X, labels, title="Espacio Latente 3D (PCA)", save_path=None):
    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X)

    fig = px.scatter_3d(
        x=X_pca[:, 0], y=X_pca[:, 1], z=X_pca[:, 2],
        color=labels.astype(str),
        title=title,
        labels={"x": f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                "y": f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
                "z": f"PC3 ({pca.explained_variance_ratio_[2]:.1%})"},
        opacity=0.6,
        size_max=3,
    )
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)
    return fig


def plot_cluster_size_distribution(cluster_labels, k, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = np.bincount(cluster_labels, minlength=k)
    ax.bar(range(k), counts, color=plt.cm.tab10(np.linspace(0, 1, k)))
    ax.set_xlabel("Cluster"); ax.set_ylabel("N° de imágenes")
    ax.set_title("Distribución de Tamaños por Clúster")
    ax.set_xticks(range(k))
    for i, v in enumerate(counts):
        ax.text(i, v + 10, str(v), ha="center", fontsize=9)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_contingency_heatmap(contingency_df, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(contingency_df, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Clúster"); ax.set_ylabel("Clase Real")
    ax.set_title("Matriz de Contingencia: Clase Real vs Clúster")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_eda_advanced_summary(df_metadata, X, cluster_labels, save_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    save_dir = Path(save_dir) if save_dir else None

    # 1. Distribución de labels reales
    ax = axes[0, 0]
    df_metadata["label"].value_counts().sort_index().plot(kind="bar", ax=ax, color="steelblue")
    ax.set_xlabel("Clase Real"); ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de Clases Reales")

    # 2. Distribución de clusters
    ax = axes[0, 1]
    counts = np.bincount(cluster_labels)
    ax.bar(range(len(counts)), counts, color=plt.cm.tab10(np.linspace(0, 1, len(counts))))
    ax.set_xlabel("Clúster"); ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de Clústeres")

    # 3. Varianza explicada PCA
    ax = axes[1, 0]
    pca = PCA().fit(X)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(range(1, len(cum_var) + 1), cum_var, "bo-")
    ax.axhline(0.9, color="r", linestyle="--", alpha=0.5, label="90% varianza")
    ax.set_xlabel("N° Componentes"); ax.set_ylabel("Varianza Acumulada")
    ax.set_title("Varianza Explicada por PCA")
    ax.legend(); ax.grid(True, alpha=0.3)

    # 4. Silhouette por cluster
    ax = axes[1, 1]
    sil_values = silhouette_samples(X, cluster_labels)
    df_sil = pd.DataFrame({"cluster": cluster_labels, "silhouette": sil_values})
    df_sil.boxplot(column="silhouette", by="cluster", ax=ax)
    ax.set_title("Distribución Silhouette por Clúster")
    ax.set_xlabel("Clúster"); ax.set_ylabel("Silhouette Score")
    fig.suptitle("EDA Avanzado del Espacio Latente", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_dir / "eda_avanzado_resumen.png", dpi=150, bbox_inches="tight")
    plt.close()
    return fig
