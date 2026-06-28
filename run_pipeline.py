#!/usr/bin/env python3
"""
Pipeline completo: Autoencoder + Clustering para Claim Vision Dataset
Ejecuta Fase 0 a Fase 3e del plan.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import Config
from src.utils import set_seed, get_device
from src.data import build_dataloaders, build_full_loader
from src.model import Autoencoder
from src.train import train_autoencoder
from src.evaluate import (
    compute_reconstruction_metrics,
    plot_reconstructions,
    plot_loss_curves,
)
from src.features import extract_latent_vectors
from src.clustering import (
    evaluate_k_range,
    train_kmeans,
    evaluate_clustering,
    build_contingency_matrix,
    analyze_cluster_representatives,
)
from src.visualization import (
    plot_k_metrics,
    plot_latent_space_pca,
    plot_latent_space_tsne,
    plot_latent_space_umap,
    plot_latent_space_3d,
    plot_cluster_size_distribution,
    plot_contingency_heatmap,
    plot_eda_advanced_summary,
)

import torch
import numpy as np
import pandas as pd
import json
import pickle
import matplotlib
matplotlib.use("Agg")


def main():
    cfg = Config()
    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")
    print(f"Seed: {cfg.seed}")
    print(f"Config: latent_dim={cfg.autoencoder['latent_dim']}, "
          f"batch_size={cfg.data['batch_size']}, "
          f"epochs={cfg.autoencoder['epochs']}")

    models_dir = Path(cfg.models_dir)
    figures_dir = Path(cfg.figures_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Fase 1: Data Loaders
    # =========================================================================
    print("\n===== FASE 1: PREPROCESAMIENTO =====")
    train_loader, val_loader = build_dataloaders(cfg)
    print(f"Train: {len(train_loader.dataset)} images ({len(train_loader)} batches)")
    print(f"Val:   {len(val_loader.dataset)} images ({len(val_loader)} batches)")

    for images, labels, fnames in train_loader:
        print(f"Sample batch: shape={images.shape}, range=[{images.min():.3f}, {images.max():.3f}]")
        break

    # =========================================================================
    # Fase 2a: Autoencoder Training
    # =========================================================================
    print("\n===== FASE 2: AUTOENCODER =====")
    enc_channels = cfg.autoencoder.get("enc_channels", (32, 64, 128, 256))
    model = Autoencoder(
        latent_dim=cfg.autoencoder["latent_dim"],
        channels=tuple(enc_channels),
        img_size=cfg.data["img_size"],
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    history = train_autoencoder(model, train_loader, val_loader, cfg, device)

    # Load best weights
    model.load_state_dict(torch.load(models_dir / "autoencoder_best.pth", weights_only=True))
    print("Best weights loaded.")

    # =========================================================================
    # Fase 2b: Evaluation
    # =========================================================================
    print("\n===== FASE 2b: EVALUACIÓN =====")
    metrics = compute_reconstruction_metrics(model, val_loader, device)
    print(f"  MSE:  {metrics['mse_mean']:.6f} ± {metrics['mse_std']:.6f}")
    print(f"  PSNR: {metrics['psnr_mean']:.2f} dB ± {metrics['psnr_std']:.2f}")
    print(f"  SSIM: {metrics['ssim_mean']:.4f} ± {metrics['ssim_std']:.4f}")
    with open(models_dir / "reconstruction_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_loss_curves(history, save_path=str(figures_dir / "loss_curves.png"))
    plot_reconstructions(
        model, val_loader, device, num_samples=8,
        save_path=str(figures_dir / "reconstructions.png"),
    )
    print("Loss curves & reconstructions saved.")

    # =========================================================================
    # Fase 2c: Export Encoder
    # =========================================================================
    print("\n===== FASE 2c: EXPORTAR ENCODER =====")
    torch.save(model.encoder.state_dict(), models_dir / "encoder_best.pth")
    print("Encoder weights saved.")

    # Save encoder config for later loading
    encoder_config = {
        "latent_dim": model.encoder.latent_dim,
        "channels": list(enc_channels),
        "img_size": cfg.data["img_size"],
    }
    with open(models_dir / "encoder_config.json", "w") as f:
        json.dump(encoder_config, f, indent=2)
    print("Encoder config saved.")

    # =========================================================================
    # Fase 3a: Extract Latent Vectors
    # =========================================================================
    print("\n===== FASE 3a: EXTRACCIÓN VECTORES LATENTES =====")
    full_loader = build_full_loader(cfg)
    X, df_meta = extract_latent_vectors(model.encoder, full_loader, device)
    print(f"Latent vectors: {X.shape}")
    print(f"Labels distribution:\n{df_meta['label'].value_counts().sort_index()}")

    np.save(models_dir / "latent_vectors.npy", X)
    df_meta.to_csv(models_dir / "latent_metadata.csv", index=False)

    # =========================================================================
    # Fase 3b: Validate K and Train K-Means
    # =========================================================================
    print("\n===== FASE 3b: VALIDACIÓN K Y K-MEANS =====")
    df_k = evaluate_k_range(
        X,
        k_min=cfg.clustering["k_min"],
        k_max=cfg.clustering["k_max"],
        n_init=cfg.clustering["n_init"],
        seed=cfg.seed,
    )
    print("K evaluation:\n", df_k.to_string(index=False))

    best_k = df_k.loc[df_k["silhouette"].idxmax(), "k"]
    print(f"\nOptimal K (max silhouette): {int(best_k)}")

    plot_k_metrics(df_k, save_path=str(figures_dir / "k_metrics.png"))

    # Train final K-Means
    kmeans = train_kmeans(X, k=int(best_k), n_init=cfg.clustering["n_init"], seed=cfg.seed)
    cluster_labels = kmeans.predict(X)
    print(f"K-Means trained with K={int(best_k)}")

    # =========================================================================
    # Fase 3c: Clustering Evaluation
    # =========================================================================
    print("\n===== FASE 3c: EVALUACIÓN DE CLÚSTERES =====")
    true_labels = df_meta["label"].values

    eval_metrics = evaluate_clustering(X, cluster_labels, true_labels)
    print(f"  Silhouette:     {eval_metrics['silhouette']:.4f}")
    print(f"  Davies-Bouldin: {eval_metrics['davies_bouldin']:.4f}")
    print(f"  ARI:            {eval_metrics['ari']:.4f}")
    print(f"  NMI:            {eval_metrics['nmi']:.4f}")

    with open(models_dir / "clustering_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    contingency_df = build_contingency_matrix(
        true_labels, cluster_labels,
        save_path=str(models_dir / "contingency_matrix.csv"),
    )
    print("\nContingency Matrix:\n", contingency_df)

    cluster_summary = analyze_cluster_representatives(df_meta, cluster_labels, k=len(set(cluster_labels)))
    print("\nCluster Summary:\n", cluster_summary)
    cluster_summary.to_csv(models_dir / "cluster_summary.csv", index=False)

    plot_cluster_size_distribution(cluster_labels, k=int(best_k),
                                   save_path=str(figures_dir / "cluster_sizes.png"))
    plot_contingency_heatmap(contingency_df,
                             save_path=str(figures_dir / "contingency_heatmap.png"))

    # =========================================================================
    # Fase 3d: Visualization (PCA, t-SNE, UMAP)
    # =========================================================================
    print("\n===== FASE 3d: VISUALIZACIÓN ESPACIO LATENTE =====")
    plot_latent_space_pca(X, cluster_labels,
                          save_path=str(figures_dir / "pca_clusters.png"))
    print("PCA 2D saved.")

    plot_latent_space_tsne(X, cluster_labels, perplexity=30,
                           save_path=str(figures_dir / "tsne_clusters.png"))
    print("t-SNE 2D saved.")

    plot_latent_space_umap(X, cluster_labels,
                           save_path=str(figures_dir / "umap_clusters.png"))
    print("UMAP 2D saved.")

    # PCA 3D interactive (only if we can write HTML)
    try:
        plot_latent_space_3d(X, cluster_labels,
                             save_path=str(figures_dir / "pca_3d_clusters.html"))
        print("PCA 3D interactive saved.")
    except Exception as e:
        print(f"PCA 3D skipped ({e})")

    # EDA advanced summary
    plot_eda_advanced_summary(df_meta, X, cluster_labels,
                              save_dir=figures_dir)
    print("EDA advanced summary saved.")

    # =========================================================================
    # Fase 3e: Export K-Means Model
    # =========================================================================
    print("\n===== FASE 3e: EXPORTACIÓN =====")
    with open(models_dir / "kmeans.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    print(f"K-Means model saved to models/kmeans.pkl (K={int(best_k)})")

    print("\n===== PIPELINE COMPLETADO =====")
    print(f"Modelos guardados en: {models_dir}")
    print(f"Figuras guardadas en: {figures_dir}")


if __name__ == "__main__":
    main()
