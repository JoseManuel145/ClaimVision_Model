# ClaimVision EDA — Análisis Exploratorio de Daños Vehiculares

Pipeline de análisis, entrenamiento de autoencoder y clustering K-Means para el dataset **Claim Vision** (6 tipos de daño: Crack, Scratch, Dent, Flat tire, Glass shatter, Lamp broken).

## Pipeline

| Fase | Descripción |
|------|-------------|
| **1. Preprocesamiento** | Carga de imágenes, transforms (resize 128×128, augmentation) |
| **2a. Autoencoder** | Entrenamiento de CNN desde cero (Encoder + Decoder) |
| **2b. Evaluación** | MSE, PSNR, SSIM, reconstrucciones visuales |
| **2c. Exportar Encoder** | Guarda pesos y config para el servicio de inferencia |
| **3a. Vectores latentes** | Extracción con encoder entrenado |
| **3b. K-Means** | Validación de K (silhouette) y entrenamiento |
| **3c. Evaluación** | Silhouette, Davies-Bouldin, ARI, NMI, matriz de contingencia |
| **3d. Visualización** | PCA, t-SNE, UMAP 2D/3D, distribución de clústeres |
| **3e. Exportación** | `kmeans.pkl` listo para el servicio de inferencia |

## Requisitos

- Python 3.11+
- PyTorch, torchvision
- scikit-learn, pandas, numpy
- matplotlib, plotly, umap-learn
- Pillow, PyYAML

## Configuración

Editar `config.yaml`:

```yaml
data:
  csv_path: ../Claim_Vision_Data/train.csv
  images_dir: ../Claim_Vision_Data/images
  img_size: 128

autoencoder:
  latent_dim: 128
  enc_channels: [32, 64, 128, 256]
  epochs: 100

clustering:
  k_min: 2
  k_max: 12
```

## Ejecutar

```bash
python run_pipeline.py
```

Ejecuta todas las fases secuencialmente. Los modelos se guardan en `models/` y las figuras en `figures/`.

## Estructura

```
├── config.yaml              # Parámetros del pipeline
├── run_pipeline.py           # Pipeline completo
├── src/
│   ├── data.py               # Dataset y dataloaders
│   ├── model.py              # Autoencoder (Encoder + Decoder)
│   ├── train.py              # Entrenamiento con early stopping
│   ├── evaluate.py           # Métricas de reconstrucción
│   ├── features.py           # Extracción de vectores latentes
│   ├── clustering.py         # K-Means, validación y evaluación
│   ├── visualization.py      # PCA, t-SNE, UMAP, gráficas
│   └── config.py             # Cargador de YAML
├── notebooks/
│   └── 00_pipeline_completo.ipynb
├── models/                   # Outputs del pipeline
├── figures/                  # Gráficas generadas
├── clustering_output/        # Evaluación de clustering manual
└── clustering_analysis.ipynb
```

## Outputs

- `models/encoder_best.pth` — encoder entrenado
- `models/kmeans.pkl` — modelo K-Means
- `models/cluster_mapping.json` — mapeo clúster → tipo de daño (generado manualmente)
- `figures/*.png` — visualizaciones del espacio latente
- `figures/*.html` — gráficos 3D interactivos (PCA)
