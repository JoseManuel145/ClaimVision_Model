#!/usr/bin/env python3
"""
Pipeline Supervisado: Clasificación de daños en vehículos (Claim Vision Dataset)
Entrena Random Forest y SVM sobre features extraídos (Color Histogram, HOG, LBP).
"""

import sys, os, time, json, pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from skimage.feature import hog, local_binary_pattern
from skimage.color import rgb2gray

from src.config import Config
from src.utils import set_seed
from src.clustering import (
    train_classifier,
    evaluate_classifier,
    get_feature_importance,
    build_confusion_matrix,
    classification_report_df,
    split_data,
)

LABEL_NAMES = {
    1: "Crack", 2: "Scratch", 3: "Flat tire",
    4: "Dent", 5: "Glass shatter", 6: "Lamp broken",
}

IMG_SIZE = 64


def load_images(img_dir, img_size=IMG_SIZE, max_images=None):
    files = sorted(os.listdir(img_dir), key=lambda x: int(x.split(".")[0]))
    if max_images and max_images < len(files):
        files = files[:max_images]
    images = []
    for fname in files:
        with Image.open(img_dir / fname) as img:
            img = img.resize((img_size, img_size), Image.LANCZOS)
            images.append(np.array(img))
    return np.array(images)


def extract_features(img):
    hist_r = np.histogram(img[:, :, 0], bins=32, range=(0, 256))[0]
    hist_g = np.histogram(img[:, :, 1], bins=32, range=(0, 256))[0]
    hist_b = np.histogram(img[:, :, 2], bins=32, range=(0, 256))[0]
    color_feats = np.concatenate([hist_r, hist_g, hist_b])

    gray = rgb2gray(img)
    hog_feats = hog(gray, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                    feature_vector=True, channel_axis=None)

    lbp = local_binary_pattern(gray, P=24, R=3, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 27), range=(0, 26))
    lbp_hist = lbp_hist.astype(float)

    return np.concatenate([color_feats, hog_feats, lbp_hist])


def main():
    cfg = Config()
    set_seed(cfg.seed)

    models_dir = Path(cfg.models_dir)
    figures_dir = Path(cfg.figures_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(cfg.data["csv_path"])
    img_dir = Path(cfg.data["images_dir"])

    print("=" * 60)
    print("PIPELINE SUPERVISADO — CLAIM VISION DATASET")
    print("=" * 60)

    # =========================================================================
    # Fase 1: Carga de datos
    # =========================================================================
    print("\n===== FASE 1: CARGA DE DATOS =====")
    df = pd.read_csv(csv_path)
    y_true = df["label"].values
    print(f"Registros: {len(df)}")
    print(f"Distribución de clases:")
    for label_id in sorted(LABEL_NAMES):
        count = (y_true == label_id).sum()
        print(f"  {LABEL_NAMES[label_id]:20s} {count:5d} ({count / len(y_true) * 100:5.1f}%)")

    # =========================================================================
    # Fase 2: Carga y redimensionamiento de imágenes
    # =========================================================================
    print(f"\n===== FASE 2: CARGA DE IMÁGENES =====")
    t0 = time.time()
    X_raw = load_images(img_dir, IMG_SIZE)
    t1 = time.time()
    print(f"Forma: {X_raw.shape}")
    print(f"Tiempo: {round(t1 - t0, 1)} s")

    # =========================================================================
    # Fase 3: Extracción de features
    # =========================================================================
    print(f"\n===== FASE 3: EXTRACCIÓN DE FEATURES =====")
    t0 = time.time()
    features_list = []
    for i in range(len(X_raw)):
        feats = extract_features(X_raw[i])
        features_list.append(feats)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(X_raw)} procesadas...")

    X_feats = np.array(features_list)
    t1 = time.time()
    print(f"Features extraidos: {X_feats.shape}")
    print(f"Tiempo: {round(t1 - t0, 1)} s")

    # =========================================================================
    # Fase 4: Preprocesamiento (Scaler + PCA)
    # =========================================================================
    print(f"\n===== FASE 4: PREPROCESAMIENTO =====")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_feats)

    pca = PCA(n_components=0.95, random_state=cfg.seed)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Features originales: {X_feats.shape[1]}")
    print(f"Componentes PCA (95% varianza): {pca.n_components_}")
    print(f"Forma final: {X_pca.shape}")

    # Guardar scaler y PCA
    with open(models_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(models_dir / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)
    print("Scaler y PCA guardados.")

    # =========================================================================
    # Fase 5: Split train/test
    # =========================================================================
    print(f"\n===== FASE 5: SPLIT TRAIN/TEST =====")
    X_train, X_test, y_train, y_test = split_data(
        X_pca, y_true, val_split=cfg.classification["test_size"], seed=cfg.seed
    )
    print(f"Train: {X_train.shape[0]} muestras")
    print(f"Test:  {X_test.shape[0]} muestras")

    # =========================================================================
    # Fase 6: Entrenamiento
    # =========================================================================
    print(f"\n===== FASE 6: ENTRENAMIENTO =====")
    print("Entrenando Random Forest...")
    t0 = time.time()
    rf_model = train_classifier(X_train, y_train, model_type="rf", cfg=cfg)
    rf_time = time.time() - t0
    print(f"RF entrenado en {rf_time:.1f}s")

    print("Entrenando SVM...")
    t0 = time.time()
    svm_model = train_classifier(X_train, y_train, model_type="svm", cfg=cfg)
    svm_time = time.time() - t0
    print(f"SVM entrenado en {svm_time:.1f}s")

    # =========================================================================
    # Fase 7: Evaluación
    # =========================================================================
    print(f"\n===== FASE 7: EVALUACIÓN =====")
    rf_metrics, rf_y_pred, rf_y_proba = evaluate_classifier(rf_model, X_test, y_test, LABEL_NAMES)
    svm_metrics, svm_y_pred, svm_y_proba = evaluate_classifier(svm_model, X_test, y_test, LABEL_NAMES)

    print("\n" + "=" * 60)
    print("MÉTRICAS DE CLASIFICACIÓN")
    print("=" * 60)
    metrics_df = pd.DataFrame({
        "Random Forest": rf_metrics,
        "SVM": svm_metrics,
    }).T.round(4)
    print(metrics_df.to_string())

    print("\n" + "=" * 60)
    print("RANDOM FOREST — Classification Report")
    print("=" * 60)
    rf_report = classification_report_df(y_test, rf_y_pred, LABEL_NAMES)
    print(rf_report.to_string())

    print("\n" + "=" * 60)
    print("SVM — Classification Report")
    print("=" * 60)
    svm_report = classification_report_df(y_test, svm_y_pred, LABEL_NAMES)
    print(svm_report.to_string())

    # Feature importance (RF)
    feat_imp = get_feature_importance(rf_model, [f"feat_{i}" for i in range(X_pca.shape[1])])
    if feat_imp is not None:
        print("\nTop 10 features más importantes (RF):")
        print(feat_imp.head(10).to_string(index=False))

    # =========================================================================
    # Fase 8: Exportación
    # =========================================================================
    print(f"\n===== FASE 8: EXPORTACIÓN =====")
    with open(models_dir / "rf_model.pkl", "wb") as f:
        pickle.dump(rf_model, f)
    with open(models_dir / "svm_model.pkl", "wb") as f:
        pickle.dump(svm_model, f)
    print("Modelos guardados: rf_model.pkl, svm_model.pkl")

    all_metrics = {
        "random_forest": rf_metrics,
        "svm": svm_metrics,
        "rf_time_s": rf_time,
        "svm_time_s": svm_time,
        "pca_components": int(pca.n_components_),
        "original_features": int(X_feats.shape[1]),
        "test_size": cfg.classification["test_size"],
        "n_samples": len(df),
    }
    with open(models_dir / "classification_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("Métricas guardadas: classification_metrics.json")

    print("\n===== PIPELINE COMPLETADO =====")


if __name__ == "__main__":
    main()
