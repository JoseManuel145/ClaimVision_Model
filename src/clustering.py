import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from pathlib import Path
import json


def train_classifier(X_train, y_train, model_type="rf", cfg=None):
    seed = cfg.seed if cfg else 42
    if model_type == "rf":
        params = cfg.classification["rf"] if cfg else {}
        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 200),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 5),
            class_weight=params.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=-1,
        )
    elif model_type == "svm":
        params = cfg.classification["svm"] if cfg else {}
        model = SVC(
            C=params.get("C", 1.0),
            kernel=params.get("kernel", "rbf"),
            class_weight=params.get("class_weight", "balanced"),
            probability=True,
            random_state=seed,
        )
    else:
        raise ValueError(f"Modelo no soportado: {model_type}")

    model.fit(X_train, y_train)
    return model


def evaluate_classifier(model, X_test, y_test, label_names=None):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    n_classes = len(np.unique(y_test))
    average = "macro" if n_classes > 2 else "binary"

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average=average, zero_division=0)),
    }

    if y_proba is not None:
        y_bin = label_binarize(y_test, classes=sorted(np.unique(y_test)))
        if n_classes == 2:
            y_bin = np.hstack([1 - y_bin, y_bin])
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_bin, y_proba, multi_class="ovr", average=average))
        except ValueError:
            metrics["roc_auc"] = None

    return metrics, y_pred, y_proba


def cross_validate_model(X, y, model_type="rf", cfg=None, cv=5):
    seed = cfg.seed if cfg else 42
    model = train_classifier(X, y, model_type=model_type, cfg=cfg)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    return {
        "mean_f1": float(scores.mean()),
        "std_f1": float(scores.std()),
        "scores": scores.tolist(),
    }


def get_feature_importance(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return None
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    return pd.DataFrame({
        "feature": [feature_names[i] for i in indices],
        "importance": importances[indices],
    })


def build_confusion_matrix(y_true, y_pred, label_names=None, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    if label_names:
        labels = sorted(set(y_true))
        index = [label_names.get(i, str(i)) for i in labels]
        columns = [label_names.get(i, str(i)) for i in labels]
    else:
        index = None
        columns = None
    df_cm = pd.DataFrame(cm, index=index, columns=columns)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df_cm.to_csv(save_path)
    return df_cm


def classification_report_df(y_true, y_pred, label_names=None):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T
    if label_names:
        rename = {}
        for k in list(df.index):
            if k in [str(i) for i in label_names.keys()]:
                rename[k] = label_names.get(int(k), k)
        df = df.rename(index=rename)
    return df


def split_data(X, y, val_split=0.2, seed=42):
    return train_test_split(X, y, test_size=val_split, random_state=seed, stratify=y)


def scale_features(X_train, X_test=None):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None
    return X_train_scaled, X_test_scaled, scaler
