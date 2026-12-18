"""ÜRÜN TANIMA (Mod 1) - klasik makine öğrenmesi"""
from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

from . import config
from .features import extract_features, augment
from .preprocessing import resize_antialias, denoise

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_models() -> dict:
    return {
        "k-NN": make_pipeline(StandardScaler(),
                              KNeighborsClassifier(n_neighbors=config.KNN_K, weights="distance")),
        # Olasılık (güven) değeri için SVM çıktısı Platt ölçeklemesiyle kalibre edilir.
        "SVM": make_pipeline(StandardScaler(),
                             CalibratedClassifierCV(SVC(kernel="rbf", C=10, gamma="scale"),
                                                    ensemble=False, cv=3)),
    }


def _prep(img):
    return denoise(resize_antialias(img, 512), 3)


def load_dataset(train_dir: Path = config.TRAIN_DIR, use_augment: bool = True, verbose: bool = True):
    """data/train/<urun_id>/*.jpg klasör yapısından öznitelik matrisi üretir."""
    rng = np.random.default_rng(0)
    X, y, groups, orig = [], [], [], []
    gid = 0
    classes = sorted(p.name for p in Path(train_dir).iterdir() if p.is_dir())
    for cls in classes:
        files = [f for f in sorted((Path(train_dir) / cls).iterdir()) if f.suffix.lower() in IMG_EXT]
        if verbose:
            print(f"  {cls:<25} {len(files):>3} fotoğraf")
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = _prep(img)
            variants = [img] + (augment(img, rng) if use_augment else [])
            for j, v in enumerate(variants):
                X.append(extract_features(v))
                y.append(cls)
                groups.append(gid)
                orig.append(j == 0)
            gid += 1
    return np.array(X), np.array(y), np.array(groups), np.array(orig)


def evaluate(X, y, groups, orig=None, n_splits: int = 5) -> dict:
    """Gruplu k-katlı çapraz doğrulama."""
    from sklearn.model_selection import StratifiedGroupKFold
    # Her sınıfta kaç ORİJİNAL fotoğraf var? Kat sayısı bundan fazla olamaz.
    n_min = min(len(np.unique(groups[y == c])) for c in np.unique(y))
    k = max(2, min(n_splits, n_min))
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    results = {}
    labels = sorted(set(y))
    for name, model in build_models().items():
        pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
        m = orig if orig is not None else np.ones(len(y), bool)
        yt, yp = y[m], pred[m]
        results[name] = {
            "accuracy": accuracy_score(yt, yp),
            "confusion": confusion_matrix(yt, yp, labels=labels),
            "report": classification_report(yt, yp, labels=labels, zero_division=0),
            "labels": labels,
        }
    return results


def train_and_save(X, y, path: Path = config.MODEL_PATH, scores: dict | None = None):
    models = build_models()
    for m in models.values():
        m.fit(X, y)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "classes": sorted(set(y)),
                 "scores": {k: v["accuracy"] for k, v in (scores or {}).items()}}, path, compress=3)
    return models


def load_models(path: Path = config.MODEL_PATH):
    if not Path(path).exists():
        return None
    return joblib.load(path)


def predict(bundle: dict, img_bgr: np.ndarray, model_name: str = "SVM", top: int = 3):
    """En olası 'top' ürünü olasılıklarıyla döndürür."""
    model = bundle["models"][model_name]
    f = extract_features(_prep(img_bgr))[None]
    proba = model.predict_proba(f)[0]
    classes = model.classes_
    order = np.argsort(proba)[::-1][:top]
    return [(classes[i], float(proba[i])) for i in order]
