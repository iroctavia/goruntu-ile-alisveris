"""Temel doğrulama testleri:  python -m pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import segmentation as seg  # noqa: E402


def test_otsu_opencv_ile_ayni():
    """Kendi yazdığımız Otsu, OpenCV'nin Otsu'su ile aynı eşiği bulmalı (slayttaki ödev ölçütü: fark <= 1-2)."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        img = np.concatenate([rng.normal(60, 15, 5000), rng.normal(170, 20, 3000)])
        img = np.clip(img, 0, 255).astype(np.uint8).reshape(80, 100)
        ours = seg.otsu_threshold(img)
        cv_t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert abs(ours - cv_t) <= 1


def test_iteratif_esik_slayt_ornegi():
    """Hafta 7 slaytındaki 4x4 örnek: sonuç T = 109.875 olmalı."""
    img = np.array([[10, 12, 15, 11], [13, 200, 210, 14], [12, 205, 215, 13], [11, 14, 12, 10]], np.uint8)
    assert abs(seg.iterative_threshold(img) - 109.875) < 1e-6


def test_kmeans_J_azalir():
    """K-means amaç fonksiyonu J her turda artmamalı."""
    rng = np.random.default_rng(1)
    X = np.concatenate([rng.normal(c, 1.0, (200, 2)) for c in [(0, 0), (8, 8), (0, 8)]])
    labels, C, J = seg.kmeans_numpy(X, 3)
    assert all(a >= b - 1e-9 for a, b in zip(J, J[1:]))
    assert len(set(labels)) == 3


def test_sinir_cikarma():
    """Ders 6: beta(A) = A - (A ⊖ B) yalnızca kenar piksellerini bırakmalı."""
    m = np.zeros((50, 50), np.uint8)
    cv2.rectangle(m, (10, 10), (40, 40), 255, -1)
    b = seg.boundary(m, 3)
    assert b[25, 25] == 0 and b[10, 25] == 255


def test_delik_doldurma():
    m = np.zeros((50, 50), np.uint8)
    cv2.circle(m, (25, 25), 15, 255, -1)
    cv2.circle(m, (25, 25), 5, 0, -1)
    assert seg.fill_holes(m)[25, 25] == 255
