"""ÖZNİTELİK ÇIKARMA (Mod 1 - ürün tanıma)"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import hog

from . import config
from .segmentation import canny_auto, fill_holes, structuring_element


def isolate_product(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Ürünü arka plandan kabaca ayırıp kırpar."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = canny_auto(cv2.GaussianBlur(gray, (5, 5), 0))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, structuring_element(15))
    filled = fill_holes(closed)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if 0.05 * h * w < area < 0.98 * h * w:
            x, y, bw, bh = cv2.boundingRect(c)
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            return img_bgr[y:y + bh, x:x + bw], mask[y:y + bh, x:x + bw], (x, y, bw, bh)
    x, y = int(0.1 * w), int(0.1 * h)
    bw, bh = int(0.8 * w), int(0.8 * h)
    crop = img_bgr[y:y + bh, x:x + bw]
    return crop, np.full(crop.shape[:2], 255, np.uint8), (x, y, bw, bh)


def color_histogram(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, list(config.HIST_BINS), [0, 180, 0, 256, 0, 256])
    hist = hist.flatten()
    return hist / max(hist.sum(), 1e-9)          # L1 normalizasyon: boyuttan bağımsız


def color_moments(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if mask is not None:
        lab = lab[mask.reshape(-1) > 0]
    if len(lab) == 0:
        return np.zeros(6, np.float32)
    return np.concatenate([lab.mean(0), lab.std(0)]) / 255.0


def hog_features(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, config.HOG_SIZE, interpolation=cv2.INTER_AREA)
    return hog(gray, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def edge_density(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    e = canny_auto(gray)
    return np.array([(e > 0).mean()], np.float32)


def extract_features(img_bgr: np.ndarray, isolate: bool = True) -> np.ndarray:
    if isolate:
        crop, mask, _ = isolate_product(img_bgr)
    else:
        crop, mask = img_bgr, None
    return np.concatenate([
        color_histogram(crop, mask),
        color_moments(crop, mask),
        hog_features(crop),
        edge_density(crop),
    ]).astype(np.float32)


def augment(img_bgr: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Az sayıda fotoğrafla çalışabilmek için veri çoğaltma (data augmentation)."""
    out = [cv2.flip(img_bgr, 1)]
    h, w = img_bgr.shape[:2]
    for _ in range(2):
        ang = rng.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.9, 1.1))
        r = cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        a, b = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
        out.append(cv2.convertScaleAbs(r, alpha=a, beta=b))
    out.append(cv2.GaussianBlur(img_bgr, (5, 5), 1.2))
    return out
