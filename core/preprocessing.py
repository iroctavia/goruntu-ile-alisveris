"""ÖN İŞLEME (pre-processing)"""
from __future__ import annotations

import cv2
import numpy as np

from . import config


def load_image(data: bytes) -> np.ndarray:
    """Byte dizisini (yüklenen dosya / kamera) OpenCV BGR görüntüsüne çevirir."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Görüntü okunamadı (desteklenen: JPG, PNG, BMP, WEBP).")
    return img


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_antialias(img: np.ndarray, max_side: int = config.MAX_SIDE) -> np.ndarray:
    """Uzun kenarı max_side olacak şekilde yeniden örnekler."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img.copy()
    # Ölçek ne kadar küçükse o kadar güçlü yumuşatma (sigma ~ 1/(2*scale))
    sigma = max(0.5, 0.5 / scale)
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    return cv2.resize(blurred, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def denoise(img: np.ndarray, ksize: int = config.MEDIAN_KSIZE) -> np.ndarray:
    """Medyan filtre (Ders 4, lineer olmayan komşuluk işlemi)."""
    return cv2.medianBlur(img, ksize)


def clahe_on_lightness(img: np.ndarray) -> np.ndarray:
    """Lab uzayının yalnızca L (aydınlık) kanalına CLAHE uygular."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=(config.CLAHE_GRID,) * 2)
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)


def gray_world_white_balance(img: np.ndarray) -> np.ndarray:
    """Gri-dünya (gray world) beyaz dengesi."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    f *= gray / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def histogram_stretch(gray: np.ndarray, low_pct: float = 1, high_pct: float = 99) -> np.ndarray:
    """Histogram (kontrast) germe - Dönüşümler dersi, MATLAB'daki imadjust karşılığı."""
    a, b = np.percentile(gray, [low_pct, high_pct])
    if b - a < 1:
        return gray.copy()
    out = (gray.astype(np.float32) - a) * 255.0 / (b - a)
    return np.clip(out, 0, 255).astype(np.uint8)


def preprocess(img: np.ndarray, white_balance: bool = False, use_clahe: bool = True) -> dict:
    """Tüm ön işleme hattı. Ara adımları sözlükte döndürür (arayüzde gösterilir)."""
    steps = {}
    x = resize_antialias(img)
    steps["1_yeniden_ornekleme"] = x
    x = denoise(x)
    steps["2_medyan_filtre"] = x
    if white_balance:
        x = gray_world_white_balance(x)
        steps["3_beyaz_dengesi"] = x
    if use_clahe:
        x = clahe_on_lightness(x)
        steps["4_clahe"] = x
    steps["sonuc"] = x
    return steps
