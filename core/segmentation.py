"""BÖLÜTLEME (segmentasyon), MORFOLOJİ ve KENAR BULMA"""
from __future__ import annotations

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1) EŞİKLEME (Hafta 7)
# ---------------------------------------------------------------------------
def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu yöntemi - slayttaki ödevin Python karşılığı: function T = otsu(I)."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()                      # olasılık yoğunluğu (normalize histogram)
    levels = np.arange(256)
    w0 = np.cumsum(p)                          # 0..T arası grubun ağırlığı
    w1 = 1.0 - w0
    cum_mean = np.cumsum(p * levels)
    mu_total = cum_mean[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = cum_mean / w0
        mu1 = (mu_total - cum_mean) / w1
        sigma_b = w0 * w1 * (mu0 - mu1) ** 2
    sigma_b = np.nan_to_num(sigma_b)
    return int(np.argmax(sigma_b))


def iterative_threshold(gray: np.ndarray, tol: float = 0.5, max_iter: int = 100) -> float:
    """Hafta 7 - iteratif eşik bulma algoritması (slayttaki 5 adım)."""
    f = gray.astype(np.float64).ravel()
    t = (f.min() + f.max()) / 2.0
    for _ in range(max_iter):
        g1, g2 = f[f >= t], f[f < t]
        if g1.size == 0 or g2.size == 0:
            break
        t_new = (g1.mean() + g2.mean()) / 2.0
        if abs(t_new - t) < tol:
            return float(t_new)
        t = t_new
    return float(t)


def hue_double_threshold(hsv: np.ndarray, bands, s_min: int, v_min: int) -> np.ndarray:
    """Renk tonu kanalında ÇİFT EŞİKLEME (Hafta 7: T1 < f(x,y) < T2)."""
    h, s, v = cv2.split(hsv)
    mask = np.zeros(h.shape, np.uint8)
    for lo, hi in bands:
        mask |= ((h >= lo) & (h <= hi)).astype(np.uint8)
    mask &= ((s >= s_min) & (v >= v_min)).astype(np.uint8)
    return mask * 255


def otsu_on_channel(channel: np.ndarray) -> tuple[np.ndarray, int]:
    """Tek bir kanalda (ör. doygunluk) kendi Otsu'muzla ikili maske üretir."""
    t = otsu_threshold(channel)
    return ((channel > t).astype(np.uint8) * 255), t


# ---------------------------------------------------------------------------
# 2) K-MEANS KÜMELEME (Kümeleme dersi)
# ---------------------------------------------------------------------------
def kmeans_numpy(X: np.ndarray, k: int, max_iter: int = 30, tol: float = 1e-3,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """K-means'in slayttaki adımlarla sıfırdan yazılmış hali."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float64)
    # k-means++ başlangıcı
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        centers.append(X[rng.choice(len(X), p=probs)])
    C = np.array(centers)
    history = []
    labels = np.zeros(len(X), int)
    for _ in range(max_iter):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)       # N x k uzaklık matrisi
        labels = d.argmin(1)
        J = float(d[np.arange(len(X)), labels].sum())
        history.append(J)
        for j in range(k):
            if np.any(labels == j):
                C[j] = X[labels == j].mean(0)
        if len(history) > 1 and abs(history[-2] - J) / max(history[-2], 1e-9) < tol:
            break
    return labels, C, history


def kmeans_segment(img_bgr: np.ndarray, k: int = 4, sample: int = 6000, seed: int = 0):
    """Lab uzayının a-b kanallarında k-means renk bölütlemesi."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    ab = lab[:, :, 1:].reshape(-1, 2).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ab), size=min(sample, len(ab)), replace=False)
    _, centers, history = kmeans_numpy(ab[idx], k, seed=seed)
    d = ((ab[:, None, :] - centers[None]) ** 2).sum(-1)
    labels = d.argmin(1).reshape(img_bgr.shape[:2])
    return labels, centers, history


def kmeans_fruit_mask(img_bgr: np.ndarray, bands, s_min: int, k: int = 4):
    """K-means kümelerinden, merkez rengi meyvenin renk aralığına düşenleri seçer."""
    labels, centers, history = kmeans_segment(img_bgr, k)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(labels.shape, np.uint8)
    for j in range(k):
        sel = labels == j
        if not sel.any():
            continue
        h_med = np.median(hsv[:, :, 0][sel])
        s_med = np.median(hsv[:, :, 1][sel])
        in_band = any(lo <= h_med <= hi for lo, hi in bands)
        if in_band and s_med >= s_min:
            mask[sel] = 255
    return mask, labels, history


def label_colors(labels: np.ndarray) -> np.ndarray:
    """Küme etiketlerini görselleştirmek için renklendirir."""
    palette = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200],
                        [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230]], np.uint8)
    return palette[labels % len(palette)]


# ---------------------------------------------------------------------------
# 3) MORFOLOJİ (Ders 6)
# ---------------------------------------------------------------------------
def structuring_element(size: int) -> np.ndarray:
    """Disk biçimli yapı elemanı."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def clean_mask(mask: np.ndarray, open_size: int = 5, close_size: int = 11,
               max_hole_ratio: float | None = None) -> dict:
    """Ders 6: AÇMA sonra KAPAMA, ardından delik doldurma."""
    steps = {}
    k_open = structuring_element(open_size)
    k_close = structuring_element(close_size)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    steps["acma"] = opened
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)
    steps["kapama"] = closed
    max_area = None if max_hole_ratio is None else max_hole_ratio * mask.size
    filled = fill_holes(closed, max_area)
    steps["delik_doldurma"] = filled
    return steps


def fill_holes(mask: np.ndarray, max_area: float | None = None) -> np.ndarray:
    """Kapalı iç boşlukları doldurur."""
    h, w = mask.shape
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)          # dış arka planı doldur
    holes = cv2.bitwise_not(ff)[1:-1, 1:-1]          # dışarıdan ulaşılamayan siyahlar = delik
    if max_area is not None:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
        big = np.where(stats[:, cv2.CC_STAT_AREA] > max_area)[0]
        big = big[big > 0]
        holes[np.isin(lab, big)] = 0
    return cv2.bitwise_or(mask, holes)


def boundary(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Ders 6 - Sınır çıkarma:  beta(A) = A - (A ⊖ B)."""
    eroded = cv2.erode(mask, structuring_element(width))
    return cv2.subtract(mask, eroded)


# ---------------------------------------------------------------------------
# 4) BİRBİRİNE DEĞEN NESNELERİ AYIRMA + ETİKETLEME (Ders 2, Hafta 7)
# ---------------------------------------------------------------------------
def split_touching(mask: np.ndarray, img_bgr: np.ndarray, min_dist_ratio: float = 0.45,
                   use_edges: bool = True) -> np.ndarray:
    """Mesafe dönüşümü + watershed ile birbirine değen meyveleri ayırır."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    if use_edges:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        edges = canny_auto(cv2.GaussianBlur(gray, (5, 5), 0))
        edges = cv2.dilate(edges, structuring_element(3))
        sep = cv2.bitwise_and(mask, cv2.bitwise_not(edges))
        sep = cv2.morphologyEx(sep, cv2.MORPH_OPEN, structuring_element(3))
    else:
        sep = mask
    dist = cv2.distanceTransform(sep, cv2.DIST_L2, 5)
    if dist.max() == 0:
        return label_components(mask)
    rough = peak_local_max(dist, min_distance=3, threshold_abs=2, labels=(sep > 0).astype(int))
    # Yarıçap tahmini: sap/yansıma küçük tepeler ürettiği için ortanca yerine %90'lık dilim
    r_est = float(np.percentile(dist[tuple(rough.T)], 90)) if len(rough) else float(dist.max())
    # Mesafe haritasını düzgünleştir (sigma ~ r/3)
    dist = cv2.GaussianBlur(dist, (0, 0), max(1.0, r_est / 3))
    peaks = peak_local_max(dist, min_distance=max(3, int(r_est)),
                           threshold_abs=max(1.0, r_est * min_dist_ratio * 0.6),
                           labels=label_components(mask), exclude_border=False)
    markers = np.zeros(mask.shape, np.int32)
    for i, (y, x) in enumerate(peaks, 1):
        markers[y, x] = i
    if len(peaks) == 0:
        return label_components(mask)
    labels = watershed(-dist, markers, mask=mask > 0).astype(np.int32)
    # Çok küçük parçaları (ortanca nesnenin 1/4'ünden küçük) at: sap, yaprak, yansıma
    areas = np.bincount(labels.ravel())[1:]
    if len(areas):
        med = np.median(areas[areas > 0])
        small = np.where(areas < 0.25 * med)[0] + 1
        labels[np.isin(labels, small)] = 0
    return labels


def grid_regions(labels: np.ndarray, max_ratio: float = 0.25, cells: int = 3) -> tuple[np.ndarray, bool]:
    """Çok büyük (iç içe geçmiş) nesneleri ızgara bölgelerine böler."""
    h, w = labels.shape
    out = np.zeros_like(labels)
    k = 0
    used = False
    for i in range(1, labels.max() + 1):
        region = labels == i
        if region.sum() > max_ratio * h * w:
            used = True
            ys, xs = np.where(region)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            for gy in range(cells):
                for gx in range(cells):
                    cell = np.zeros_like(region)
                    cell[y0 + (y1 - y0) * gy // cells: y0 + (y1 - y0) * (gy + 1) // cells,
                         x0 + (x1 - x0) * gx // cells: x0 + (x1 - x0) * (gx + 1) // cells] = True
                    part = region & cell
                    if part.sum() > 0.3 * cell.sum():
                        k += 1
                        out[part] = k
        elif region.any():
            k += 1
            out[region] = k
    return out, used


def fill_holes_per_object(labels: np.ndarray) -> np.ndarray:
    """Her nesnenin KENDİ içindeki delikleri doldurur."""
    out = labels.copy()
    for i in range(1, labels.max() + 1):
        obj = (labels == i).astype(np.uint8) * 255
        if not obj.any():
            continue
        filled = fill_holes(obj) > 0
        out[filled & (out == 0)] = i
    return out


def label_components(mask: np.ndarray) -> np.ndarray:
    """Bağlantılı bileşen etiketleme (Ders 2: 8-komşuluk, N8(p))."""
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    return labels.astype(np.int32)


# ---------------------------------------------------------------------------
# 5) KENAR BULMA (Kenar belirleme dersi)
# ---------------------------------------------------------------------------
def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Sobel gradyan genliği |∇f| = sqrt(Gx^2 + Gy^2) (slayttaki MATLAB döngüsü)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian_of_gaussian(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """LoG (Marr-Hildreth): önce Gauss ile gürültü bastır, sonra Laplacian."""
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny_auto(gray: np.ndarray) -> np.ndarray:
    """Canny: Gauss yumuşatma + Sobel gradyanı + maksimum olmayanı bastırma + çift eşik ve histerezis."""
    t = otsu_threshold(gray)
    return cv2.Canny(gray, max(5, t // 2), max(10, t))
