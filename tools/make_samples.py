"""
Örnek veri üretici.

Ne üretir?
  1) data/urunler.csv ve data/fiyatlar.csv  -> TEMSİLİ fiyat veritabanı
  2) data/train/<urun_id>/sentetik_XX.png    -> kodun uçtan uca çalıştığını
     göstermek için bilgisayarda çizilmiş YAPAY ambalaj görüntüleri
  3) data/ornek_goruntuler/                 -> yapay meyve reyonu ve ürün test görüntüleri

Yapay görüntüler yalnızca "kod çalışıyor mu" testi içindir. Gerçek sunum için
kendi fotoğraflarınızı data/train/<urun_id>/ klasörlerine koyup
`python tools/train.py` ile modeli yeniden eğitin.

Çalıştırma:  python tools/make_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.prices import generate_prices  # noqa: E402

RNG = np.random.default_rng(42)

# urun_id, ad, kategori, birim, taban fiyat (TL, temsili), çizim: (şekil, ana renk BGR, ikinci renk BGR)
URUNLER = [
    ("sutlu_cikolata_80g", "Sütlü Çikolata 80 g", "Atıştırmalık", "adet", 42.5, ("bar", (140, 40, 90), (255, 255, 255))),
    ("bitter_cikolata_80g", "Bitter Çikolata %70 80 g", "Atıştırmalık", "adet", 55.0, ("bar", (30, 30, 30), (40, 170, 230))),
    ("findikli_gofret", "Fındıklı Gofret 36 g", "Atıştırmalık", "adet", 15.0, ("bar", (40, 120, 220), (30, 60, 120))),
    ("kakaolu_biskuvi", "Kakaolu Bisküvi 300 g", "Atıştırmalık", "paket", 38.0, ("box", (40, 40, 160), (60, 210, 250))),
    ("findik_kremasi_400g", "Kakaolu Fındık Kreması 400 g", "Kahvaltılık", "kavanoz", 189.9, ("jar", (40, 60, 110), (230, 230, 230))),
    ("sut_1l", "Tam Yağlı Süt 1 L", "Süt Ürünleri", "kutu", 39.5, ("box", (230, 230, 230), (200, 120, 30))),
    ("makarna_500g", "Spagetti Makarna 500 g", "Temel Gıda", "paket", 24.9, ("bag", (190, 80, 20), (80, 200, 240))),
    ("kola_1l", "Kola 1 L", "İçecek", "şişe", 45.0, ("bottle", (30, 30, 200), (240, 240, 240))),
    ("patates_cipsi_150g", "Patates Cipsi 150 g", "Atıştırmalık", "paket", 49.9, ("bag", (40, 200, 240), (30, 30, 200))),
    ("muz_kg", "Muz (kg)", "Meyve-Sebze", "kg", 79.9, ("banana", (40, 210, 235), (30, 80, 90))),
]


def write_price_db():
    rows_p, rows_f = [], []
    for uid, ad, kat, birim, taban, _ in URUNLER:
        rows_p.append({"urun_id": uid, "ad": ad, "kategori": kat, "birim": birim, "kaynak": "sentetik"})
        rows_f += generate_prices(uid, taban, RNG)
    pd.DataFrame(rows_p).to_csv(config.PRODUCTS_CSV, index=False)
    pd.DataFrame(rows_f).to_csv(config.PRICES_CSV, index=False)


# ---------------------------------------------------------------------------
# Yapay görüntü çizim yardımcıları
# ---------------------------------------------------------------------------
def background(h, w):
    kind = RNG.integers(3)
    base = RNG.integers(90, 220, 3)
    img = np.full((h, w, 3), base, np.uint8)
    if kind == 1:   # ahşap masa benzeri çizgili doku
        for y in range(0, h, int(RNG.integers(6, 14))):
            cv2.line(img, (0, y), (w, y + int(RNG.integers(-8, 8))), tuple(int(c) for c in base * 0.8), 2)
    elif kind == 2:  # gradyan (yandan gelen ışık)
        g = np.linspace(0.7, 1.2, w)[None, :, None]
        img = np.clip(img * g, 0, 255).astype(np.uint8)
    noise = RNG.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def draw_product(shape, c1, c2, size=(480, 480)):
    h, w = size
    img = background(h, w)
    cx, cy = w // 2 + int(RNG.integers(-30, 30)), h // 2 + int(RNG.integers(-30, 30))
    s = RNG.uniform(0.8, 1.15)
    pkg = np.zeros_like(img)
    m = np.zeros((h, w), np.uint8)
    if shape == "bar":
        bw, bh = int(300 * s), int(120 * s)
        cv2.rectangle(pkg, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), c1, -1)
        cv2.rectangle(m, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), 255, -1)
        cv2.ellipse(pkg, (cx - bw // 6, cy), (bw // 6, bh // 4), 0, 0, 360, c2, -1)
        cv2.putText(pkg, "CHOCO", (cx, cy + 10), cv2.FONT_HERSHEY_DUPLEX, 1.1 * s, c2, 2)
    elif shape == "box":
        bw, bh = int(190 * s), int(300 * s)
        cv2.rectangle(pkg, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), c1, -1)
        cv2.rectangle(m, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), 255, -1)
        cv2.rectangle(pkg, (cx - bw // 2, cy - bh // 6), (cx + bw // 2, cy + bh // 6), c2, -1)
        cv2.putText(pkg, "BOX", (cx - 40, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, c1, 3)
    elif shape == "jar":
        r = int(110 * s)
        cv2.rectangle(pkg, (cx - r, cy - int(0.9 * r)), (cx + r, cy + int(1.2 * r)), c1, -1)
        cv2.rectangle(m, (cx - r, cy - int(0.9 * r)), (cx + r, cy + int(1.2 * r)), 255, -1)
        cv2.rectangle(pkg, (cx - r, cy - int(1.3 * r)), (cx + r, cy - int(0.9 * r)), c2, -1)
        cv2.rectangle(m, (cx - r, cy - int(1.3 * r)), (cx + r, cy - int(0.9 * r)), 255, -1)
        cv2.circle(pkg, (cx, cy + r // 4), int(r * 0.6), c2, -1)
        cv2.circle(pkg, (cx, cy + r // 4), int(r * 0.35), (30, 30, 200), -1)
    elif shape == "bag":
        pts = np.array([[cx - 130, cy - 170], [cx + 130, cy - 170], [cx + 150, cy + 170],
                        [cx - 150, cy + 170]]) * 1.0
        pts = ((pts - [cx, cy]) * s + [cx, cy]).astype(np.int32)
        cv2.fillPoly(pkg, [pts], c1)
        cv2.fillPoly(m, [pts], 255)
        cv2.circle(pkg, (cx, cy + 30), int(70 * s), c2, -1)
        for k in range(-2, 3):
            cv2.line(pkg, (cx - 120, cy - 120 + 12 * k), (cx + 120, cy - 120 + 12 * k), c2, 3)
    elif shape == "bottle":
        bw = int(90 * s)
        cv2.rectangle(pkg, (cx - bw, cy - int(110 * s)), (cx + bw, cy + int(200 * s)), c1, -1)
        cv2.rectangle(m, (cx - bw, cy - int(110 * s)), (cx + bw, cy + int(200 * s)), 255, -1)
        cv2.rectangle(pkg, (cx - bw // 3, cy - int(210 * s)), (cx + bw // 3, cy - int(110 * s)), c1, -1)
        cv2.rectangle(m, (cx - bw // 3, cy - int(210 * s)), (cx + bw // 3, cy - int(110 * s)), 255, -1)
        cv2.rectangle(pkg, (cx - bw, cy - int(10 * s)), (cx + bw, cy + int(70 * s)), c2, -1)
        cv2.putText(pkg, "COLA", (cx - 55, cy + 45), cv2.FONT_HERSHEY_TRIPLEX, 1.2 * s, c1, 2)
    elif shape == "banana":
        for k in range(3):
            draw_banana(pkg, m, (cx - 60 + 50 * k, cy), int(150 * s), RNG.uniform(-20, 20), 0.75 + 0.05 * k)
    # paket döndürme
    ang = RNG.uniform(-25, 25)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    pkg = cv2.warpAffine(pkg, M, (w, h))
    m = cv2.warpAffine(m, M, (w, h))
    img[m > 0] = pkg[m > 0]
    # ışık değişimi (noktasal işlem: g = a*f + b)
    img = cv2.convertScaleAbs(img, alpha=RNG.uniform(0.8, 1.2), beta=RNG.uniform(-20, 20))
    img = np.clip(img + RNG.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img


def banana_color(ripe):
    """ripe: 0 (yeşil) .. 1 (sarı) .. 1.5 (kahverengi lekeli). BGR döner."""
    yesil, sari = np.array([40, 160, 90]), np.array([40, 215, 240])
    r = min(ripe, 1.0)
    return tuple(int(c) for c in (1 - r) * yesil + r * sari)


def draw_banana(img, mask, center, length, angle, ripe, spots=0.0):
    cx, cy = center
    col = banana_color(ripe)
    axes = (length, int(length * 0.55))
    cv2.ellipse(img, (cx, cy), axes, angle, 200, 340, col, int(length * 0.28))
    cv2.ellipse(mask, (cx, cy), axes, angle, 200, 340, 255, int(length * 0.28))
    # gölge tarafı biraz koyu
    cv2.ellipse(img, (cx, cy + 6), axes, angle, 210, 330, tuple(int(c * 0.85) for c in col), int(length * 0.08))
    if spots > 0:
        ys, xs = np.where(mask > 0)
        n = int(spots * 60)
        for i in RNG.choice(len(xs), size=min(n, len(xs)), replace=False):
            cv2.circle(img, (int(xs[i]), int(ys[i])), int(RNG.integers(2, 5)), (20, 45, 70), -1)


def scene_bananas(path):
    h, w = 600, 900
    img = background(h, w)
    m = np.zeros((h, w), np.uint8)
    params = [(0.05, 0), (0.5, 0), (0.95, 0.0), (1.0, 0.35), (1.0, 1.6)]
    for k, (ripe, spots) in enumerate(params):
        cx = 60 + k * 175
        tmp_i = np.zeros_like(img)
        tmp_m = np.zeros((h, w), np.uint8)
        draw_banana(tmp_i, tmp_m, (cx, 330), 150, 90, ripe, spots)
        img[tmp_m > 0] = tmp_i[tmp_m > 0]
        m |= tmp_m
    cv2.imwrite(str(path), img)


def draw_round(img, center, r, col, highlight=True):
    cv2.circle(img, center, r, col, -1)
    if highlight:
        cv2.circle(img, (center[0] - r // 3, center[1] - r // 3), max(3, r // 7), (245, 245, 245), -1)


def scene_tomatoes(path):
    h, w = 600, 900
    img = background(h, w)
    cols = [(60, 170, 90), (40, 150, 230), (40, 90, 235), (35, 40, 210), (30, 30, 190), (30, 30, 200)]
    k = 0
    for row in range(2):
        for col in range(3):
            c = (170 + col * 270, 170 + row * 260)
            draw_round(img, c, 105, cols[k])
            k += 1
    # son domatese çürük leke
    cv2.circle(img, (710, 470), 40, (20, 25, 45), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(path), img)


def scene_avocados(path):
    h, w = 600, 900
    img = background(h, w)
    cols = [(50, 150, 70), (45, 110, 70), (50, 70, 60), (45, 35, 40)]
    for k, c in enumerate(cols):
        center = (130 + k * 215, 300)
        cv2.ellipse(img, center, (85, 125), 0, 0, 360, c, -1)
        # kabuk dokusu
        for _ in range(120):
            p = (center[0] + int(RNG.integers(-60, 60)), center[1] + int(RNG.integers(-100, 100)))
            cv2.circle(img, p, 2, tuple(int(x * 0.8) for x in c), -1)
    cv2.imwrite(str(path), img)


def draw_watermelon(img, center, axes, spot, shiny, stripe_contrast):
    dark, light = np.array([30, 90, 30]), np.array([60, 160, 80])
    melon = np.zeros_like(img)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(melon, center, axes, 0, 0, 360, tuple(int(c) for c in light), -1)
    cv2.ellipse(m, center, axes, 0, 0, 360, 255, -1)
    # çizgiler (karpuz maskesiyle kırpılır)
    for k in range(-4, 5):
        x = center[0] + k * axes[0] // 5
        col = (1 - stripe_contrast) * light + stripe_contrast * dark
        cv2.ellipse(melon, (x, center[1]), (axes[0] // 14, axes[1]), 0, 0, 360, tuple(int(c) for c in col), -1)
    img[m > 0] = melon[m > 0]
    # tarla lekesi (alt kısım)
    if spot is not None:
        sc = (90, 200, 235) if spot == "sari" else (225, 235, 235)
        cv2.ellipse(img, (center[0], center[1] + int(axes[1] * 0.62)), (axes[0] // 2, axes[1] // 4), 0, 0, 360, sc, -1)
    # parlama
    if shiny:
        for _ in range(4):
            p = (center[0] + int(RNG.integers(-axes[0] // 2, axes[0] // 2)), center[1] - axes[1] // 2)
            cv2.ellipse(img, p, (25, 10), 0, 0, 360, (252, 252, 252), -1)


def scene_watermelons(path):
    h, w = 650, 1000
    img = np.full((h, w, 3), (90, 110, 130), np.uint8)   # karton/tahta zemin
    img = np.clip(img + RNG.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    draw_watermelon(img, (185, 330), (160, 135), "beyaz", True, 0.3)
    draw_watermelon(img, (500, 335), (155, 140), "sari", False, 0.8)
    draw_watermelon(img, (815, 325), (150, 135), None, True, 0.5)
    cv2.imwrite(str(path), img)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sifirla", action="store_true",
                    help="urunler.csv ve fiyatlar.csv'yi baştan yaz (eklenen ürünler silinir!)")
    args = ap.parse_args()
    config.DATA_DIR.mkdir(exist_ok=True)
    if args.sifirla or not config.PRODUCTS_CSV.exists():
        write_price_db()
        print("Fiyat veritabanı yazıldı:", config.PRICES_CSV)
    else:
        print("Fiyat veritabanı zaten var, korunuyor (baştan yazmak için --sifirla).")
    for uid, *_rest, (shape, c1, c2) in URUNLER:
        d = config.TRAIN_DIR / uid
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("sentetik_*.png"):
            f.unlink()
        for i in range(12):
            cv2.imwrite(str(d / f"sentetik_{i:02d}.png"), draw_product(shape, c1, c2))
    print("Yapay eğitim görüntüleri yazıldı:", config.TRAIN_DIR)
    config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    scene_bananas(config.SAMPLE_DIR / "reyon_muz.png")
    scene_tomatoes(config.SAMPLE_DIR / "reyon_domates.png")
    scene_avocados(config.SAMPLE_DIR / "reyon_avokado.png")
    scene_watermelons(config.SAMPLE_DIR / "reyon_karpuz.png")
    for uid, *_rest, (shape, c1, c2) in URUNLER[:4]:
        cv2.imwrite(str(config.SAMPLE_DIR / f"urun_{uid}.png"), draw_product(shape, c1, c2))
    print("Örnek test görüntüleri yazıldı:", config.SAMPLE_DIR)


if __name__ == "__main__":
    main()
