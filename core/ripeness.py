"""OLGUNLUK ANALİZİ (Mod 2 - markette meyve/sebze seçimi)"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config
from . import segmentation as seg
from .preprocessing import preprocess

YONTEMLER = ["HSV çift eşikleme", "K-means (Lab)", "Otsu (doygunluk kanalı)"]


@dataclass
class FruitResult:
    idx: int
    bbox: tuple
    area: int
    olgunluk: float               # 0-100
    alinabilirlik: float          # 0-100
    karar: str
    evre: str
    oranlar: dict = field(default_factory=dict)
    aciklama: str = ""
    contour: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Bölütleme
# ---------------------------------------------------------------------------
def build_mask(img_seg: np.ndarray, fruit_key: str, method: str) -> tuple[np.ndarray, dict]:
    cfg = config.FRUITS[fruit_key]
    hsv = cv2.cvtColor(img_seg, cv2.COLOR_BGR2HSV)
    info = {}
    if method == YONTEMLER[0]:
        mask = seg.hue_double_threshold(hsv, cfg["hue_bands"], cfg["s_min"], cfg["v_min"])
    elif method == YONTEMLER[1]:
        mask, labels, history = seg.kmeans_fruit_mask(img_seg, cfg["hue_bands"], cfg["s_min"], k=4)
        info["kmeans_labels"] = labels
        info["kmeans_J"] = history
    else:
        mask, t = seg.otsu_on_channel(hsv[:, :, 1])
        info["otsu_T"] = t
        info["otsu_T_iteratif"] = seg.iterative_threshold(hsv[:, :, 1])
        info["otsu_T_opencv"] = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    # Avokado: olgun Hass kabuğu neredeyse siyahtır, renk tonu güvenilmez.
    if "dark_v_max" in cfg:
        dark = (hsv[:, :, 2] <= cfg["dark_v_max"]) & (hsv[:, :, 2] >= 8)
        mask = cv2.bitwise_or(mask, dark.astype(np.uint8) * 255)
    return mask, info


def segment(img_seg: np.ndarray, fruit_key: str, method: str, img_color: np.ndarray | None = None):
    """img_seg: CLAHE uygulanmış görüntü (kenar bulma ve watershed için)."""
    cfg = config.FRUITS[fruit_key]
    if img_color is None:
        img_color = img_seg
    raw, info = build_mask(img_color, fruit_key, method)
    h, w = raw.shape
    s = max(3, int(round(min(h, w) / 120)))           # yapı elemanını görüntü boyutuna göre ölçekle
    morph = seg.clean_mask(raw, open_size=s * 2 + 1, close_size=s * 4 + 1,
                           max_hole_ratio=cfg.get("max_delik_orani"))
    mask = morph["delik_doldurma"]
    if cfg["split_touching"]:
        labels = seg.split_touching(mask, img_seg, use_edges=cfg.get("kenar_yardimi", True))
    else:
        labels = seg.label_components(mask)
    labels = seg.fill_holes_per_object(labels)
    info["izgara"] = False
    if fruit_key == "muz":
        labels, info["izgara"] = seg.grid_regions(labels)
    # Küçük bileşenleri at
    min_area = cfg["min_area_ratio"] * h * w
    out = np.zeros_like(labels)
    k = 0
    for i in range(1, labels.max() + 1):
        region = labels == i
        if region.sum() >= min_area:
            k += 1
            out[region] = k
    steps = {"ham_maske": raw, **morph, "etiketler": out}
    return out, steps, info


# ---------------------------------------------------------------------------
# Meyveye özel olgunluk ölçüleri
# ---------------------------------------------------------------------------
def _component_areas(binary: np.ndarray) -> np.ndarray:
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([], int)


def _muz(hsv_px, obj_mask, hsv_img, bolge=False):
    hh, ss, vv = cv2.split(hsv_img)
    kahve_img = ((vv < 100) | ((hh < 14) & (ss > 40)) | (hh > 160)) & obj_mask
    obj_area = obj_mask.sum()
    n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(kahve_img.astype(np.uint8), connectivity=8)
    buyuk = np.zeros_like(obj_mask)
    for c in range(1, n_c):
        if st_c[c, cv2.CC_STAT_AREA] > 0.04 * obj_area:
            buyuk |= lab_c == c
    if bolge:
        # Reyon bölgesinde büyük koyu alanlar salkımlar arası gölge/boşluktur,
        # ezik değil: ölçümden çıkar.
        keep = obj_mask & ~buyuk
        if keep.sum() > 50:
            hsv_px = hsv_img[keep]
            obj_mask = keep
            buyuk = np.zeros_like(obj_mask)
    H, S, V = hsv_px[:, 0].astype(int), hsv_px[:, 1].astype(int), hsv_px[:, 2].astype(int)
    kahve = (V < 100) | ((H < 14) & (S > 40)) | (H > 160)
    yesil = ~kahve & (H >= 35)
    sari = ~kahve & ~yesil
    n = len(H)
    g, y, b = yesil.sum() / n, sari.sum() / n, kahve.sum() / n
    # Lekeler: küçük kahverengi lekeler = şeker lekesi (olgunluk), büyük = ezik
    ezik = buyuk.sum() / max(obj_mask.sum(), 1)
    olg = float(np.clip(100 * (0.8 * y + 2.0 * b), 0, 100))
    if b > 0.30:
        evre = "Evre 7+ (aşırı olgun)"
    elif b > 0.05:
        evre = "Evre 7 (sarı, şeker lekeli)"
    elif g < 0.03:
        evre = "Evre 6 (tamamen sarı)"
    elif g < 0.15:
        evre = "Evre 5 (sarı, uçları yeşil)"
    elif y > g:
        evre = "Evre 4 (sarı > yeşil)"
    elif y > 0.2:
        evre = "Evre 3 (yeşil > sarı)"
    elif y > 0.05:
        evre = "Evre 2 (yeşil, sarı izli)"
    else:
        evre = "Evre 1 (tamamen yeşil)"
    asiri = b > 0.30
    aciklama = (f"Kabuğun %{100*y:.0f}'i sarı, %{100*g:.0f}'i yeşil, %{100*b:.0f}'i kahverengi. "
                "Sarı oran olgunluğun ana göstergesidir; küçük kahverengi 'şeker lekeleri' "
                "nişastanın şekere döndüğünü gösterir (en tatlı hali).")
    return olg, evre, asiri, ezik, {"yeşil": g, "sarı": y, "kahverengi": b, "ezik": ezik}, aciklama


def _domates(hsv_px, obj_mask, hsv_img):
    H, S, V = hsv_px[:, 0].astype(int), hsv_px[:, 1].astype(int), hsv_px[:, 2].astype(int)
    kirmizi = ((H <= 10) | (H >= 165)) & (S >= 90)
    turuncu = ~kirmizi & (H > 10) & (H <= 22)
    yesil = ~kirmizi & ~turuncu & (H > 22) & (H <= 90)
    koyu = V < 60
    n = len(H)
    r, o, g, d = kirmizi.sum() / n, turuncu.sum() / n, yesil.sum() / n, koyu.sum() / n
    renkli = r + o
    olg = float(np.clip(100 * (r + 0.6 * o), 0, 100))
    # USDA domates renk sınıfları (renkli yüzey oranına göre)
    if renkli > 0.9 and r > 0.7:
        evre = "Kırmızı (Red)"
    elif renkli > 0.6:
        evre = "Açık kırmızı (Light red)"
    elif renkli > 0.3:
        evre = "Pembe (Pink)"
    elif renkli > 0.1:
        evre = "Dönüşen (Turning)"
    elif renkli > 0.02:
        evre = "Kırılma (Breaker)"
    else:
        evre = "Yeşil (Mature green)"
    hh, ss, vv = cv2.split(hsv_img)
    areas = _component_areas((vv < 60) & obj_mask)
    obj_area = obj_mask.sum()
    ezik = areas[areas > 0.03 * obj_area].sum() / max(obj_area, 1)
    asiri = ezik > 0.12
    aciklama = (f"Yüzeyin %{100*r:.0f}'i kırmızı, %{100*o:.0f}'i turuncu, %{100*g:.0f}'i yeşil. "
                "Kırmızı renk likopen pigmentinden gelir; yeşil klorofil azaldıkça domates olgunlaşır.")
    return olg, evre, asiri, ezik, {"kırmızı": r, "turuncu": o, "yeşil": g, "koyu leke": d}, aciklama


def _avokado(hsv_px, obj_mask, hsv_img):
    V = hsv_px[:, 2].astype(int)
    n = len(V)
    koyu = (V < 85).sum() / n
    orta = ((V >= 85) & (V < 130)).sum() / n
    acik = 1 - koyu - orta
    olg = float(np.clip(100 * (koyu + 0.5 * orta), 0, 100))
    if olg > 85:
        evre = "Koyu mor/siyah (yemeye hazır olabilir)"
    elif olg > 60:
        evre = "Kahverengi-mor (1-2 gün)"
    elif olg > 35:
        evre = "Renk dönüyor (3-4 gün)"
    else:
        evre = "Parlak yeşil (ham)"
    asiri = False
    aciklama = (f"Kabuğun %{100*koyu:.0f}'i koyu, %{100*orta:.0f}'i orta, %{100*acik:.0f}'i açık yeşil. "
                "Hass avokado olgunlaştıkça kabuk yeşilden koyu mora döner. Renk tek başına "
                "kesin değildir: sapın altı ve hafif bastırma testi ile doğrulayın.")
    return olg, evre, asiri, 0.0, {"koyu": koyu, "orta": orta, "açık yeşil": acik}, aciklama


def _karpuz(hsv_px, obj_mask, hsv_img, contour):
    H, S, V = hsv_px[:, 0].astype(int), hsv_px[:, 1].astype(int), hsv_px[:, 2].astype(int)
    n = len(H)
    parlama = (V >= 240) & (S < 25)
    sari_leke = (H >= 12) & (H <= 32) & (S >= 60) & (V >= 120)
    beyaz_leke = ~parlama & (S < 50) & (V >= 150)
    yesil = (H > 32) & (H <= 95)
    ys, ws, pr = sari_leke.sum() / n, beyaz_leke.sum() / n, parlama.sum() / n
    leke = ys + ws
    leke_puani = ys / leke if leke > 0.02 else 0.5           # leke görünmüyorsa nötr
    mat_puani = 1 - float(np.clip(pr / 0.02, 0, 1))          # parlak kabuk = ham
    # Şekil: dışbükeylik (solidity) - çarpık/girintili karpuzlar düzensiz gelişmiştir
    area = cv2.contourArea(contour)
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull if hull > 0 else 0
    sekil_puani = float(np.clip((solidity - 0.85) / 0.13, 0, 1))
    # Çizgi kontrastı: koyu ve açık yeşil şeritler arasındaki fark (V'nin varyasyon katsayısı)
    v_g = V[yesil]
    cv_ = float(v_g.std() / max(v_g.mean(), 1)) if len(v_g) > 50 else 0.0
    kontrast_puani = float(np.clip((cv_ - 0.10) / 0.15, 0, 1))
    olg = 100 * (0.45 * leke_puani + 0.25 * mat_puani + 0.15 * sekil_puani + 0.15 * kontrast_puani)
    if leke <= 0.02:
        evre = "Tarla lekesi görünmüyor (karpuzu çevirip tekrar çekin)"
    elif leke_puani > 0.6:
        evre = "Sarı/kremsi tarla lekesi"
    else:
        evre = "Beyaz/soluk tarla lekesi"
    aciklama = (f"Tarla lekesi: %{100*ys:.1f} sarı, %{100*ws:.1f} beyaz. Parlama: %{100*pr:.1f}. "
                f"Dışbükeylik: {solidity:.2f}. Çizgi kontrastı: {cv_:.2f}. Karpuz yerde olgunlaşırken "
                "toprağa değen yer sarı-kremsi olur; mat kabuk ve belirgin çizgiler de olgunluk ipucudur. "
                "Karpuz hasattan sonra olgunlaşmaz, bu yüzden 'bekletirim' seçeneği yoktur.")
    oran = {"sarı leke": ys, "beyaz leke": ws, "parlama": pr, "dışbükeylik": solidity, "çizgi kontrastı": cv_}
    return float(olg), evre, False, 0.0, oran, aciklama


# ---------------------------------------------------------------------------
# Karar
# ---------------------------------------------------------------------------
def decide(fruit_key: str, olg: float, asiri: bool, ezik: float, hedef: int) -> tuple[float, str]:
    cfg = config.FRUITS[fruit_key]
    if not cfg["klimakterik"]:
        puan = olg
        if olg >= 65:
            karar = "Alınabilir ✓"
        elif olg >= 45:
            karar = "Belirsiz, başka açıdan çekin"
        else:
            karar = "Olgun görünmüyor ✗"
        return float(puan), karar
    puan = 100 - 1.2 * abs(olg - hedef) - 150 * ezik
    if asiri:
        puan = min(puan, 30)
        karar = "Aşırı olgun ✗"
    elif ezik > 0.08:
        karar = "Ezik/leke var, dikkat"
    elif olg >= hedef - 10:
        karar = "Alınabilir ✓"
    else:
        gun = (hedef - olg) / max(cfg["gunluk_olgunlasma"], 1)
        karar = f"Henüz erken (~{max(1, round(gun))} gün)"
    return float(np.clip(puan, 0, 100)), karar


def analyze(img_bgr: np.ndarray, fruit_key: str, method: str = YONTEMLER[0],
            hedef: int = 90, white_balance: bool = False):
    pre = preprocess(img_bgr, white_balance=white_balance, use_clahe=True)
    img_seg = pre["sonuc"]
    img_meas = pre.get("3_beyaz_dengesi", pre["2_medyan_filtre"])
    labels, steps, info = segment(img_seg, fruit_key, method, img_meas)
    hsv = cv2.cvtColor(img_meas, cv2.COLOR_BGR2HSV)
    results = []
    for i in range(1, labels.max() + 1):
        obj = labels == i
        cnts, _ = cv2.findContours(obj.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        contour = max(cnts, key=cv2.contourArea)
        # Kenardaki ince geçiş piksellerini ölçüme katmamak için maskeyi biraz aşındır (Ders 6)
        inner = cv2.erode(obj.astype(np.uint8), seg.structuring_element(5)).astype(bool)
        if inner.sum() < 50:
            inner = obj
        px = hsv[inner]
        if fruit_key == "muz":
            r = _muz(px, inner, hsv, bolge=info.get("izgara", False))
        elif fruit_key == "domates":
            r = _domates(px, inner, hsv)
        elif fruit_key == "avokado":
            r = _avokado(px, inner, hsv)
        else:
            r = _karpuz(px, inner, hsv, contour)
        olg, evre, asiri, ezik, oranlar, aciklama = r
        puan, karar = decide(fruit_key, olg, asiri, ezik, hedef)
        results.append(FruitResult(idx=len(results) + 1, bbox=cv2.boundingRect(contour),
                                    area=int(obj.sum()), olgunluk=round(olg, 1),
                                    alinabilirlik=round(puan, 1), karar=karar, evre=evre,
                                    oranlar=oranlar, aciklama=aciklama, contour=contour))
    # Soldan sağa, yukarıdan aşağı numaralandır (kullanıcı reyonda kolay bulsun)
    order = sorted(results, key=lambda r: (r.bbox[1] // max(1, labels.shape[0] // 3), r.bbox[0]))
    relabel = np.zeros(labels.max() + 1, np.int32)
    for new, r in enumerate(order, 1):
        relabel[r.idx] = new
        r.idx = new
    labels = relabel[labels]
    results = order
    best = max(results, key=lambda r: r.alinabilirlik) if results else None
    annotated = draw(img_meas, results, best, labels)
    return {"pre": pre, "steps": steps, "info": info, "labels": labels,
            "results": results, "best": best, "annotated": annotated}


# ---------------------------------------------------------------------------
# Çizim (Türkçe karakter için TrueType font aranır, yoksa ASCII)
# ---------------------------------------------------------------------------
_FONT_PATHS = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _font(size):
    from PIL import ImageFont
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return None


def _color(karar: str):
    if "✓" in karar:
        return (40, 180, 60)
    if "✗" in karar:
        return (40, 40, 220)
    return (0, 165, 255)


def draw(img_bgr, results, best, labels):
    from PIL import Image, ImageDraw
    out = img_bgr.copy()
    # Ders 6 sınır çıkarma ile kontur: beta(A) = A - (A ⊖ B)
    for r in results:
        m = (labels == r.idx).astype(np.uint8) * 255 if labels.max() >= r.idx else None
        if m is not None and m.any():
            b = seg.boundary(m, 7 if r is best else 4)
            out[b > 0] = (0, 255, 0) if r is best else _color(r.karar)
    h, w = out.shape[:2]
    fs = max(14, int(min(h, w) / 28))
    font = _font(fs)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    # Çok nesne varsa (yoğun reyon) yalnızca en iyi 5'in etiketini yaz, ekran dolmasın
    yazilacak = results
    if len(results) > 15:
        yazilacak = sorted(results, key=lambda r: -r.alinabilirlik)[:5]
    for r in yazilacak:
        x, y, bw, bh = r.bbox
        text = f"#{r.idx} %{r.olgunluk:.0f}"
        if r is best:
            text += "  EN İYİ SEÇİM" if font else "  EN IYI SECIM"
        tx, ty = x, max(0, y - fs - 6)
        if font:
            tw = d.textbbox((0, 0), text, font=font)[2]
            tx = max(0, min(tx, w - tw - 6))
            tb = d.textbbox((tx, ty), text, font=font)
            d.rectangle([tb[0] - 3, tb[1] - 3, tb[2] + 3, tb[3] + 3],
                        fill=(0, 160, 0) if r is best else (30, 30, 30))
            d.text((tx, ty), text, font=font, fill=(255, 255, 255))
        else:
            d.rectangle([tx, ty, tx + len(text) * fs // 2, ty + fs + 4], fill=(30, 30, 30))
            d.text((tx + 2, ty + 2), text, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
