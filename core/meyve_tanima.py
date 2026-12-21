"""ÜRÜN TÜRÜNÜ OTOMATİK BULMA (Mod 2: olgunluk analizi)

Kullanıcı ürünü listeden seçmez; uygulama fotoğraftan bulur:
  1) SerpApi anahtarı varsa Google Lens sonuç başlıklarında meyve/sebze adları sayılır (oylama).
     Bu yolla desteklenmeyen ürünler de (ör. soğan, elma) adıyla tanınır.
  2) Anahtar yoksa ya da Lens karar veremezse yerel yöntem kullanılır:
     renkli piksellerin HSV istatistikleri + şekil ölçüleri + eğitilmiş SVM sınıflandırıcı.
     SVM başka bir meyve/sebzeden çok eminse ürün "desteklenmiyor" sayılır.

Olgunluk analizi yalnızca MEYVELER için yapılabilir.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .preprocessing import preprocess

MEYVELER = ("muz", "domates", "avokado", "karpuz")

# Lens başlıklarında aranan kelimeler (Türkçe + İngilizce). İlk 4'ü olgunluk analizi destekli.
URUN_ADLARI = {
    "muz": ("muz", "banana", "banan"),
    "domates": ("domates", "tomato", "tomate", "tomatoes"),
    "avokado": ("avokado", "avocado", "avocados"),
    "karpuz": ("karpuz", "watermelon"),
    "Soğan": ("soğan", "sogan", "onion", "onions"),
    "Patates": ("patates", "potato", "potatoes"),
    "Biber": ("biber", "pepper", "peppers", "paprika"),
    "Elma": ("elma", "apple", "apples"),
    "Armut": ("armut", "pear", "pears"),
    "Portakal": ("portakal", "orange", "oranges"),
    "Mandalina": ("mandalina", "tangerine", "mandarin"),
    "Limon": ("limon", "lemon", "lemons"),
    "Greyfurt": ("greyfurt", "grapefruit"),
    "Kivi": ("kivi", "kiwi"),
    "Ananas": ("ananas", "pineapple"),
    "Kavun": ("kavun", "melon", "cantaloupe"),
    "Nar": ("nar", "pomegranate"),
    "Patlıcan": ("patlıcan", "patlican", "eggplant", "aubergine"),
    "Salatalık": ("salatalık", "salatalik", "hıyar", "cucumber"),
    "Kabak": ("kabak", "zucchini", "squash", "pumpkin"),
    "Havuç": ("havuç", "havuc", "carrot", "carrots"),
    "Sarımsak": ("sarımsak", "sarimsak", "garlic"),
    "Lahana": ("lahana", "cabbage"),
    "Marul": ("marul", "lettuce"),
    "Brokoli": ("brokoli", "broccoli"),
    "Mantar": ("mantar", "mushroom", "mushrooms"),
    "Üzüm": ("üzüm", "grape", "grapes"),
    "Çilek": ("çilek", "strawberry", "strawberries"),
    "Şeftali": ("şeftali", "peach", "peaches"),
    "Kayısı": ("kayısı", "apricot"),
    "Erik": ("erik", "plum"),
    "Kiraz": ("kiraz", "cherry", "cherries"),
    "Ayva": ("ayva", "quince"),
    "İncir": ("incir", "fig", "figs"),
    "Mango": ("mango",),
}

# SVM sınıflarının görünen adları (yalnızca meyve/sebze; paketli ürünler reddetmede kullanılmaz)
SVM_ADLARI = {"ananas": "Ananas", "armut": "Armut", "biber": "Biber", "elma": "Elma", "havuc": "Havuç",
              "kavun": "Kavun", "kivi": "Kivi", "limon": "Limon", "nar": "Nar", "patates": "Patates",
              "patlican": "Patlıcan", "portakal": "Portakal", "salatalik": "Salatalık", "sogan": "Soğan"}
# Çevrimdışı reddetme eşikleri (örnek görüntülerde ölçüldü: 0,40'ta desteklenen 18 gerçek
# fotoğrafın hiçbiri yanlışlıkla reddedilmiyor; 0,25-0,40 arasında yalnızca uyarı verilir)
SVM_RED_ESIGI = 0.40
SVM_UYARI_ESIGI = 0.25


@dataclass
class Tespit:
    meyve: str | None        # desteklenen ürün anahtarı (muz, domates...) ya da None
    ad: str                  # kullanıcıya gösterilecek ad (desteklenmeyenler için de)
    kaynak: str              # "Google Lens" / "renk ve şekil analizi"
    supheli: str | None = None   # yerel yöntemde "başka bir ürün de olabilir" uyarısı

    @property
    def destekli(self) -> bool:
        return self.meyve is not None


def _kucuk(metin: str) -> str:
    """Türkçe küçük harf (İ→i, I→ı)."""
    return metin.replace("İ", "i").replace("I", "ı").lower()


def lens_tahmin(lens_sonuc: dict) -> tuple[str | None, dict]:
    """Lens sonucundaki başlıklarda her ürün adının kaç kez geçtiğini sayar (oylama).
    Kazanan: en az 2 oy ve ikinciden 1,5 kat fazla. Dönen anahtar desteklenen bir meyve
    (ör. 'muz') ya da başka bir ürünün görünen adı (ör. 'Soğan') olabilir."""
    metinler = [v.get("title", "") for v in lens_sonuc.get("visual_matches", [])[:20]]
    metinler += [r.get("query", "") for r in lens_sonuc.get("related_content", []) or []]
    kg = lens_sonuc.get("knowledge_graph")
    if isinstance(kg, list):
        metinler += [k.get("title", "") for k in kg]
    elif isinstance(kg, dict):
        metinler.append(kg.get("title", ""))
    oy = Counter()
    for m in metinler:
        kelimeler = set(re.findall(r"[a-zçğıöşüâ]+", _kucuk(m)))
        for urun, adlar in URUN_ADLARI.items():
            if any(a in kelimeler for a in adlar):
                oy[urun] += 1
    if not oy:
        return None, {}
    (ilk, n1), *rest = oy.most_common()
    n2 = rest[0][1] if rest else 0
    return (ilk if n1 >= 2 and n1 >= 1.5 * n2 else None), dict(oy)


def svm_olasiliklari(img_bgr: np.ndarray, bundle: dict | None) -> dict:
    if bundle is None:
        return {}
    model = bundle["models"].get("SVM") or next(iter(bundle["models"].values()))
    from .recognition import _prep
    from .features import extract_features
    proba = model.predict_proba(extract_features(_prep(img_bgr))[None])[0]
    return {c.replace("gs_", ""): float(p) for c, p in zip(model.classes_, proba)}


def renk_ozellikleri(img_bgr: np.ndarray) -> dict:
    """Meyve renginde (mavi-mor zemin hariç, S >= 60, V >= 40) piksellerin renk tonu oranları,
    doygunluk medyanı ve bu piksellerden oluşan nesnelerin şekil ölçüleri."""
    x = preprocess(img_bgr)["2_medyan_filtre"]
    hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
    h, s, v = (c.astype(int) for c in cv2.split(hsv))
    # Parlaklık normalizasyonu: görüntünün V medyanını 128'e çek (loş / aşırı aydınlık market ışığı)
    v = np.clip(v * (128.0 / max(np.median(v), 1)), 0, 255).astype(int)
    maske = (s >= 60) & (v >= 40) & ~((h > 95) & (h < 165))
    sonuc = {"kirmizi": 0.0, "sari": 0.0, "yesil": 0.0, "s_med": 0, "doluluk": 1.0, "buyukluk": 0.0,
             "parlak_sari": 0.0, "zeytin": 0.0, "parlak_yesil": 0.0}
    if maske.sum() < 100:
        return sonuc
    hh = h[maske]
    sonuc.update({
        "kirmizi": float(((hh <= 8) | (hh >= 170)).mean()),    # domates (portakal H≈10-17 hariç)
        "sari": float(((hh > 12) & (hh <= 34)).mean()),
        "yesil": float(((hh > 34) & (hh <= 95)).mean()),
        "s_med": int(np.median(s[maske])),
        # Tüm görüntüye göre oranlar:
        # parlak sarı = olgun/ham muz kabuğu; zeytin-koyu = Hass avokado kabuğu;
        # parlak yeşil = karpuz kabuğu (ham avokadonun yeşili daha koyu ve sarımsı)
        "parlak_sari": float(((h >= 18) & (h <= 34) & (s >= 120) & (v >= 130)).mean()),
        "zeytin": float(((h >= 8) & (h <= 60) & (v >= 25) & (v <= 110) & (s >= 40)).mean()),
        "parlak_yesil": float(((h > 34) & (h <= 90) & (s >= 60) & (v >= 110)).mean()),
    })
    # Şekil: açma ile gürültüyü temizle, büyük bileşenlerin doluluğu (alan / dışbükey zarf alanı)
    # ve görüntüye göre büyüklüğü. Muz kavisli olduğu için doluluğu düşük; karpuz tek ve iri.
    m8 = cv2.morphologyEx(maske.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    toplam = maske.size
    buyukler = [c for c in cnts if cv2.contourArea(c) > 0.01 * toplam]
    if buyukler:
        doluluk = [cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1) for c in buyukler]
        sonuc["doluluk"] = float(np.median(doluluk))
        sonuc["buyukluk"] = float(np.median([cv2.contourArea(c) / toplam for c in buyukler]))
    return sonuc


def yerel_tahmin(img_bgr: np.ndarray, bundle: dict | None) -> tuple[str, dict]:
    """Renk kuralları + SVM olasılıkları ile meyve türü. (tahmin, puanlar) döndürür."""
    f = renk_ozellikleri(img_bgr)
    tum = svm_olasiliklari(img_bgr, bundle)
    svm = {k: tum.get(k, 0.0) for k in ("muz", "domates", "avokado")}

    puan = {m: 0.0 for m in MEYVELER}
    # Domates: koyu kırmızı renk tonu baskın
    puan["domates"] = 2.0 * f["kirmizi"] + svm["domates"]
    # Muz ve avokado: parlak sarının zeytin-koyu tonlara oranı (r). Muzda r >= ~0.45, avokadoda <= ~0.32
    r = f["parlak_sari"] / max(f["parlak_sari"] + f["zeytin"], 1e-6)
    kavis = max(0.0, 0.85 - f["doluluk"]) * 3          # muz kavisli: dışbükey zarfı doldurmaz
    puan["muz"] = 2 * f["parlak_sari"] + 1.5 * svm["muz"] + kavis + 1.5 * (r - 0.38)
    puan["avokado"] = 2 * f["zeytin"] * (1 - r) + 1.5 * svm["avokado"] + 1.5 * (0.38 - r)
    # Karpuz: parlak yeşil kabuk, muz/avokado değil
    puan["karpuz"] = (3 * f["parlak_yesil"] * max(0.0, 1 - 2 * (svm["muz"] + svm["avokado"]))
                      + min(f["buyukluk"], 0.2) * 4 * f["yesil"])
    tahmin = max(puan, key=puan.get)
    return tahmin, {k: round(v, 3) for k, v in puan.items()}


def tespit_et(img_bgr: np.ndarray, bundle: dict | None, lens_sonuc: dict | None = None) -> Tespit:
    """Ürünü bulur. Önce Lens (varsa), sonra yerel yöntem."""
    if lens_sonuc is not None:
        urun, oylar = lens_tahmin(lens_sonuc)
        if urun in MEYVELER:
            return Tespit(urun, urun.capitalize(), "Google Lens")
        if urun:
            return Tespit(None, urun, "Google Lens")
        # Lens bol sonuç döndürdü ama hiçbirinde meyve/sebze adı yok: ürün meyve/sebze değil
        if not oylar and len(lens_sonuc.get("visual_matches", [])) >= 5:
            from .lens import urun_adi_tahmini
            return Tespit(None, urun_adi_tahmini(lens_sonuc) or "Bilinmeyen ürün", "Google Lens")
    tum = svm_olasiliklari(img_bgr, bundle)
    meyve, _ = yerel_tahmin(img_bgr, bundle)
    supheli = None
    if tum:
        en, p = max(tum.items(), key=lambda kv: kv[1])
        if en in SVM_ADLARI and p >= SVM_RED_ESIGI:
            return Tespit(None, SVM_ADLARI[en], "renk ve şekil analizi")
        if en in SVM_ADLARI and p >= SVM_UYARI_ESIGI:
            supheli = SVM_ADLARI[en]
    return Tespit(meyve, meyve.capitalize(), "renk ve şekil analizi", supheli)
