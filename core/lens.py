"""İnternette görsel arama (Google Lens) ve Türkiye fiyatları (Google Alışveriş), SerpApi üzerinden."""
from __future__ import annotations

import os
import re
from collections import Counter

import cv2
import numpy as np
import requests

API = "https://serpapi.com"
MAX_UPLOAD = 480_000

MARKET_ADLARI = [
    ("migros", "Migros"),
    ("carrefour", "CarrefourSA"),
    ("a101", "A101"),
    ("sokmarket", "Şok Market"),
    ("şok", "Şok Market"),
    ("getir", "Getir"),
    ("trendyol", "Trendyol"),
    ("hepsiburada", "Hepsiburada"),
    ("amazon", "Amazon"),
    ("macrocenter", "Macrocenter"),
    ("bim", "BİM"),
    ("file market", "File Market"),
    ("istegelsin", "İsteGelsin"),
    ("n11", "n11"),
    ("cimri", "Cimri"),
    ("akakce", "Akakçe"),
]
POPULER = ["Migros", "Getir", "Trendyol", "A101", "CarrefourSA", "Şok Market", "Hepsiburada",
           "Amazon", "Macrocenter", "BİM", "File Market", "İsteGelsin", "n11"]


class LensHatasi(RuntimeError):
    pass


def api_key() -> str | None:
    key = os.environ.get("SERPAPI_KEY", "").strip()
    if not key:
        try:
            import streamlit as st
            key = str(st.secrets.get("SERPAPI_KEY", "")).strip()
        except Exception:
            key = ""
    return key or None


def market_adi(kaynak: str) -> str:
    k = (kaynak or "").lower()
    for anahtar, ad in MARKET_ADLARI:
        if anahtar in k:
            return ad
    return kaynak or "Bilinmiyor"


def _jpeg(img: np.ndarray) -> bytes:
    # SerpApi yükleme sınırı ~500 KB; boyut ve kaliteyi sınıra göre düşür
    h, w = img.shape[:2]
    side, q = 1280, 90
    while True:
        s = min(1.0, side / max(h, w))
        small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok and len(buf) <= MAX_UPLOAD or side < 300:
            return buf.tobytes()
        side, q = int(side * 0.8), max(60, q - 5)


def _get(params: dict, key: str, timeout=40) -> dict:
    r = requests.get(f"{API}/search.json", params={**params, "api_key": key}, timeout=timeout)
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200 or "error" in data:
        raise LensHatasi(data.get("error") or f"SerpApi HTTP {r.status_code}")
    return data


def yukle(img: np.ndarray, key: str) -> str:
    r = requests.post(f"{API}/image", data={"api_key": key},
                      files={"image": ("urun.jpg", _jpeg(img), "image/jpeg")}, timeout=40)
    data = r.json() if r.content else {}
    if r.status_code != 200 or "image_id" not in data:
        raise LensHatasi(data.get("error") or f"Görsel yüklenemedi (HTTP {r.status_code})")
    return data["image_id"]


def lens_ara(img: np.ndarray, key: str) -> dict:
    image_id = yukle(img, key)
    return _get({"engine": "google_lens", "image_id": image_id, "hl": "tr", "country": "tr"}, key)


def benzerler(lens: dict) -> list[dict]:
    out = []
    for v in lens.get("visual_matches", []):
        fiyat = v.get("price") or {}
        out.append({
            "baslik": v.get("title", ""),
            "kaynak": v.get("source", ""),
            "market": market_adi(v.get("source", "")),
            "link": v.get("link"),
            "gorsel": v.get("thumbnail") or v.get("image"),
            "fiyat": fiyat.get("extracted_value"),
            "para": fiyat.get("currency"),
        })
    return out


_GURULTU = {"fiyatı", "fiyati", "fiyat", "satın", "al", "online", "sipariş", "en", "uygun", "ucuz",
            "migros", "a101", "şok", "carrefoursa", "getir", "trendyol", "hepsiburada", "amazon",
            "ile", "ve", "-", "|", "indirim", "kampanya"}


def urun_adi_tahmini(lens: dict) -> str:
    for rc in lens.get("related_content", []) or []:
        if rc.get("query"):
            return rc["query"]
    basliklar = [v.get("title", "") for v in lens.get("visual_matches", [])[:10] if v.get("title")]
    if not basliklar:
        return ""
    # Başlıklarda en sık geçen kelimeleri ilk başlıktaki sırayla birleştir
    kelimeler = Counter()
    for b in basliklar:
        kelimeler.update({w.lower() for w in re.findall(r"[\wçğıöşüÇĞİÖŞÜ%']+", b)})
    ilk = re.split(r"\s[-|–]\s", basliklar[0])[0]
    secilen = [w for w in re.findall(r"[\wçğıöşüÇĞİÖŞÜ%']+", ilk)
               if w.lower() not in _GURULTU and kelimeler[w.lower()] >= 2]
    return " ".join(secilen[:6]) or ilk[:60]


def fiyat_ara(sorgu: str, key: str) -> list[dict]:
    data = _get({"engine": "google_shopping", "q": sorgu, "gl": "tr", "hl": "tr",
                 "location": "Turkey"}, key)
    out = []
    for s in data.get("shopping_results", []) + data.get("inline_shopping_results", []):
        fiyat = s.get("extracted_price")
        if fiyat is None:
            continue
        out.append({
            "baslik": s.get("title", ""),
            "kaynak": s.get("source", ""),
            "market": market_adi(s.get("source", "")),
            "fiyat": float(fiyat),
            "link": s.get("product_link") or s.get("link"),
            "gorsel": s.get("thumbnail"),
            "teslimat": s.get("delivery", ""),
        })
    return out
