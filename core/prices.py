"""FİYAT KARŞILAŞTIRMA (Mod 1)"""
from __future__ import annotations

import pandas as pd

from . import config


def load_products() -> pd.DataFrame:
    return pd.read_csv(config.PRODUCTS_CSV)


def load_prices() -> pd.DataFrame:
    return pd.read_csv(config.PRICES_CSV)


def compare(product_id: str, stores: list[str] | None = None, ascending: bool = True,
            only_in_stock: bool = False) -> pd.DataFrame:
    """Bir ürünün marketlerdeki fiyatlarını filtreleyip sıralar."""
    df = load_prices()
    df = df[df["urun_id"] == product_id].copy()
    if stores:
        df = df[df["market"].isin(stores)]
    if only_in_stock:
        df = df[df["stokta"]]
    df = df.sort_values("fiyat_tl", ascending=ascending).reset_index(drop=True)
    if len(df):
        cheapest = df["fiyat_tl"].min()
        df["fark_tl"] = (df["fiyat_tl"] - cheapest).round(2)
    return df


# Marketlere göre temsili fiyat çarpanları ve teslimat süreleri (dakika).
# Gerçek veri değildir; yalnızca karşılaştırma ekranını göstermek içindir.
MARKET_PROFIL = {
    "Getir": (1.08, 15), "Migros Sanal Market": (1.00, 60), "Trendyol Go": (1.03, 25),
    "A101 Kapıda": (0.93, 90), "CarrefourSA": (0.98, 75), "Şok Market": (0.95, 120),
}


def generate_prices(urun_id: str, taban_fiyat: float, rng) -> list[dict]:
    """Bir ürün için tüm marketlerde temsili fiyat satırları üretir."""
    rows = []
    for market, (carpan, sure) in MARKET_PROFIL.items():
        fiyat = round(taban_fiyat * carpan * rng.uniform(0.94, 1.06), 2)
        kampanya = bool(rng.random() < 0.2)
        if kampanya:
            fiyat = round(fiyat * 0.85, 2)
        rows.append({
            "urun_id": urun_id, "market": market, "fiyat_tl": fiyat,
            "stokta": bool(rng.random() > 0.1), "kampanya": kampanya,
            "teslimat_dk": sure, "guncelleme": "temsili veri",
        })
    return rows
