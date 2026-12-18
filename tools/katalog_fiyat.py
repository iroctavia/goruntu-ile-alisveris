"""Katalogdaki ürünler için temsili fiyat satırı üretir (fiyatı olmayanlar için)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.prices import generate_prices  # noqa: E402

TABAN = {"Atıştırmalık": 30, "Süt Ürünleri": 25, "İçecek": 45, "Temel Gıda": 40, "Temizlik": 180,
         "Kahvaltılık": 110, "Evcil Hayvan": 90, "Bebek": 60}


def main():
    rng = np.random.default_rng(7)
    kat = pd.read_csv(config.KATALOG_DIR / "katalog.csv")
    urunler = pd.read_csv(config.PRODUCTS_CSV)
    fiyatlar = pd.read_csv(config.PRICES_CSV)
    yeni_u, yeni_f = [], []
    for _, r in kat.iterrows():
        if r["urun_id"] in set(urunler["urun_id"]):
            continue
        yeni_u.append({"urun_id": r["urun_id"], "ad": r["ad"], "kategori": r["kategori"],
                       "birim": "adet", "kaynak": "katalog"})
        yeni_f += generate_prices(r["urun_id"], TABAN.get(r["kategori"], 50) * rng.uniform(0.6, 1.6), rng)
    pd.concat([urunler, pd.DataFrame(yeni_u)]).to_csv(config.PRODUCTS_CSV, index=False)
    pd.concat([fiyatlar, pd.DataFrame(yeni_f)]).to_csv(config.PRICES_CSV, index=False)
    print(f"{len(yeni_u)} katalog ürünü eklendi.")


if __name__ == "__main__":
    main()
