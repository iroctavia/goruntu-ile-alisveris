"""
Grocery Store Dataset'i (Klasson, Zhang, Kjellström; WACV 2019) projeye ekler.
https://github.com/marcusklasson/GroceryStoreDataset

İsveç marketlerinde telefonla çekilmiş ~5.500 gerçek fotoğraf: meyve, sebze ve
paketli ürünler (süt, meyve suyu, yoğurt...). Set ince (marka) ve kaba (tür)
sınıflar içerir; biz KABA sınıfları kullanıyoruz ("Süt (genel)" gibi).

Ne yapar?
  1) Seçili kaba sınıfların train + val görüntülerini data/train/gs_<sınıf>/ altına kopyalar
  2) Her sınıfı urunler.csv'ye "grocery" kaynağıyla ekler ve temsili fiyat üretir
  3) Test bölümünden birkaç reyon fotoğrafını data/ornek_goruntuler/ altına koyar
     (olgunluk modunu GERÇEK fotoğrafla denemek için: muz, avokado, domates)

Kullanım:
    python tools/grocery_store_ekle.py GroceryStoreDataset-master.zip
    python tools/grocery_store_ekle.py GroceryStoreDataset-master/       # açılmış klasör
    python tools/train.py --sadece-gercek
Kaldırmak için:  python tools/urun_ekle.py <herhangi bir zip/klasör> --sil grocery
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.prices import generate_prices  # noqa: E402

# Kaba sınıf klasörü -> (urun_id, Türkçe ad, kategori, temsili taban fiyat TL)
SINIFLAR = {
    "Fruit/Banana": ("gs_muz", "Muz (kg)", "Meyve-Sebze", 80),
    "Fruit/Avocado": ("gs_avokado", "Avokado (adet)", "Meyve-Sebze", 35),
    "Fruit/Apple": ("gs_elma", "Elma (kg)", "Meyve-Sebze", 45),
    "Fruit/Orange": ("gs_portakal", "Portakal (kg)", "Meyve-Sebze", 40),
    "Fruit/Lemon": ("gs_limon", "Limon (kg)", "Meyve-Sebze", 50),
    "Fruit/Kiwi": ("gs_kivi", "Kivi (kg)", "Meyve-Sebze", 90),
    "Fruit/Pear": ("gs_armut", "Armut (kg)", "Meyve-Sebze", 60),
    "Fruit/Pineapple": ("gs_ananas", "Ananas (adet)", "Meyve-Sebze", 120),
    "Fruit/Pomegranate": ("gs_nar", "Nar (kg)", "Meyve-Sebze", 55),
    "Fruit/Melon": ("gs_kavun", "Kavun (kg)", "Meyve-Sebze", 35),
    "Vegetables/Tomato": ("gs_domates", "Domates (kg)", "Meyve-Sebze", 45),
    "Vegetables/Cucumber": ("gs_salatalik", "Salatalık (kg)", "Meyve-Sebze", 40),
    "Vegetables/Pepper": ("gs_biber", "Biber (kg)", "Meyve-Sebze", 70),
    "Vegetables/Aubergine": ("gs_patlican", "Patlıcan (kg)", "Meyve-Sebze", 55),
    "Vegetables/Potato": ("gs_patates", "Patates (kg)", "Meyve-Sebze", 25),
    "Vegetables/Onion": ("gs_sogan", "Kuru soğan (kg)", "Meyve-Sebze", 20),
    "Vegetables/Carrots": ("gs_havuc", "Havuç (kg)", "Meyve-Sebze", 25),
    "Packages/Milk": ("gs_sut", "Süt 1 L (genel)", "Süt Ürünleri", 40),
    "Packages/Juice": ("gs_meyve_suyu", "Meyve suyu 1 L (genel)", "İçecek", 55),
    "Packages/Yoghurt": ("gs_yogurt", "Yoğurt (genel)", "Süt Ürünleri", 60),
}

ORNEK = {"Fruit/Banana": "reyon_muz_gercek", "Fruit/Avocado": "reyon_avokado_gercek",
         "Vegetables/Tomato": "reyon_domates_gercek"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak", help="GroceryStoreDataset zip dosyası veya klasörü")
    ap.add_argument("--en-fazla", type=int, default=150, help="sınıf başına en fazla görüntü")
    args = ap.parse_args()

    src = Path(args.kaynak)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        print("Zip açılıyor...")
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp
    ds = next((p for p in [src / "dataset", *src.glob("*/dataset")] if (p / "train").exists()), None)
    if ds is None:
        sys.exit("'dataset/train' klasörü bulunamadı. Doğru zip'i verdiğinizden emin olun.")

    rng = np.random.default_rng(0)
    urunler = pd.read_csv(config.PRODUCTS_CSV)
    fiyatlar = pd.read_csv(config.PRICES_CSV)
    config.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for klasor, (uid, ad, kat, taban) in SINIFLAR.items():
        files = sorted((ds / "train" / klasor).rglob("*.jpg")) + sorted((ds / "val" / klasor).rglob("*.jpg"))
        if not files:
            print("  ! bulunamadı:", klasor)
            continue
        if len(files) > args.en_fazla:
            files = [files[i] for i in sorted(rng.choice(len(files), args.en_fazla, replace=False))]
        hedef = config.TRAIN_DIR / uid
        if hedef.exists():
            shutil.rmtree(hedef)
        hedef.mkdir(parents=True)
        for f in files:
            shutil.copy(f, hedef / f"grocery_{f.parent.name}_{f.name}")
        urunler = pd.concat([urunler[urunler["urun_id"] != uid], pd.DataFrame([{
            "urun_id": uid, "ad": ad, "kategori": kat, "birim": "adet", "kaynak": "grocery"}])])
        fiyatlar = pd.concat([fiyatlar[fiyatlar["urun_id"] != uid],
                              pd.DataFrame(generate_prices(uid, taban, rng))])
        print(f"  + {uid:<16} {len(files):>4} görüntü  ({ad})")
        # Ürün tanıma için test örnekleri ve olgunluk için gerçek reyon fotoğrafları
        test = sorted((ds / "test" / klasor).rglob("*.jpg"))
        if test:
            for j, i in enumerate(rng.choice(len(test), min(2, len(test)), replace=False)):
                shutil.copy(test[i], config.SAMPLE_DIR / f"urun_{uid}_{j}.jpg")
        if klasor in ORNEK:
            for j, i in enumerate(rng.choice(len(test), min(4, len(test)), replace=False)):
                shutil.copy(test[i], config.SAMPLE_DIR / f"{ORNEK[klasor]}_{j}.jpg")
    urunler.to_csv(config.PRODUCTS_CSV, index=False)
    fiyatlar.to_csv(config.PRICES_CSV, index=False)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print("Tamam. Eğitmek için:  python tools/train.py --sadece-gercek")


if __name__ == "__main__":
    main()
