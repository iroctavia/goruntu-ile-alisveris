"""
Freiburg Groceries Dataset'ten (Jund ve ark., 2016) seçili kategorileri indirip
eğitim klasörüne ekler. 25 sınıf, 5000 adet 256x256 market ürünü fotoğrafı.
Kaynak: https://github.com/PhilJd/freiburg_groceries_dataset

Bu set marka değil KATEGORİ içerir (ör. "çikolata": farklı markalardan
çikolatalar). Bu yüzden her kategori ayrı bir "genel" ürün olarak eklenir ve
kaynak="freiburg" olarak işaretlenir. İstenirse
`python tools/urun_ekle.py ... --sil freiburg` ile kaldırılabilir.

Kullanım:
    python tools/freiburg_indir.py              # her kategoriden 60 görüntü
    python tools/freiburg_indir.py --adet 120
    python tools/freiburg_indir.py --arsiv indirilen.tar.gz   # elle indirdiyseniz
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.prices import generate_prices  # noqa: E402

URL = ("http://aisdatasets.informatik.uni-freiburg.de/"
       "freiburg_groceries_dataset/freiburg_groceries_dataset.tar.gz")

# Freiburg klasörü -> (urun_id, Türkçe ad, kategori, temsili taban fiyat TL)
KATEGORILER = {
    "CHOCOLATE": ("fr_cikolata", "Çikolata (genel)", "Atıştırmalık", 45),
    "CANDY": ("fr_seker", "Şekerleme (genel)", "Atıştırmalık", 35),
    "CHIPS": ("fr_cips", "Cips (genel)", "Atıştırmalık", 50),
    "COFFEE": ("fr_kahve", "Kahve (genel)", "İçecek", 180),
    "TEA": ("fr_cay", "Çay (genel)", "İçecek", 120),
    "JUICE": ("fr_meyve_suyu", "Meyve suyu 1 L (genel)", "İçecek", 55),
    "SODA": ("fr_gazli_icecek", "Gazlı içecek (genel)", "İçecek", 45),
    "MILK": ("fr_sut", "Süt 1 L (genel)", "Süt Ürünleri", 40),
    "PASTA": ("fr_makarna", "Makarna 500 g (genel)", "Temel Gıda", 25),
    "CEREAL": ("fr_gevrek", "Kahvaltılık gevrek (genel)", "Kahvaltılık", 90),
    "JAM": ("fr_recel", "Reçel (genel)", "Kahvaltılık", 75),
    "HONEY": ("fr_bal", "Bal (genel)", "Kahvaltılık", 250),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adet", type=int, default=60, help="her kategoriden kaç görüntü")
    ap.add_argument("--arsiv", help="önceden indirilmiş .tar.gz yolu")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp())
    arsiv = Path(args.arsiv) if args.arsiv else tmp / "freiburg.tar.gz"
    if not args.arsiv:
        print("İndiriliyor (birkaç yüz MB olabilir):", URL)
        urllib.request.urlretrieve(URL, arsiv)
    print("Açılıyor...")
    with tarfile.open(arsiv) as t:
        try:
            t.extractall(tmp, filter="data")      # Python 3.12+: güvenli açma
        except TypeError:
            t.extractall(tmp)
    images = next(tmp.rglob("images"), None)
    if images is None:
        sys.exit("Arşivde 'images' klasörü bulunamadı.")

    rng = np.random.default_rng(0)
    urunler = pd.read_csv(config.PRODUCTS_CSV)
    fiyatlar = pd.read_csv(config.PRICES_CSV)
    for klasor, (uid, ad, kat, taban) in KATEGORILER.items():
        src = images / klasor
        if not src.exists():
            print("  ! bulunamadı:", klasor)
            continue
        files = sorted(src.glob("*.png")) + sorted(src.glob("*.jpg"))
        sec = rng.choice(len(files), size=min(args.adet, len(files)), replace=False)
        hedef = config.TRAIN_DIR / uid
        hedef.mkdir(parents=True, exist_ok=True)
        for i in sec:
            shutil.copy(files[i], hedef / f"freiburg_{files[i].name}")
        urunler = pd.concat([urunler[urunler["urun_id"] != uid], pd.DataFrame([{
            "urun_id": uid, "ad": ad, "kategori": kat, "birim": "adet", "kaynak": "freiburg"}])])
        fiyatlar = pd.concat([fiyatlar[fiyatlar["urun_id"] != uid],
                              pd.DataFrame(generate_prices(uid, taban, rng))])
        print(f"  + {uid:<18} {len(sec):>4} görüntü")
    urunler.to_csv(config.PRODUCTS_CSV, index=False)
    fiyatlar.to_csv(config.PRICES_CSV, index=False)
    shutil.rmtree(tmp, ignore_errors=True)
    print("Tamam. Eğitmek için:  python tools/train.py --sadece-gercek")


if __name__ == "__main__":
    main()
