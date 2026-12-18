"""
Kendi ürün fotoğraflarınızı projeye ekler.

Beklenen yapı (zip ya da klasör):
    urunlerim/
        ulker_cikolata/      foto1.jpg foto2.jpg ...
        eti_karam/           ...
        urun_bilgi.csv       (isteğe bağlı ama önerilir)

urun_bilgi.csv sütunları (UTF-8, virgülle ayrılmış):
    klasor,ad,gramaj,kategori,taban_fiyat
    ulker_cikolata,Ülker Sütlü Çikolata,80 g,Atıştırmalık,45
    eti_karam,Eti Karam Bitter Gofret,50 g,Atıştırmalık,25

Ne yapar?
  1) Fotoğrafları data/train/<klasor>/ (sınıflandırıcı) ve data/katalog/<klasor>/ (görsel arama) altına kopyalar
  2) Ürünü data/urunler.csv'ye ekler (varsa günceller)
  3) taban_fiyat'tan tüm marketler için TEMSİLİ fiyat üretir (data/fiyatlar.csv)
  4) --sil sentetik   : bilgisayarda çizilmiş örnek ürünleri kaldırır
     --sil freiburg   : Freiburg setinden gelen genel kategorileri kaldırır
     --sil grocery    : Grocery Store Dataset'ten gelen sınıfları kaldırır
     (birden fazla:  --sil sentetik freiburg)

Kullanım:
    python tools/urun_ekle.py urunlerim.zip
    python tools/urun_ekle.py urunlerim/ --sil sentetik
Sonra:
    python tools/train.py --sadece-gercek
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.prices import generate_prices  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}


def slug(s: str) -> str:
    tr = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    s = unicodedata.normalize("NFKD", s.translate(tr)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def find_root(path: Path) -> Path:
    """Zip içinde tek bir üst klasör varsa onun içine iner."""
    subs = [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(("__MACOSX", "."))]
    files = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT]
    if len(subs) == 1 and not files and not (path / "urun_bilgi.csv").exists():
        return find_root(subs[0])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak", help="zip dosyası veya klasör")
    ap.add_argument("--sil", nargs="*", default=[], choices=["sentetik", "freiburg", "grocery"],
                    help="bu kaynaktan gelen ürünleri kaldır")
    args = ap.parse_args()

    src = Path(args.kaynak)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp
    root = find_root(src)

    bilgi = {}
    csvs = list(root.glob("*.csv"))
    if csvs:
        df = pd.read_csv(csvs[0])
        df.columns = [c.strip().lower() for c in df.columns]
        for _, r in df.iterrows():
            bilgi[slug(str(r["klasor"]))] = r

    urunler = pd.read_csv(config.PRODUCTS_CSV)
    fiyatlar = pd.read_csv(config.PRICES_CSV)
    if "kaynak" not in urunler.columns:
        urunler["kaynak"] = "sentetik"
    if args.sil:
        eski = urunler[urunler["kaynak"].isin(args.sil)]["urun_id"].tolist()
        urunler = urunler[~urunler["kaynak"].isin(args.sil)]
        fiyatlar = fiyatlar[fiyatlar["urun_id"].isin(urunler["urun_id"])]
        for uid in eski:
            d = config.TRAIN_DIR / uid
            if d.exists():
                for f in d.glob("sentetik_*"):
                    f.unlink()
                for f in d.glob("freiburg_*"):
                    f.unlink()
                for f in d.glob("grocery_*"):
                    f.unlink()
                if not any(d.iterdir()):
                    d.rmdir()
        print(f"{len(eski)} ürün kaldırıldı ({', '.join(args.sil)}).")

    rng = np.random.default_rng()
    eklenen = 0
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("__MACOSX", "."))):
        uid = slug(d.name)
        imgs = [f for f in d.rglob("*") if f.suffix.lower() in IMG_EXT and not f.name.startswith("._")]
        if not imgs:
            continue
        hedef = config.TRAIN_DIR / uid
        kat_dir = config.KATALOG_DIR / uid
        hedef.mkdir(parents=True, exist_ok=True)
        kat_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(imgs):
            if f.suffix.lower() == ".heic":
                print(f"  ! {f.name}: HEIC desteklenmiyor, telefonda JPG olarak kaydedin.")
                continue
            shutil.copy(f, hedef / f"gercek_{i:03d}{f.suffix.lower()}")
            shutil.copy(f, kat_dir / f"gercek_{i:03d}{f.suffix.lower()}")
        r = bilgi.get(uid)
        ad = d.name.replace("_", " ").title()
        if r is not None:
            ad = f"{r['ad']} {r.get('gramaj', '')}".strip()
            kategori = r.get("kategori", "Diğer")
            taban = float(r.get("taban_fiyat", 50))
        else:
            kategori, taban = "Diğer", 50.0
            print(f"  ! {uid}: urun_bilgi.csv'de yok, ad='{ad}', taban fiyat=50 TL varsayıldı.")
        urunler = urunler[urunler["urun_id"] != uid]
        urunler = pd.concat([urunler, pd.DataFrame([{
            "urun_id": uid, "ad": ad, "kategori": kategori, "birim": "adet", "kaynak": "kullanıcı"}])])
        fiyatlar = fiyatlar[fiyatlar["urun_id"] != uid]
        fiyatlar = pd.concat([fiyatlar, pd.DataFrame(generate_prices(uid, taban, rng))])
        print(f"  + {uid:<28} {len(imgs):>3} fotoğraf  ->  {ad}")
        eklenen += 1

    urunler.to_csv(config.PRODUCTS_CSV, index=False)
    fiyatlar.to_csv(config.PRICES_CSV, index=False)
    kat_csv = config.KATALOG_DIR / "katalog.csv"
    kat = pd.read_csv(kat_csv) if kat_csv.exists() else pd.DataFrame(columns=["urun_id", "ad", "kategori", "foto_sayisi"])
    kul = urunler[urunler["kaynak"] == "kullanıcı"]
    for _, r in kul.iterrows():
        n = len(list((config.KATALOG_DIR / r["urun_id"]).glob("*")))
        kat = pd.concat([kat[kat["urun_id"] != r["urun_id"]], pd.DataFrame([{
            "urun_id": r["urun_id"], "ad": r["ad"], "kategori": r["kategori"], "foto_sayisi": n}])])
    kat.sort_values("urun_id").to_csv(kat_csv, index=False)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{eklenen} ürün eklendi. Şimdi modeli eğitin:  python tools/train.py --sadece-gercek")


if __name__ == "__main__":
    main()
