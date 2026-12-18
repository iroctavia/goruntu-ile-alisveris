"""
Ürün tanıma modelini eğitir ve değerlendirir.

Kullanım:
    python tools/train.py                # veri çoğaltma açık
    python tools/train.py --no-augment   # çoğaltma kapalı (karşılaştırma için)
    python tools/train.py --sadece-gercek  # 'sentetik_' ile başlayan yapay görüntüleri atla

Çıktılar:
    models/urun_siniflandirici.joblib  -> arayüzün kullandığı model
    models/rapor.txt                    -> doğruluk, sınıf bazlı rapor
    models/karisiklik_<model>.png       -> karışıklık matrisi (sunumda kullanılabilir)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.recognition import load_dataset, evaluate, train_and_save  # noqa: E402


def save_confusion(cm, labels, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(labels), 1 + 0.6 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--sadece-gercek", action="store_true",
                    help="sentetik_*.png dosyalarını eğitime katma")
    args = ap.parse_args()

    train_dir = config.TRAIN_DIR
    tmp = None
    if args.sadece_gercek:
        tmp = Path(tempfile.mkdtemp())
        for d in config.TRAIN_DIR.iterdir():
            if d.is_dir():
                files = [f for f in d.iterdir() if not f.name.startswith("sentetik_")]
                if files:
                    (tmp / d.name).mkdir()
                    for f in files:
                        shutil.copy(f, tmp / d.name / f.name)
        train_dir = tmp

    print("Veri okunuyor:", train_dir)
    X, y, groups, orig = load_dataset(train_dir, use_augment=not args.no_augment)
    if len(set(y)) < 2:
        sys.exit("En az 2 ürün klasörü ve her birinde fotoğraf gerekli.")
    print(f"Fotoğraf: {orig.sum()}, çoğaltma dahil örnek: {len(y)}, öznitelik boyutu: {X.shape[1]}")

    print("Gruplu çapraz doğrulama yapılıyor (birkaç dakika sürebilir)...")
    res = evaluate(X, y, groups, orig)
    config.MODEL_DIR.mkdir(exist_ok=True)
    lines = []
    for name, r in res.items():
        line = f"{name}: doğruluk = %{100 * r['accuracy']:.1f}"
        print(line)
        lines += [line, r["report"], ""]
        save_confusion(r["confusion"], r["labels"], f"{name} - karışıklık matrisi",
                       config.MODEL_DIR / f"karisiklik_{name.replace('-', '').lower()}.png")
    (config.MODEL_DIR / "rapor.txt").write_text("\n".join(lines), encoding="utf-8")

    train_and_save(X, y, scores=res)
    print("Model kaydedildi:", config.MODEL_PATH)
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
