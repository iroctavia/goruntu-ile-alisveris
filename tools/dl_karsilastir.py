"""
KLASİK YÖNTEM vs DERİN ÖĞRENME karşılaştırması (isteğe bağlı)

Klasik: el ile tasarlanmış öznitelikler (HSV histogramı + HOG + renk momentleri)
Derin : ImageNet'te önceden eğitilmiş MobileNetV3-Small'un son evrişim
        katmanının çıktısı (576 boyutlu öznitelik), aynı k-NN / SVM ile.
        Buna "transfer öğrenme / öznitelik çıkarıcı olarak CNN" denir.

Ders 1'deki ayrım:  insan -> filtre -> sonuç   (klasik, filtreyi biz tasarlarız)
                    veri  -> ağ    -> sonuç    (derin, filtreleri ağ öğrenir)

Kurulum (yalnızca bu betik için, ~1 GB):
    pip install -r requirements-dl.txt
Çalıştırma:
    python tools/dl_karsilastir.py --sadece-gercek
Çıktı: models/klasik_vs_derin.txt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import config  # noqa: E402
from core.features import extract_features  # noqa: E402
from core.recognition import IMG_EXT, build_models, _prep  # noqa: E402


def load_images(sadece_gercek: bool):
    imgs, y, groups = [], [], []
    for gid_cls, d in enumerate(sorted(p for p in config.TRAIN_DIR.iterdir() if p.is_dir())):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() not in IMG_EXT or (sadece_gercek and f.name.startswith("sentetik_")):
                continue
            im = cv2.imread(str(f))
            if im is not None:
                imgs.append(_prep(im))
                y.append(d.name)
                groups.append(len(groups))
    return imgs, np.array(y), np.array(groups)


def cnn_features(imgs):
    import torch
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights).eval()
    tf = weights.transforms()
    feats = []
    with torch.no_grad():
        for im in imgs:
            rgb = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
            x = tf(rgb).unsqueeze(0)
            f = model.avgpool(model.features(x)).flatten(1)
            feats.append(f.numpy()[0])
    return np.array(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sadece-gercek", action="store_true")
    args = ap.parse_args()
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    imgs, y, _ = load_images(args.sadece_gercek)
    print(f"{len(imgs)} görüntü, {len(set(y))} sınıf")
    n_min = min(np.bincount(np.unique(y, return_inverse=True)[1]))
    cv = StratifiedKFold(n_splits=max(2, min(5, n_min)), shuffle=True, random_state=0)

    lines = []
    for ad, fn in [("Klasik (HSV hist + HOG)", lambda ims: np.array([extract_features(i) for i in ims])),
                   ("Derin (MobileNetV3 öznitelik)", cnn_features)]:
        t0 = time.time()
        X = fn(imgs)
        sure = (time.time() - t0) / len(imgs) * 1000
        for mad, model in build_models().items():
            acc = cross_val_score(model, X, y, cv=cv).mean()
            line = f"{ad:<32} {mad:<5} doğruluk=%{100 * acc:5.1f}  öznitelik süresi={sure:6.1f} ms/görüntü  boyut={X.shape[1]}"
            print(line)
            lines.append(line)
    config.MODEL_DIR.mkdir(exist_ok=True)
    (config.MODEL_DIR / "klasik_vs_derin.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
