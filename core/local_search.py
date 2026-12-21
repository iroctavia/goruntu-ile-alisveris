"""Çevrimdışı görsel arama: ORB anahtar noktaları + RANSAC + HSV histogram benzerliği."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

ORB_FEATURES = 1500
MATCH_SIDE = 640


@dataclass
class Match:
    urun_id: str
    ad: str
    skor: float
    inlier: int
    renk: float
    foto: Path


def _prepare(img):
    h, w = img.shape[:2]
    s = MATCH_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(cv2.GaussianBlur(img, (0, 0), 0.5 / s), (int(w * s), int(h * s)),
                         interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    return img, gray


def _hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 8], [0, 180, 0, 256])
    return cv2.normalize(h, None, 1, 0, cv2.NORM_L1).flatten()


def describe(img):
    small, gray = _prepare(img)
    orb = cv2.ORB_create(ORB_FEATURES)
    kp, des = orb.detectAndCompute(gray, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return {"pts": pts, "des": des, "hist": _hist(small)}


class Katalog:
    def __init__(self, root: Path = config.KATALOG_DIR):
        self.root = Path(root)
        self.meta = pd.read_csv(self.root / "katalog.csv")
        self.ad = dict(zip(self.meta["urun_id"], self.meta["ad"]))
        self.items = self._load_index()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _files(self):
        return sorted(p for p in self.root.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    def _load_index(self):
        cache = self.root / "indeks.pkl"
        files = self._files()
        stamp = [(str(p.relative_to(self.root)), p.stat().st_mtime) for p in files]
        if cache.exists():
            data = pickle.loads(cache.read_bytes())
            if data.get("stamp") == stamp:
                # Proje klasörü taşınmış olabilir: fotoğraf yollarını bugünkü konuma göre yeniden kur
                for it in data["items"]:
                    it["foto"] = self.root / it["urun_id"] / Path(it["foto"]).name
                return data["items"]
        items = []
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            items.append({"urun_id": p.parent.name, "foto": p, **describe(img)})
        cache.write_bytes(pickle.dumps({"stamp": stamp, "items": items}))
        return items

    def _inliers(self, q, item):
        if q["des"] is None or item["des"] is None or len(q["des"]) < 8 or len(item["des"]) < 8:
            return 0
        pairs = self.matcher.knnMatch(q["des"], item["des"], k=2)
        # Lowe oran testi
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
        if len(good) < 8:
            return len(good) // 2
        src = q["pts"][[m.queryIdx for m in good]]
        dst = item["pts"][[m.trainIdx for m in good]]
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
        return int(mask.sum()) if mask is not None else 0

    def search(self, img, top: int = 5, exclude: Path | None = None) -> list[Match]:
        q = describe(img)
        best = {}
        for it in self.items:
            if exclude is not None and it["foto"] == exclude:
                continue
            inl = self._inliers(q, it)
            renk = float(cv2.compareHist(q["hist"], it["hist"], cv2.HISTCMP_INTERSECT))
            skor = inl + 40 * renk
            uid = it["urun_id"]
            if uid not in best or skor > best[uid].skor:
                best[uid] = Match(uid, self.ad.get(uid, uid), skor, inl, renk, it["foto"])
        return sorted(best.values(), key=lambda m: -m.skor)[:top]


def guven(matches: list[Match]) -> float:
    """İlk sonucun ikinciden ne kadar ayrıştığına göre 0-1 arası güven."""
    if not matches:
        return 0.0
    if len(matches) == 1:
        return 1.0
    a, b = matches[0].skor, matches[1].skor
    return float(np.clip((a - b) / max(a, 1e-6) * 2, 0, 1))
