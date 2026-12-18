import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import lens  # noqa: E402


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status
        self.headers = {"content-type": "application/json"}
        self.content = b"x"

    def json(self):
        return self._d


LENS = {"visual_matches": [
    {"title": "Eti Wapps Karamelli Bisküvi 36 g - Migros", "source": "Migros Sanal Market",
     "link": "https://m", "thumbnail": "t", "price": {"extracted_value": 14.5, "currency": "TRY"}},
    {"title": "Eti Wapps Karamelli 36 G Fiyatı", "source": "www.a101.com.tr", "link": "https://a"},
    {"title": "Wapps Karamelli Eti", "source": "Trendyol", "link": "https://t"},
]}
SHOP = {"shopping_results": [
    {"title": "Eti Wapps 36 g", "source": "Getir", "extracted_price": 15.0, "product_link": "https://g"},
    {"title": "Eti Wapps 36 g", "source": "CarrefourSA", "extracted_price": 13.75, "link": "https://c"},
    {"title": "Eti Wapps", "source": "Fiyatsız Mağaza"},
]}


def test_akis(monkeypatch):
    monkeypatch.setattr(lens.requests, "post", lambda *a, **k: FakeResp({"image_id": "abc"}))

    def fake_get(url, params, timeout):
        assert params["api_key"] == "k"
        return FakeResp(LENS if params["engine"] == "google_lens" else SHOP)

    monkeypatch.setattr(lens.requests, "get", fake_get)
    img = np.zeros((2000, 1500, 3), np.uint8)
    sonuc = lens.lens_ara(img, "k")
    b = lens.benzerler(sonuc)
    assert b[0]["market"] == "Migros" and b[0]["fiyat"] == 14.5 and b[1]["market"] == "A101"
    ad = lens.urun_adi_tahmini(sonuc)
    assert "Wapps" in ad and "Migros" not in ad
    f = lens.fiyat_ara(ad, "k")
    assert [x["market"] for x in f] == ["Getir", "CarrefourSA"]


def test_jpeg_siniri():
    img = (np.random.default_rng(0).random((3000, 4000, 3)) * 255).astype(np.uint8)
    assert len(lens._jpeg(img)) <= lens.MAX_UPLOAD


def test_hata(monkeypatch):
    monkeypatch.setattr(lens.requests, "get", lambda *a, **k: FakeResp({"error": "Invalid API key."}, 401))
    try:
        lens.fiyat_ara("x", "k")
    except lens.LensHatasi as e:
        assert "Invalid" in str(e)
    else:
        raise AssertionError
