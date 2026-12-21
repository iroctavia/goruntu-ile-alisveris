"""Meyve türünü otomatik bulma testleri."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.meyve_tanima import lens_tahmin, yerel_tahmin  # noqa: E402
from core.preprocessing import load_image  # noqa: E402
from core.recognition import load_models  # noqa: E402

ORNEK = Path(__file__).resolve().parents[1] / "data" / "ornek_goruntuler"


def test_lens_oylama():
    sonuc = {"visual_matches": [{"title": "Muz Kg - Migros"}, {"title": "Yerli muz 1 kg"},
                                {"title": "Banana fresh"}, {"title": "Domates salkım"}]}
    assert lens_tahmin(sonuc)[0] == "muz"


def test_lens_kararsiz():
    sonuc = {"visual_matches": [{"title": "Muz"}, {"title": "Domates"}]}
    assert lens_tahmin(sonuc)[0] is None


@pytest.mark.parametrize("dosya,beklenen", [
    ("reyon_domates_gercek_0.jpg", "domates"),
    ("reyon_muz_gercek_1.jpg", "muz"),
    ("reyon_avokado_gercek_0.jpg", "avokado"),
    ("reyon_avokado_gercek_1.jpg", "avokado"),   # yanında portakal ve elma olan karışık reyon
    ("reyon_karpuz.png", "karpuz"),
])
def test_yerel_tahmin(dosya, beklenen):
    p = ORNEK / dosya
    if not p.exists():
        pytest.skip("örnek görüntü yok")
    img = load_image(p.read_bytes())
    assert yerel_tahmin(img, load_models())[0] == beklenen


@pytest.mark.parametrize("dosya,beklenen", [
    ("reyon_avokado_gercek_3.jpg", "avokado"),
    ("reyon_muz_gercek_2.jpg", "muz"),
])
@pytest.mark.parametrize("alfa,beta", [(0.75, 0), (1.2, 10)])
def test_isiga_dayaniklilik(dosya, beklenen, alfa, beta):
    """Loş ya da aşırı aydınlık çekimde de aynı meyve bulunmalı."""
    import cv2
    p = ORNEK / dosya
    if not p.exists():
        pytest.skip("örnek görüntü yok")
    img = cv2.convertScaleAbs(load_image(p.read_bytes()), alpha=alfa, beta=beta)
    assert yerel_tahmin(img, load_models())[0] == beklenen


def test_lens_desteklenmeyen_sebze():
    from core.meyve_tanima import tespit_et
    sonuc = {"visual_matches": [{"title": "Kuru Soğan 1 Kg"}, {"title": "KIRMIZI SOĞAN - Migros"},
                                {"title": "Red onion"}, {"title": "Domates"}]}
    t = tespit_et(None, None, sonuc)
    assert not t.destekli and t.ad == "Soğan"


def test_lens_meyve_sebze_degil():
    from core.meyve_tanima import tespit_et
    sonuc = {"visual_matches": [{"title": "Ülker Dido 35 g"}] * 6, "related_content": [{"query": "Ülker Dido"}]}
    t = tespit_et(None, None, sonuc)
    assert not t.destekli and t.ad == "Ülker Dido"
