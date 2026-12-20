"""Anında Görüntü ile Alışveriş. Çalıştırma: streamlit run app.py"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import config, lens, prices
from core.local_search import Katalog, guven
from core.preprocessing import load_image, bgr2rgb
from core.ripeness import analyze, YONTEMLER

st.set_page_config(page_title="Görüntü ile Alışveriş", page_icon="🛒", layout="wide")

ARAMA = ["🌐 İnternette görsel arama", "📁 Yerel katalog"]


def image_input(key: str) -> np.ndarray | None:
    kaynak = st.radio("Görüntü kaynağı", ["📷 Kamera ile çek", "🖼️ Galeriden yükle"],
                      horizontal=True, key=f"{key}_src")
    if kaynak.startswith("📷"):
        f = st.camera_input("Fotoğraf çek", key=f"{key}_cam")
    else:
        f = st.file_uploader("Galeriden bir görsel seç", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             key=f"{key}_up")
    if f is None:
        return None
    try:
        return load_image(f.getvalue())
    except ValueError as e:
        st.error(str(e))
        return None


def show(img, caption, gray=False):
    st.image(img if gray or img.ndim == 2 else bgr2rgb(img), caption=caption, width="stretch")


def img_hash(img: np.ndarray) -> str:
    return hashlib.md5(img.tobytes()).hexdigest()


@st.cache_resource(show_spinner="Katalog indeksi hazırlanıyor...")
def katalog():
    return Katalog() if (config.KATALOG_DIR / "katalog.csv").exists() else None


# Aynı fotoğraf için API'yi tekrar çağırıp kredi harcamamak için önbellek
@st.cache_data(show_spinner=False, max_entries=50)
def lens_cached(h: str, _img: np.ndarray, key: str) -> dict:
    return lens.lens_ara(_img, key)


@st.cache_data(show_spinner=False, max_entries=100)
def fiyat_cached(sorgu: str, key: str) -> list[dict]:
    return lens.fiyat_ara(sorgu, key)


def market_siralama(marketler) -> list[str]:
    pop = [m for m in lens.POPULER if m in marketler]
    return pop + sorted(m for m in marketler if m not in pop)


def teklif_tablosu(df: pd.DataFrame, key: str):
    """df sütunları: market, baslik, fiyat, teslimat, link"""
    if df.empty:
        st.info("Fiyatlı sonuç bulunamadı. Ürün adını düzenleyip tekrar aramayı dene.")
        return
    f1, f2, f3 = st.columns([3, 1.3, 1.2])
    tum = market_siralama(df["market"].unique())
    with f1:
        secili = st.multiselect("Marketler (popülerlik sırasıyla)", tum, default=tum, key=f"{key}_mk")
    with f2:
        sira = st.radio("Fiyat sıralaması", ["Ucuzdan pahalıya", "Pahalıdan ucuza"], key=f"{key}_sr")
    with f3:
        bilinen = st.checkbox("Yalnızca bilinen marketler", value=False, key=f"{key}_bl",
                              help="Listede popüler market olarak tanımlı olmayan satıcıları gizler.")
    d = df[df["market"].isin(secili)]
    if bilinen:
        d = d[d["market"].isin(lens.POPULER)]
    d = d.sort_values("fiyat", ascending=sira.startswith("Ucuz")).reset_index(drop=True)
    if d.empty:
        st.info("Seçilen filtrelerle sonuç yok.")
        return
    en_ucuz = d.loc[d["fiyat"].idxmin()]
    m1, m2, m3 = st.columns(3)
    m1.metric("En ucuz", f"{en_ucuz['fiyat']:.2f} TL", en_ucuz["market"], delta_color="off")
    m2.metric("En pahalı", f"{d['fiyat'].max():.2f} TL")
    m3.metric("Olası tasarruf", f"{d['fiyat'].max() - d['fiyat'].min():.2f} TL")
    d = d.assign(fark=(d["fiyat"] - d["fiyat"].min()).round(2))
    st.dataframe(
        d[["market", "baslik", "fiyat", "fark", "teslimat", "link"]],
        hide_index=True, width="stretch",
        column_config={
            "market": "Market", "baslik": "Ürün",
            "fiyat": st.column_config.NumberColumn("Fiyat (TL)", format="%.2f"),
            "fark": st.column_config.NumberColumn("En ucuza fark", format="%.2f"),
            "teslimat": "Teslimat",
            "link": st.column_config.LinkColumn("Bağlantı", display_text="Aç"),
        })


def sahte_fiyatlar(urun_id: str, ad: str):
    df = prices.compare(urun_id)
    if df.empty:
        st.info("Bu ürün için fiyat verisi yok.")
        return
    teklif_tablosu(pd.DataFrame({
        "market": df["market"], "baslik": ad, "fiyat": df["fiyat_tl"],
        "teslimat": df["teslimat_dk"].astype(str) + " dk", "link": None}), key=f"sahte_{urun_id}")


def kurulum_notu():
    st.warning("İnternette arama için SerpApi anahtarı gerekli. Proje klasöründe "
               "`.streamlit/secrets.toml` dosyası oluşturup içine şunu yaz, sonra uygulamayı yeniden başlat:")
    st.code('SERPAPI_KEY = "buraya-kendi-anahtarin"', language="toml")
    st.caption("Ücretsiz hesap: serpapi.com → Sign up → Dashboard → API Key. Ayrıntı README'de.")


ASSETS = Path(__file__).parent / "assets"


def _b64(ad: str) -> str:
    p = ASSETS / ad
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def tema(arka_plan: str):
    menu, orta = _b64("arka_menu.jpg"), _b64(arka_plan)
    st.markdown(f"""<style>
    [data-testid="stApp"] {{
        background: #6a9f6c url("data:image/jpeg;base64,{orta}") center / cover fixed no-repeat;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] > div:first-child {{
        background: #1b3c23 url("data:image/jpeg;base64,{menu}") center top / 100% auto no-repeat;
    }}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span, [data-testid="stSidebar"] small {{ color: #f3f7ee !important; }}
    [data-testid="stMainBlockContainer"], .block-container {{
        background: rgba(255, 255, 255, 0.92);
        border-radius: 18px;
        padding: 2rem 2.5rem 2.5rem;
        max-width: min(1250px, calc(100% - 6rem));
        margin: 3.5rem auto 2.5rem;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.18);
    }}
    </style>""", unsafe_allow_html=True)


st.sidebar.title("🛒 Görüntü ile Alışveriş")
mod = st.sidebar.radio("Mod", ["🔎 Fiyat karşılaştır", "🍌 Markette olgunluk"])
st.sidebar.markdown("---")
beyaz = st.sidebar.checkbox("Market ışığı dengesi", value=False,
                            help="Sarı market ışığını düzeltir. Sahne tek renkse (tüm reyon sarı muz) "
                                 "görüntüyü maviye kaydırabilir, o yüzden varsayılan kapalı.")
KEY = lens.api_key()
tema("arka_urun.jpg" if mod.startswith("🔎") else "arka_meyve.jpg")
st.sidebar.caption("🌐 SerpApi anahtarı: " + ("bulundu ✅" if KEY else "yok (çevrimdışı mod)"))


if mod.startswith("🔎"):
    st.title("🔎 Ürünü tarat, fiyatları karşılaştır")
    yontem = st.radio("Arama yöntemi", ARAMA, index=0 if KEY else 1, horizontal=True, key="m1_yontem")
    img = image_input("m1")

    if img is not None and yontem == ARAMA[0]:
        if not KEY:
            kurulum_notu()
        else:
            c1, c2 = st.columns([1, 2])
            with c1:
                show(img, "Girdi görüntüsü")
            try:
                with st.spinner("Görsel internette aranıyor..."):
                    sonuc = lens_cached(img_hash(img), img, KEY)
            except Exception as e:
                st.error(f"Görsel arama başarısız: {e}")
                sonuc = None
            if sonuc is not None:
                benzer = lens.benzerler(sonuc)
                with c2:
                    st.subheader("Görsel olarak benzer sonuçlar")
                    if not benzer:
                        st.info("Benzer görsel bulunamadı. Ürünü daha yakından ve düz çekmeyi dene.")
                    cols = st.columns(4)
                    for i, b in enumerate(benzer[:8]):
                        with cols[i % 4]:
                            if b["gorsel"]:
                                st.image(b["gorsel"], width="stretch")
                            fiyat = f" · {b['fiyat']:.2f} {b['para'] or ''}" if b["fiyat"] else ""
                            st.caption(f"[{b['baslik'][:60]}]({b['link']}) · {b['market']}{fiyat}")
                st.markdown("---")
                sorgu = st.text_input("Bulunan ürün", lens.urun_adi_tahmini(sonuc),
                                      key=f"sorgu_{img_hash(img)}")
                if sorgu:
                    st.subheader(f"💰 {sorgu} için fiyatlar")
                    try:
                        with st.spinner("Fiyatlar aranıyor..."):
                            teklifler = fiyat_cached(sorgu, KEY)
                    except Exception as e:
                        st.error(f"Fiyat araması başarısız: {e}")
                        teklifler = []
                    teklifler += [{**b, "teslimat": ""} for b in benzer
                                  if b["fiyat"] and (b["para"] in (None, "₺", "TRY", "TL"))]
                    df = pd.DataFrame(teklifler, columns=["market", "baslik", "fiyat", "teslimat", "link"])
                    df = df.drop_duplicates(subset=["market", "fiyat"])
                    teklif_tablosu(df, "lens")
                    st.caption("Fiyatlar Google Alışveriş ve Google Lens sonuçlarından anlık alınır.")

    elif img is not None and yontem == ARAMA[1]:
        kat = katalog()
        if kat is None:
            st.warning("Katalog yok. `python tools/urun_ekle.py` ile ürün fotoğrafı ekleyin.")
        else:
            c1, c2 = st.columns([1, 2])
            with c1:
                show(img, "Girdi görüntüsü")
            with st.spinner("Katalogda aranıyor..."):
                eslesme = kat.search(img, top=5)
            with c2:
                st.subheader("Katalogdaki en benzer ürünler")
                cols = st.columns(5)
                for c, m in zip(cols, eslesme):
                    with c:
                        st.image(str(m.foto), width="stretch")
                        st.caption(f"**{m.ad}**  \n{m.inlier} eşleşme · renk %{100 * m.renk:.0f}")
                g = guven(eslesme)
                st.progress(g, text=f"Güven: %{100 * g:.0f}")
                if g < 0.25:
                    st.warning("İlk iki sonuç birbirine yakın; doğru ürünü aşağıdan seç.")
                ids = [m.urun_id for m in eslesme] + [u for u in kat.ad if u not in {m.urun_id for m in eslesme}]
                secili = st.selectbox("Ürün", ids, format_func=lambda u: kat.ad.get(u, u))
            st.markdown("---")
            st.subheader(f"💰 {kat.ad.get(secili, secili)} için fiyatlar")
            sahte_fiyatlar(secili, kat.ad.get(secili, secili))

else:
    st.title("🍌 Markette: hangisini almalıyım?")
    st.write("Tek bir meyvenin ya da tüm reyonun fotoğrafını çek. Her meyvenin olgunluk yüzdesini "
             "hesaplayıp en uygun olanı işaretleyelim.")
    c1, c2, c3 = st.columns(3)
    with c1:
        meyve = st.selectbox("Meyve / sebze", list(config.FRUITS), format_func=lambda k: config.FRUITS[k]["ad"])
    with c2:
        if config.FRUITS[meyve]["klimakterik"]:
            ne_zaman = st.selectbox("Ne zaman tüketeceksin?", list(config.TUKETIM_HEDEF))
            hedef = config.TUKETIM_HEDEF[ne_zaman]
        else:
            st.info("Karpuz hasattan sonra olgunlaşmaz; şu an olgun olanı seçmelisin.")
            hedef = 100
    with c3:
        yontem = st.selectbox("Bölütleme yöntemi", YONTEMLER,
                              help="Üç yöntemi aynı fotoğrafta deneyip sonuçları karşılaştırabilirsin.")
    img = image_input("m2")
    if img is not None:
        with st.expander("✂️ İlgi alanı (ROI): yalnızca bu reyonu analiz et", expanded=False):
            st.caption("Fotoğrafta yan reyondaki ürünler (ör. domatesin yanındaki salatalık) varsa "
                       "kaydırıcılarla kırp. Kırpma, analizi yalnızca istenen bölgeyle sınırlar.")
            r1, r2 = st.columns(2)
            with r1:
                xr = st.slider("Yatay aralık (%)", 0, 100, (0, 100), key="roi_x")
            with r2:
                yr = st.slider("Dikey aralık (%)", 0, 100, (0, 100), key="roi_y")
            h0, w0 = img.shape[:2]
            x0, x1 = int(w0 * xr[0] / 100), max(int(w0 * xr[1] / 100), int(w0 * xr[0] / 100) + 10)
            y0, y1 = int(h0 * yr[0] / 100), max(int(h0 * yr[1] / 100), int(h0 * yr[0] / 100) + 10)
            img = img[y0:y1, x0:x1]
        with st.spinner("Analiz ediliyor..."):
            sonuc = analyze(img, meyve, yontem, hedef, white_balance=beyaz)
        res, best = sonuc["results"], sonuc["best"]
        a, b = st.columns([3, 2])
        with a:
            show(sonuc["annotated"], "Sonuç: yeşil kalın çerçeve = en iyi seçim")
        with b:
            if not res:
                st.error("Meyve bulunamadı. Başka bir bölütleme yöntemi deneyin veya daha yakından çekin.")
            else:
                if "✓" in best.karar:
                    st.success(f"🏆 En iyi seçim: **#{best.idx}** · olgunluk %{best.olgunluk:.0f} · {best.karar}")
                else:
                    st.warning(f"Hiçbiri tam istediğin olgunlukta değil. En yakın seçenek: **#{best.idx}** · "
                               f"olgunluk %{best.olgunluk:.0f} · {best.karar}")
                if sonuc["info"].get("izgara"):
                    st.info("Reyon çok yoğun olduğu için salkımlar tek tek ayrılamadı; reyon bölgelere "
                            "ayrılıp her bölgenin olgunluğu ölçüldü. Numara = bölge.")
                else:
                    st.write(f"{len(res)} adet {config.FRUITS[meyve]['ad'].lower()} bulundu.")
                st.caption(best.aciklama)
        if res:
            tablo = pd.DataFrame([{
                "No": r.idx, "Olgunluk %": r.olgunluk, "Alınabilirlik puanı": r.alinabilirlik,
                "Karar": r.karar, "Evre": r.evre,
                **{k: (f"%{100 * v:.0f}" if v <= 1 and k not in ("dışbükeylik", "çizgi kontrastı") else f"{v:.2f}")
                   for k, v in r.oranlar.items()}} for r in res])
            st.dataframe(tablo.sort_values("Alınabilirlik puanı", ascending=False),
                         hide_index=True, width="stretch")
        st.caption("Olgunluk tahmini yalnızca kabuk rengine ve şekline dayanır; koku, sertlik ve ses "
                   "(karpuzda tıklatma) gibi ipuçlarını görüntüden ölçemeyiz.")
