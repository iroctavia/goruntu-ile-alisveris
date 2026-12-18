"""Anında Görüntü ile Alışveriş. Çalıştırma: streamlit run app.py"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import config, lens, prices
from core import segmentation as seg
from core.features import isolate_product, color_histogram
from core.local_search import Katalog, _prepare, describe, guven
from core.preprocessing import load_image, bgr2rgb, preprocess
from core.recognition import load_models, predict
from core.ripeness import analyze, YONTEMLER

st.set_page_config(page_title="Görüntü ile Alışveriş", page_icon="🛒", layout="wide")

ARAMA = ["🌐 İnternette görsel arama (Google Lens)", "📁 Yerel katalog (çevrimdışı)",
         "🧠 Sınıflandırıcı (k-NN / SVM)"]


def image_input(key: str, ornek_filtre: str) -> np.ndarray | None:
    kaynak = st.radio("Görüntü kaynağı", ["📷 Kamera ile çek", "🖼️ Galeriden yükle", "🧪 Örnek görüntü"],
                      horizontal=True, key=f"{key}_src")
    data = None
    if kaynak.startswith("📷"):
        f = st.camera_input("Fotoğraf çek", key=f"{key}_cam")
        data = f.getvalue() if f else None
    elif kaynak.startswith("🖼️"):
        f = st.file_uploader("Galeriden bir görsel seç", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             key=f"{key}_up")
        data = f.getvalue() if f else None
    else:
        files = sorted(p for p in config.SAMPLE_DIR.glob("*") if ornek_filtre in p.name)
        if not files and "_" in ornek_filtre:
            genel = ornek_filtre.split("_")[0] + "_"
            files = sorted(p for p in config.SAMPLE_DIR.glob("*") if genel in p.name)
        if not files:
            st.info("Örnek görüntü yok. Önce `python tools/make_samples.py` çalıştırın.")
            return None
        p = st.selectbox("Örnek", files, format_func=lambda p: p.name, key=f"{key}_ex")
        data = p.read_bytes()
    if data is None:
        return None
    try:
        return load_image(data)
    except ValueError as e:
        st.error(str(e))
        return None


def show(img, caption, gray=False):
    st.image(img if gray or img.ndim == 2 else bgr2rgb(img), caption=caption, width="stretch")


def show_preprocess(pre: dict):
    st.markdown("**Ön işleme** (Ders 2: örnekleme ve örtüşme · Ders 4: medyan filtre · "
                "Dönüşümler: histogram eşitleme / CLAHE)")
    keys = [k for k in pre if k != "sonuc"]
    cols = st.columns(len(keys))
    names = {"1_yeniden_ornekleme": "1) Gauss + yeniden örnekleme",
             "2_medyan_filtre": "2) Medyan filtre",
             "3_beyaz_dengesi": "3) Gri-dünya beyaz dengesi",
             "4_clahe": "4) CLAHE (L kanalı)"}
    for c, k in zip(cols, keys):
        with c:
            show(pre[k], names.get(k, k))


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
    st.caption("⚠️ Çevrimdışı modda fiyatlar temsili verilerdir. Gerçek fiyatlar için internette arama "
               "yöntemini kullan.")


def kurulum_notu():
    st.warning("İnternette arama için SerpApi anahtarı gerekli. Proje klasöründe "
               "`.streamlit/secrets.toml` dosyası oluşturup içine şunu yaz, sonra uygulamayı yeniden başlat:")
    st.code('SERPAPI_KEY = "buraya-kendi-anahtarin"', language="toml")
    st.caption("Ücretsiz hesap: serpapi.com → Sign up → Dashboard → API Key. Ayrıntı README'de.")


st.sidebar.title("🛒 Görüntü ile Alışveriş")
mod = st.sidebar.radio("Mod", ["🔎 Fiyat karşılaştır", "🍌 Markette olgunluk"])
st.sidebar.markdown("---")
adimlar = st.sidebar.checkbox("Ara işlem adımlarını göster (sunum modu)", value=True)
beyaz = st.sidebar.checkbox("Gri-dünya beyaz dengesi", value=False,
                            help="Sarı market ışığını düzeltir. Sahne tek renkse (tüm reyon sarı muz) "
                                 "görüntüyü maviye kaydırabilir, o yüzden varsayılan kapalı.")
KEY = lens.api_key()
st.sidebar.caption("🌐 SerpApi anahtarı: " + ("bulundu ✅" if KEY else "yok (çevrimdışı mod)"))


if mod.startswith("🔎"):
    st.title("🔎 Ürünü tarat, fiyatları karşılaştır")
    st.write("Arkadaşının evinde gördüğün ürünün fotoğrafını çek ya da galeriden yükle. Ürün internette "
             "görsel olarak aranır, bulunan ürünün online marketlerdeki fiyatları listelenir.")
    yontem = st.radio("Arama yöntemi", ARAMA, index=0 if KEY else 1, horizontal=True, key="m1_yontem")
    img = image_input("m1", "urun_")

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
                sorgu = st.text_input("Bulunan ürün (gerekirse düzelt)", lens.urun_adi_tahmini(sonuc),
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
                secili = st.selectbox("Ürün (gerekirse düzelt)", ids, format_func=lambda u: kat.ad.get(u, u))
            st.markdown("---")
            st.subheader(f"💰 {kat.ad.get(secili, secili)} için fiyatlar")
            sahte_fiyatlar(secili, kat.ad.get(secili, secili))
            if adimlar and eslesme:
                with st.expander("🔬 Görüntü işleme adımları (ORB + RANSAC)", expanded=False):
                    q = describe(img)
                    small, gray = _prepare(img)
                    kp = [cv2.KeyPoint(float(x), float(y), 8) for x, y in q["pts"]]
                    a, b = st.columns(2)
                    with a:
                        show(cv2.drawKeypoints(small, kp, None, (0, 255, 0)), f"ORB anahtar noktaları ({len(kp)})")
                    ref = cv2.imread(str(eslesme[0].foto))
                    r = describe(ref)
                    rs, _ = _prepare(ref)
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
                    if q["des"] is not None and r["des"] is not None:
                        pairs = bf.knnMatch(q["des"], r["des"], k=2)
                        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
                        mask = None
                        if len(good) >= 8:
                            src = q["pts"][[m.queryIdx for m in good]]
                            dst = r["pts"][[m.trainIdx for m in good]]
                            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
                        inl = [m for i, m in enumerate(good) if mask is None or mask[i]]
                        rkp = [cv2.KeyPoint(float(x), float(y), 8) for x, y in r["pts"]]
                        with b:
                            show(cv2.drawMatches(small, kp, rs, rkp, inl[:60], None, matchColor=(0, 255, 0),
                                                 flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS),
                                 f"RANSAC sonrası tutarlı eşleşmeler ({len(inl)})")
                    st.markdown("**Renk benzerliği**: HSV (H×S = 30×8) histogram kesişimi. "
                                "Skor = RANSAC inlier sayısı + 40 × renk benzerliği.")

    elif img is not None:
        bundle = load_models()
        if bundle is None:
            st.warning("Eğitilmiş model bulunamadı. Terminalde `python tools/train.py` çalıştırın.")
        urunler = prices.load_products()
        ad = dict(zip(urunler["urun_id"], urunler["ad"]))
        c1, c2 = st.columns([1, 1])
        with c1:
            show(img, "Girdi görüntüsü")
        with c2:
            varsayilan = 0
            if bundle is not None:
                model_adi = st.radio("Sınıflandırıcı", list(bundle["models"]), index=1, horizontal=True,
                                     help="k-NN: en yakın komşular. SVM: maksimum marjlı ayırıcı.")
                tahmin = predict(bundle, img, model_adi)
                st.subheader("Tanıma sonucu")
                for uid, p in tahmin:
                    st.progress(min(p, 1.0), text=f"{ad.get(uid, uid)}  ·  %{100 * p:.0f}")
                if tahmin[0][1] < config.CONFIDENCE_MIN:
                    st.warning("Model emin değil. Lütfen aşağıdan doğru ürünü seçin "
                               "veya ürünü düz bir zemin önünde yeniden çekin.")
                if bundle.get("scores"):
                    st.caption("Çapraz doğrulama doğruluğu: " + ", ".join(
                        f"{k} %{100 * v:.0f}" for k, v in bundle["scores"].items()))
                if tahmin[0][0] in ad:
                    varsayilan = list(urunler["urun_id"]).index(tahmin[0][0])
            secili = st.selectbox("Ürün (gerekirse düzelt)", urunler["urun_id"], index=varsayilan,
                                  format_func=lambda u: ad[u])
        st.markdown("---")
        st.subheader(f"💰 {ad[secili]} için fiyatlar")
        sahte_fiyatlar(secili, ad[secili])

        if adimlar:
            with st.expander("🔬 Görüntü işleme adımları (ürün tanıma)", expanded=False):
                pre = preprocess(img, white_balance=beyaz)
                show_preprocess(pre)
                x = pre["sonuc"]
                gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
                crop, mask, (bx, by, bw, bh) = isolate_product(x)
                kutu = x.copy()
                cv2.rectangle(kutu, (bx, by), (bx + bw, by + bh), (0, 0, 255), 3)
                st.markdown("**Ürünü arka plandan ayırma ve kenarlar** (Kenar belirleme dersi + Ders 6)")
                a, b, c, d = st.columns(4)
                with a:
                    show(seg.sobel_magnitude(gray), "Sobel |∇f|", gray=True)
                with b:
                    show(seg.laplacian_of_gaussian(gray), "LoG (Marr-Hildreth)", gray=True)
                with c:
                    show(seg.canny_auto(gray), "Canny (eşik = Otsu)", gray=True)
                with d:
                    show(kutu, "En büyük kontur -> ürün kutusu")
                st.markdown("**Renk histogramı özniteliği** (HSV, 16×4×4 = 256 kutu)")
                h = color_histogram(crop, mask)
                st.bar_chart(pd.DataFrame({"oran": h}))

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
    img = image_input("m2", f"reyon_{meyve}")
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

        if adimlar:
            with st.expander("🔬 Görüntü işleme adımları (olgunluk)", expanded=False):
                show_preprocess(sonuc["pre"])
                st.markdown(f"**Bölütleme: {yontem}** (Hafta 7 / Kümeleme dersi) → "
                            "**Morfoloji** (Ders 6) → **Etiketleme** (Ders 2, 8-komşuluk)")
                s = sonuc["steps"]
                cols = st.columns(5)
                for c, (k, t) in zip(cols, [("ham_maske", "Ham maske"), ("acma", "Açma (A∘B)"),
                                            ("kapama", "Kapama (A•B)"), ("delik_doldurma", "Delik doldurma")]):
                    with c:
                        show(s[k], t, gray=True)
                with cols[4]:
                    lab = s["etiketler"]
                    show(seg.label_colors(lab) * (lab[..., None] > 0), f"{lab.max()} nesne (etiketli)", gray=True)
                info = sonuc["info"]
                if "kmeans_labels" in info:
                    k1, k2 = st.columns(2)
                    with k1:
                        show(seg.label_colors(info["kmeans_labels"]), "K-means kümeleri (k=4, Lab a-b)", gray=True)
                    with k2:
                        st.markdown("**J amaç fonksiyonu (küme içi uzaklıklar toplamı)**")
                        st.line_chart(pd.DataFrame({"J": info["kmeans_J"]}))
                if "otsu_T" in info:
                    st.markdown(f"**Doygunluk kanalı eşikleri** · Kendi Otsu: **{info['otsu_T']}** · "
                                f"OpenCV Otsu: **{info['otsu_T_opencv']:.0f}** · "
                                f"İteratif algoritma: **{info['otsu_T_iteratif']:.1f}**")
                hsv = cv2.cvtColor(sonuc["pre"]["2_medyan_filtre"], cv2.COLOR_BGR2HSV)
                h1, h2 = st.columns(2)
                with h1:
                    show(hsv[:, :, 0], "H (renk tonu) kanalı", gray=True)
                with h2:
                    show(hsv[:, :, 1], "S (doygunluk) kanalı", gray=True)
                st.markdown("**Nesne içi renk tonu histogramı** (Dönüşümler: histogram)")
                lab = s["etiketler"]
                if lab.max() > 0:
                    hist = np.bincount(hsv[:, :, 0][lab > 0], minlength=180)
                    st.bar_chart(pd.DataFrame({"piksel sayısı": hist}))
                for r in res:
                    st.markdown(f"**#{r.idx}** · {r.evre} · {r.aciklama}")
