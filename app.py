"""Anında Görüntü ile Alışveriş. Çalıştırma: streamlit run app.py"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core import config, lens, prices, tema
from core import segmentation as seg
from core.features import isolate_product, color_histogram
from core.local_search import Katalog, _prepare, describe, guven
from core.preprocessing import load_image, bgr2rgb, preprocess
from core.ripeness import analyze, segment, YONTEMLER
from core.meyve_tanima import tespit_et
from core.recognition import load_models

st.set_page_config(page_title="Görüntü ile Alışveriş", page_icon=str(tema.FAVICON), layout="wide")
tema.uygula()

# Kenar çubuğundaki ayarlar kaldırıldı: işlem adımları her zaman (kapalı bölüm olarak) gösterilir,
# gri-dünya beyaz dengesi kapalıdır.
ADIMLAR = True
BEYAZ = False


def image_input(key: str) -> np.ndarray | None:
    kaynak = st.radio("Görüntü kaynağı", ["Galeriden yükle", "Kamera ile çek"],
                      horizontal=True, key=f"{key}_src", label_visibility="collapsed")
    if kaynak == "Kamera ile çek":
        f = st.camera_input("Fotoğraf çek", key=f"{key}_cam")
    else:
        f = st.file_uploader("Galeriden bir görsel seç", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             key=f"{key}_up")
    data = f.getvalue() if f else None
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
    st.markdown("**Ön işleme**")
    keys = [k for k in pre if k != "sonuc"]
    cols = st.columns(len(keys))
    names = {"1_yeniden_ornekleme": "Gauss + yeniden örnekleme",
             "2_medyan_filtre": "Medyan filtre",
             "3_beyaz_dengesi": "Gri-dünya beyaz dengesi",
             "4_clahe": "CLAHE (L kanalı)"}
    for i, (c, k) in enumerate(zip(cols, keys), 1):
        with c:
            show(pre[k], f"{i}) {names.get(k, k)}")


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
    f1, f2, f3 = st.columns([2.8, 1.6, 1.3], vertical_alignment="bottom")
    tum = market_siralama(df["market"].unique())
    with f1:
        secili = st.multiselect("Marketler (popülerlik sırasıyla)", tum, default=tum, key=f"{key}_mk")
    with f2:
        sira = st.selectbox("Fiyat sıralaması", ["Ucuzdan pahalıya", "Pahalıdan ucuza"], key=f"{key}_sr")
    with f3:
        bilinen = st.checkbox("Bilinen marketler", value=False, key=f"{key}_bl",
                              help="Listede popüler market olarak tanımlı olmayan satıcıları gizler.")
    d = df[df["market"].isin(secili)]
    if bilinen:
        d = d[d["market"].isin(lens.POPULER)]
    d = d.sort_values("fiyat", ascending=sira.startswith("Ucuz")).reset_index(drop=True)
    if d.empty:
        st.info("Seçilen filtrelerle sonuç yok.")
        return
    en_ucuz = d.loc[d["fiyat"].idxmin()]
    en_pahali = d.loc[d["fiyat"].idxmax()]
    m1, m2, m3 = st.columns(3)
    m1.metric("En ucuz", f"{en_ucuz['fiyat']:.2f} TL", en_ucuz["market"], delta_color="off", delta_arrow="off")
    m2.metric("En pahalı", f"{en_pahali['fiyat']:.2f} TL", en_pahali["market"], delta_color="off",
              delta_arrow="off")
    m3.metric("Olası tasarruf", f"{d['fiyat'].max() - d['fiyat'].min():.2f} TL", f"{len(d)} teklif",
              delta_color="off", delta_arrow="off")
    d = d.assign(fark=(d["fiyat"] - d["fiyat"].min()).round(2))
    sutunlar = ["market", "baslik", "fiyat", "fark", "teslimat", "link"]
    if d["link"].isna().all():          # çevrimdışı modda bağlantı yok, boş sütunu gösterme
        sutunlar.remove("link")
    st.dataframe(
        d[sutunlar],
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
    st.caption("Çevrimdışı modda fiyatlar temsili verilerdir. Gerçek fiyatlar için internette arama "
               "yöntemini kullan.")


def internette_ara(img: np.ndarray) -> bool:
    """Google Lens (SerpApi) ile arar. Sonuç gösterildiyse True, aksi halde False döner
    (o zaman yerel kataloğa geçilir)."""
    try:
        with st.spinner("Görsel internette aranıyor..."):
            sonuc = lens_cached(img_hash(img), img, KEY)
    except Exception as e:
        st.info(f"İnternette arama yapılamadı ({e}). Yerel katalogda aranıyor.")
        return False
    benzer = lens.benzerler(sonuc)
    if not benzer:
        st.info("İnternette benzer görsel bulunamadı. Yerel katalogda aranıyor.")
        return False
    tema.rozet("İnternette görsel arama · Google Lens")
    c1, c2 = st.columns([1, 2])
    with c1:
        show(img, "Girdi görüntüsü")
    with c2:
        tahmin = lens.urun_adi_tahmini(sonuc)
        sorgu = st.text_input("Bulunan ürün (gerekirse düzelt)", tahmin, key=f"sorgu_{img_hash(img)}")
    st.markdown("---")
    if sorgu:
        tema.bolum("Fiyatlar", sorgu)
        try:
            with st.spinner("Fiyatlar aranıyor..."):
                teklifler = fiyat_cached(sorgu, KEY)
        except Exception as e:
            st.error(f"Fiyat araması başarısız: {e}")
            teklifler = []
        # Lens'in görsel eşleşmelerindeki fiyatlar fotoğraftaki ürüne aittir; kullanıcı adı
        # düzelttiyse bu fiyatlar yanlış ürüne ait olabilir, yalnızca yeni ada göre arama kullanılır.
        if sorgu.strip() == tahmin.strip():
            teklifler += [{**b, "teslimat": ""} for b in benzer
                          if b["fiyat"] and (b["para"] in (None, "₺", "TRY", "TL"))]
        df = pd.DataFrame(teklifler, columns=["market", "baslik", "fiyat", "teslimat", "link"])
        df = df.drop_duplicates(subset=["market", "fiyat"])
        teklif_tablosu(df, "lens")
    if ADIMLAR:
        urun_adimlari(img)
    return True


def urun_adimlari(img: np.ndarray):
    """Ürün fotoğrafına uygulanan ön işleme, kenar bulma ve renk histogramı adımları."""
    with st.expander("Görüntü işleme adımları", expanded=False):
        pre = preprocess(img, white_balance=BEYAZ)
        show_preprocess(pre)
        x = pre["sonuc"]
        gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        crop, mask, (bx, by, bw, bh) = isolate_product(x)
        kutu = x.copy()
        cv2.rectangle(kutu, (bx, by), (bx + bw, by + bh), (0, 0, 255), 3)
        st.markdown("**Ürünü arka plandan ayırma ve kenarlar**")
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
        st.bar_chart(pd.DataFrame({"oran": color_histogram(crop, mask)}))


def yontem_karsilastirma(pre: dict, meyve: str):
    """Üç bölütleme yöntemini aynı fotoğrafta çalıştırıp yan yana gösterir (yalnızca sunum için;
    uygulama sonucu her zaman HSV çift eşikleme ile hesaplar)."""
    st.markdown("**Bölütleme yöntemlerinin karşılaştırması**. "
                "Uygulama sonucu **HSV çift eşikleme** ile hesaplar; diğer ikisi karşılaştırma içindir.")
    img_seg = pre["sonuc"]
    img_color = pre.get("3_beyaz_dengesi", pre["2_medyan_filtre"])
    cols = st.columns(3)
    ayrinti = {}
    for c, y in zip(cols, YONTEMLER):
        labels, steps, info = segment(img_seg, meyve, y, img_color)
        ayrinti.update(info)
        with c:
            st.markdown(f"**{y}**" + (" ✅ kullanılan" if y == YONTEMLER[0] else ""))
            show(steps["ham_maske"], "Ham maske", gray=True)
            show(seg.label_colors(labels) * (labels[..., None] > 0), f"{labels.max()} nesne bulundu", gray=True)
    k1, k2 = st.columns(2)
    with k1:
        show(seg.label_colors(ayrinti["kmeans_labels"]), "K-means kümeleri (k=4, Lab a-b)", gray=True)
    with k2:
        st.markdown("**K-means J amaç fonksiyonu** (küme içi uzaklıklar toplamı; her adımda azalır, "
                    "değişmeyince algoritma durur)")
        st.line_chart(pd.DataFrame({"J": ayrinti["kmeans_J"]}))
    st.markdown(f"**Doygunluk kanalı eşikleri** · Kendi Otsu kodumuz: **{ayrinti['otsu_T']}** · "
                f"OpenCV Otsu: **{ayrinti['otsu_T_opencv']:.0f}** · "
                f"İteratif algoritma: **{ayrinti['otsu_T_iteratif']:.1f}**")


@st.cache_resource(show_spinner=False)
def modeller():
    return load_models()


def urun_bul(img: np.ndarray):
    """Önce Google Lens (anahtar varsa), karar çıkmazsa yerel renk + şekil + SVM tahmini."""
    sonuc = None
    if KEY:
        try:
            sonuc = lens_cached(img_hash(img), img, KEY)
        except Exception:
            sonuc = None
    return tespit_et(img, modeller(), sonuc)


MODLAR = ["Fiyat karşılaştır", "Olgunluk analizi"]
KEY = lens.api_key()
mod = tema.ust_menu(MODLAR, KEY is not None)
tema.arka_plan("arka_urun.jpg" if mod == MODLAR[0] else "arka_meyve.jpg")


if mod == MODLAR[0]:
    tema.baslik("Fiyat karşılaştırma", "Ürünü tarat, fiyatları karşılaştır",
                "Ürünün fotoğrafını yükle ya da çek. Ürünü görüntüden tanıyıp online marketlerdeki "
                "fiyatlarını listeleyelim.")
    img = image_input("m1")

    # Arama yöntemini sistem seçer: anahtar varsa önce Google Lens; anahtar yoksa,
    # internet hatası olursa ya da sonuç çıkmazsa yerel katalog (ORB + RANSAC).
    bulundu = img is not None and KEY is not None and internette_ara(img)

    if img is not None and not bulundu:
        kat = katalog()
        if kat is None:
            st.warning("Katalog yok. `python tools/urun_ekle.py` ile ürün fotoğrafı ekleyin.")
        else:
            tema.rozet("Yerel katalog · ORB + RANSAC", gri=True)
            c1, c2 = st.columns([1, 2])
            with c1:
                show(img, "Girdi görüntüsü")
            with st.spinner("Katalogda aranıyor..."):
                eslesme = kat.search(img, top=5)
            with c2:
                tema.bolum("Katalogdaki en benzer ürünler")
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
            tema.bolum("Fiyatlar", kat.ad.get(secili, secili))
            sahte_fiyatlar(secili, kat.ad.get(secili, secili))
            if ADIMLAR and eslesme:
                with st.expander("Görüntü işleme adımları · ORB + RANSAC", expanded=False):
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


else:
    tema.baslik("Olgunluk analizi", "Markette hangisini almalıyım?",
                "Tek bir meyvenin ya da sebzenin, veya tüm reyonun fotoğrafını yükle. Ürünü tanıyıp her birinin olgunluğunu ölçelim ve "
                "en uygun olanı işaretleyelim.")
    # Bölütleme yöntemi seçimi arayüzden kaldırıldı; en kararlı sonuç veren HSV çift eşikleme kullanılır.
    yontem = YONTEMLER[0]
    DESTEKLENEN = [config.FRUITS[k]["ad"] for k in config.FRUITS]
    tema.etiketler("Olgunluk analizi yapılabilen ürünler:", DESTEKLENEN)
    c1, _ = st.columns(2)
    with c1:
        ne_zaman = st.selectbox("Ne zaman tüketeceksin?", list(config.TUKETIM_HEDEF))
    img = image_input("m2")
    if img is not None:
        # Ürünü kullanıcı seçmez, fotoğraftan bulunur (core/meyve_tanima.py)
        with st.spinner("Ürün belirleniyor..."):
            tespit = urun_bul(img)
        if tespit.destekli:
            tema.rozet(f"Algılanan: {tespit.ad} · {tespit.kaynak}")
            if tespit.supheli:
                st.warning(f"Bu ürün **{tespit.supheli}** de olabilir. Fotoğraftaki ürün {tespit.ad.lower()} "
                           f"değilse olgunluk sonucu geçerli değildir.")
        else:
            tema.desteklenmiyor(tespit.ad, DESTEKLENEN)
        DIGER = "diger"
        meyve = tespit.meyve or DIGER
        # Lens emin olduğunda kullanıcıya sorulmaz. Yalnızca çevrimdışı (yerel) tahminde ya da
        # "başka bir ürün de olabilir" uyarısında düzeltme imkânı verilir.
        if tespit.kaynak != "Google Lens" or tespit.supheli:
            secenekler = list(config.FRUITS) + [DIGER]
            with st.expander("Yanlış mı algılandı? Düzelt", expanded=False):
                meyve = st.selectbox("Ürün", secenekler, index=secenekler.index(meyve),
                                     format_func=lambda k: config.FRUITS[k]["ad"] if k in config.FRUITS
                                     else "Başka bir ürün (desteklenmiyor)", key=f"duzelt_{img_hash(img)}")
        if meyve == DIGER:
            st.stop()
        if config.FRUITS[meyve]["klimakterik"]:
            hedef = config.TUKETIM_HEDEF[ne_zaman]
        else:
            st.info(f"{config.FRUITS[meyve]['ad']} hasattan sonra olgunlaşmaz; tüketim zamanı fark etmez, "
                    "şu an olgun olanı seçmelisin.")
            hedef = 100
        with st.expander("İlgi alanı (ROI): yalnızca bu reyonu analiz et", expanded=False):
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
            sonuc = analyze(img, meyve, yontem, hedef, white_balance=BEYAZ)
        res, best = sonuc["results"], sonuc["best"]
        a, b = st.columns([3, 2])
        with a:
            show(sonuc["annotated"], "Sonuç: yeşil kalın çerçeve = en iyi seçim")
        with b:
            if not res:
                st.error("Meyve bulunamadı. Daha yakından ya da daha iyi ışıkta çekmeyi dene.")
            else:
                if "✓" in best.karar:
                    st.success(f"En iyi seçim: **#{best.idx}** · olgunluk %{best.olgunluk:.0f} · {best.karar}")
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

        if ADIMLAR:
            with st.expander("Görüntü işleme adımları", expanded=False):
                show_preprocess(sonuc["pre"])
                st.markdown(f"**Bölütleme: {yontem}** → **Morfoloji** → **Etiketleme** (8-komşuluk)")
                s = sonuc["steps"]
                cols = st.columns(5)
                for c, (k, t) in zip(cols, [("ham_maske", "Ham maske"), ("acma", "Açma (A∘B)"),
                                            ("kapama", "Kapama (A•B)"), ("delik_doldurma", "Delik doldurma")]):
                    with c:
                        show(s[k], t, gray=True)
                with cols[4]:
                    lab = s["etiketler"]
                    show(seg.label_colors(lab) * (lab[..., None] > 0), f"{lab.max()} nesne (etiketli)", gray=True)
                yontem_karsilastirma(sonuc["pre"], meyve)
                hsv = cv2.cvtColor(sonuc["pre"]["2_medyan_filtre"], cv2.COLOR_BGR2HSV)
                h1, h2 = st.columns(2)
                with h1:
                    show(hsv[:, :, 0], "H (renk tonu) kanalı", gray=True)
                with h2:
                    show(hsv[:, :, 1], "S (doygunluk) kanalı", gray=True)
                st.markdown("**Nesne içi renk tonu histogramı**")
                lab = s["etiketler"]
                if lab.max() > 0:
                    hist = np.bincount(hsv[:, :, 0][lab > 0], minlength=180)
                    st.bar_chart(pd.DataFrame({"piksel sayısı": hist}))
                for r in res:
                    st.markdown(f"**#{r.idx}** · {r.evre} · {r.aciklama}")
