"""Arayüz görünümü: koyu tema için ek CSS ve küçük HTML parçaları."""
from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import streamlit as st

LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo.svg"
FAVICON = Path(__file__).resolve().parent.parent / "assets" / "favicon.png"
ASSETS = LOGO.parent


@lru_cache(maxsize=1)
def logo_veri() -> str:
    """Logoyu HTML içine gömmek için data URI."""
    return "data:image/svg+xml;base64," + base64.b64encode(LOGO.read_bytes()).decode()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
  --vurgu: #3DDC97;
  --vurgu-soluk: rgba(61, 220, 151, 0.12);
  --kart: #161B22;
  --kenar: #262D37;
  --soluk: #8B95A5;
}

.stApp :is(p, h1, h2, h3, h4, h5, li, label, input, textarea, button, td, th, div, span):not([data-testid="stIconMaterial"]) {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

/* Streamlit'in kendi üst çubuğu ve alt bilgisi */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

/* Sayfa genişliği ve boşluklar */
.block-container { max-width: 1120px; padding-top: 1rem; padding-bottom: 4rem; }

/* Başlık bloğu */
.ust-etiket { color: var(--vurgu); font-size: .78rem; font-weight: 600; letter-spacing: .12em;
              text-transform: uppercase; margin-bottom: .35rem; }
.ana-baslik { font-size: 2.15rem; font-weight: 700; line-height: 1.15; margin: 0 0 .55rem 0;
              letter-spacing: -.02em; }
.ana-aciklama { color: var(--soluk); font-size: 1.02rem; max-width: 46rem; margin-bottom: 1.6rem; }
.bolum-baslik { font-size: 1.12rem; font-weight: 600; margin: 1.6rem 0 .8rem 0; letter-spacing: -.01em; }
.bolum-baslik span { color: var(--soluk); font-weight: 400; }

/* Yöntem rozeti */
.rozet { display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .75rem;
         border-radius: 999px; font-size: .8rem; font-weight: 500; margin-bottom: 1rem;
         background: var(--vurgu-soluk); color: var(--vurgu); border: 1px solid rgba(61,220,151,.25); }
.rozet.gri { background: rgba(139,149,165,.12); color: #C3CAD5; border-color: rgba(139,149,165,.25); }
.rozet::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

/* Etiket listesi (desteklenen ürünler) */
.etiketler { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; margin: -.6rem 0 1.4rem 0; }
.etiketler .baslik { color: var(--soluk); font-size: .82rem; margin-right: .2rem; }
.etiketler .etiket { padding: .2rem .65rem; border-radius: 999px; font-size: .8rem; background: var(--kart);
                     border: 1px solid var(--kenar); color: #D5DAE2; }
/* Desteklenmeyen ürün kartı */
.uyari-kart { border: 1px solid rgba(245,180,80,.35); background: rgba(245,180,80,.08); border-radius: 14px;
              padding: 1rem 1.2rem; margin: .4rem 0 1rem 0; }
.uyari-kart .ust { color: #F5B450; font-size: .78rem; font-weight: 600; letter-spacing: .08em;
                   text-transform: uppercase; margin-bottom: .3rem; }
.uyari-kart .ad { font-size: 1.35rem; font-weight: 700; margin-bottom: .35rem; }
.uyari-kart .metin { color: #C3CAD5; font-size: .92rem; }

/* Üst menü çubuğu */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
.st-key-ust_menu { position: sticky; top: 0; z-index: 99; background: rgba(13,16,20,.88);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--kenar); padding: .7rem 0 .7rem 0; margin-bottom: 1.8rem; }
.marka { display: flex; align-items: center; gap: .65rem; }
.marka-logo { width: 36px; height: 36px; display: block; }
.marka-ad { font-weight: 600; font-size: 1.12rem; letter-spacing: -.02em; color: #E6E9EF; white-space: nowrap; }
.marka-ad span { color: var(--vurgu); font-weight: 700; }
.durum { display: flex; justify-content: flex-end; align-items: center; font-size: .8rem; color: #C3CAD5;
         white-space: nowrap; }
.durum .nokta { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: .45rem; }

/* Radyo düğmeleri: yuvarlak işaret yerine hap görünümü */
div[role="radiogroup"] { gap: .45rem; }
[data-testid="stRadioOption"] { border: 1px solid var(--kenar); border-radius: 999px;
    padding: .4rem 1rem; margin: 0 !important; background: var(--kart); cursor: pointer;
    transition: border-color .15s, background .15s; }
[data-testid="stRadioOption"]:hover { border-color: #3A4350; }
[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stRadioOption"] p { font-size: .9rem; }
[data-testid="stRadioOption"]:has(input:checked) { border-color: var(--vurgu); background: var(--vurgu-soluk); }
[data-testid="stRadioOption"]:has(input:checked) p { color: var(--vurgu); font-weight: 600; }
/* Üst menüdeki mod seçimi: sekme görünümü */
.st-key-ust_menu div[role="radiogroup"] { justify-content: center; gap: .25rem; background: var(--kart);
    border: 1px solid var(--kenar); border-radius: 12px; padding: .25rem; width: fit-content; margin: 0 auto; }
.st-key-ust_menu [data-testid="stRadioOption"] { border: 1px solid transparent; border-radius: 9px;
    background: transparent; padding: .42rem 1.1rem; }
.st-key-ust_menu [data-testid="stRadioOption"]:hover { background: #1C222B; }
.st-key-ust_menu [data-testid="stRadioOption"]:has(input:checked) { background: var(--vurgu-soluk);
    border-color: rgba(61,220,151,.3); }

/* Kartlar: metrik, görsel, yükleme alanı, açılır bölüm */
[data-testid="stMetric"] { background: var(--kart); border: 1px solid var(--kenar); border-radius: 14px;
                           padding: 1rem 1.15rem; }
[data-testid="stMetricLabel"] p { color: var(--soluk); font-size: .82rem; }
[data-testid="stMetricValue"] { font-weight: 700; letter-spacing: -.02em; }
[data-testid="stMetricDelta"] { color: var(--soluk) !important; background: transparent !important; padding-left: 0 !important; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #33404F; border-radius: 14px;
                                         background: var(--kart); padding: 1.6rem; }
[data-testid="stCameraInput"] { border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] details { border: 1px solid var(--kenar); border-radius: 14px; background: #11151B; }
[data-testid="stDataFrame"] { border: 1px solid var(--kenar); border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }
hr { border-color: var(--kenar) !important; margin: 1.6rem 0 !important; }
</style>
"""


@lru_cache(maxsize=4)
def _gorsel(ad: str) -> str:
    p = ASSETS / ad
    return base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


def arka_plan(ad: str):
    """Yeşil arka plan görseli; içerik koyu, yarı saydam bir kartın içinde kalır."""
    st.markdown(f"""<style>
    [data-testid="stApp"] {{
        background: #6a9f6c url("data:image/jpeg;base64,{_gorsel(ad)}") center / cover fixed no-repeat;
    }}
    .block-container {{
        background: rgba(13, 16, 20, 0.90);
        border-radius: 20px;
        margin: 2.5rem auto 3rem;
        padding: 1rem 2.2rem 3rem;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.35);
        max-width: min(1180px, calc(100% - 4rem));
    }}
    .st-key-ust_menu {{
        background: rgba(27, 60, 35, 0.95);
        border-radius: 14px;
        border-bottom: none;
        padding: .7rem 1rem;
        margin-top: .6rem;
    }}
    </style>""", unsafe_allow_html=True)


def uygula():
    st.markdown(CSS, unsafe_allow_html=True)


def baslik(etiket: str, metin: str, aciklama: str):
    st.markdown(f'<div class="ust-etiket">{html.escape(etiket)}</div>'
                f'<h1 class="ana-baslik">{html.escape(metin)}</h1>'
                f'<div class="ana-aciklama">{html.escape(aciklama)}</div>', unsafe_allow_html=True)


def bolum(metin: str, ek: str = ""):
    ek_html = f' <span>· {html.escape(ek)}</span>' if ek else ""
    st.markdown(f'<div class="bolum-baslik">{html.escape(metin)}{ek_html}</div>', unsafe_allow_html=True)


def rozet(metin: str, gri: bool = False):
    st.markdown(f'<span class="rozet{" gri" if gri else ""}">{html.escape(metin)}</span>',
                unsafe_allow_html=True)


def ust_menu(modlar: list[str], anahtar_var: bool) -> str:
    """Sayfanın üstünde sabit duran menü: solda marka, ortada mod seçimi, sağda bağlantı durumu."""
    with st.container(key="ust_menu"):
        c1, c2, c3 = st.columns([1.3, 1.4, 1.3], vertical_alignment="center")
        with c1:
            st.markdown(f'<div class="marka"><img class="marka-logo" src="{logo_veri()}" alt="Logo">'
                        '<div class="marka-ad">Görüntü ile <span>Alışveriş</span></div></div>',
                        unsafe_allow_html=True)
        with c2:
            mod = st.radio("Mod", modlar, horizontal=True, label_visibility="collapsed", key="mod")
        with c3:
            renk, metin = (("#3DDC97", "Çevrimiçi · Google Lens") if anahtar_var
                           else ("#8B95A5", "Çevrimdışı · yerel katalog"))
            st.markdown(f'<div class="durum"><span class="nokta" style="background:{renk}"></span>{metin}</div>',
                        unsafe_allow_html=True)
    return mod


def etiketler(baslik_metni: str, ogeler: list[str]):
    parca = "".join(f'<span class="etiket">{html.escape(o)}</span>' for o in ogeler)
    st.markdown(f'<div class="etiketler"><span class="baslik">{html.escape(baslik_metni)}</span>{parca}</div>',
                unsafe_allow_html=True)


def desteklenmiyor(ad: str, desteklenenler: list[str]):
    liste = ", ".join(desteklenenler[:-1]) + " ve " + desteklenenler[-1]
    st.markdown(f'<div class="uyari-kart"><div class="ust">Olgunluk analizi yapılamıyor</div>'
                f'<div class="ad">{html.escape(ad)}</div>'
                f'<div class="metin">Olgunluk analizi şu an yalnızca {html.escape(liste)} için '
                f'yapılabiliyor.</div></div>',
                unsafe_allow_html=True)
