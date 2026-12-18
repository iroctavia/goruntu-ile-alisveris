"""Proje genelindeki ayarlar (eşikler, renk aralıkları, dosya yolları)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
SAMPLE_DIR = DATA_DIR / "ornek_goruntuler"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "urun_siniflandirici.joblib"
PRODUCTS_CSV = DATA_DIR / "urunler.csv"
PRICES_CSV = DATA_DIR / "fiyatlar.csv"
KATALOG_DIR = DATA_DIR / "katalog"

# --- Ön işleme (Ders 2 + Dönüşümler + Ders 4) ---------------------------
MAX_SIDE = 800            # uzun kenar en fazla bu kadar piksel olsun (yeniden örnekleme)
MEDIAN_KSIZE = 5          # medyan filtre penceresi (tuz-biber gürültüsü için)
GAUSS_KSIZE = 5           # Gauss alçak geçiren filtre penceresi
CLAHE_CLIP = 2.0          # CLAHE (lokal histogram eşitleme) kırpma sınırı
CLAHE_GRID = 8            # CLAHE blok sayısı (8x8 blok)

# --- Ürün tanıma (Mod 1) ---------------------------------------------------
HIST_BINS = (16, 4, 4)    # H, S, V için histogram kutu sayısı -> 16*4*4 = 256 boyut
HOG_SIZE = (128, 128)     # HOG için görüntü yeniden boyutlandırma
KNN_K = 3
CONFIDENCE_MIN = 0.45     # bunun altındaki tahminlerde kullanıcıdan onay istenir

# --- Olgunluk (Mod 2): meyveye özel ayarlar ---------------------------------
# hue_bands: maskeyi oluşturmak için kullanılan H aralıkları (çift eşikleme)
# s_min / v_min: gri raf, beyaz etiket gibi doygun olmayan arka planı atmak için
# min_area_ratio: görüntü alanına göre en küçük nesne (gürültü bileşenlerini atar)
# split_touching: birbirine değen meyveleri mesafe dönüşümü + watershed ile ayır
# kenar_yardimi: değen meyveleri ayırırken Canny kenarlarını da kullan (varsayılan: evet)
# max_delik_orani: bundan küçük iç boşluklar (leke, parlama) doldurulur; büyükler
#                  (meyveler arası gölge/ambalaj) doldurulmaz
FRUITS = {
    "muz": {
        "ad": "Muz",
        "hue_bands": [(18, 45), (35, 85)],      # sarı + yeşil kabuk (18 altı portakal/turuncu)
        "s_min": 70, "v_min": 60,
        "min_area_ratio": 0.004,
        "max_delik_orani": 0.01,
        "split_touching": False,                 # muz uzun ve kavisli; watershed aşırı böler
        "klimakterik": True,
        "gunluk_olgunlasma": 12,                 # oda sıcaklığında ~%12/gün (kaba tahmin)
    },
    "domates": {
        "ad": "Domates",
        "hue_bands": [(0, 22), (165, 179), (22, 85)],  # kırmızı (iki uçta) + turuncu + yeşil
        "s_min": 80, "v_min": 50,
        "min_area_ratio": 0.0008,                # yoğun reyonda domatesler küçük görünür
        "max_delik_orani": 0.003,
        "split_touching": True,
        "klimakterik": True,
        "gunluk_olgunlasma": 10,
    },
    "avokado": {
        "ad": "Avokado (Hass)",
        "hue_bands": [(20, 95)],                 # yeşil (ham) kabuk
        "dark_v_max": 90,                        # + koyu mor/siyah (olgun) kabuk: V <= 90
        "s_min": 40, "v_min": 30,
        "min_area_ratio": 0.0015,
        "max_delik_orani": 0.003,
        "split_touching": True,
        "klimakterik": True,
        "gunluk_olgunlasma": 15,
    },
    "karpuz": {
        "ad": "Karpuz",
        "hue_bands": [(30, 95)],                 # yeşil kabuk (sarı tarla lekesi delik doldurmayla eklenir;
                                                 # sarı bandı eklersek karton/tahta zemin de maskeye girer)
        "s_min": 35, "v_min": 25,
        "min_area_ratio": 0.02,
        "max_delik_orani": 0.03,
        "kenar_yardimi": False,                  # kabuk çizgileri sahte kenar üretir
        "split_touching": True,
        "klimakterik": False,                    # hasattan sonra olgunlaşmaz!
        "gunluk_olgunlasma": 0,
    },
}

# Kullanıcının "ne zaman yiyeceğim" seçimine göre hedef olgunluk yüzdesi
TUKETIM_HEDEF = {
    "Bugün": 90,
    "2-3 gün içinde": 70,
    "Yaklaşık 1 hafta sonra": 50,
}

# Popülerlik sırası (sahte/temsili; dokümanda açıkça belirtilir)
MARKETLER = ["Getir", "Migros Sanal Market", "Trendyol Go", "A101 Kapıda", "CarrefourSA", "Şok Market"]
