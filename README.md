# 🛒 Anında Görüntü ile Alışveriş

Görüntü İşleme dersi projesi. Uygulamanın iki modu var:

| Mod | Ne yapar? | Kullanılan başlıca yöntemler |
|---|---|---|
| **Fiyat karşılaştır** | Arkadaşının evinde gördüğün bir ürünü (çikolata, gofret, süt, makarna...) kamerayla çekersin ya da galeriden yüklersin. Ürün Google Lens gibi internette görsel olarak aranır, ne olduğu bulunur ve online marketlerdeki fiyatları listelenir. Sonuçları markete göre filtreleyebilir, ucuzdan pahalıya ya da pahalıdan ucuza sıralayabilirsin. İnternet yoksa ürün yerel katalogda (Türk markası ürün fotoğrafları) aranır. | İnternette görsel arama (Google Lens, SerpApi); çevrimdışı: **ORB** anahtar noktaları + **RANSAC** homografi + HSV histogram kesişimi; ayrıca HSV histogramı + HOG ile **k-NN** / **SVM** sınıflandırıcı |
| **Olgunluk analizi** | Tek bir meyvenin ya da tüm reyonun (muz, domates, avokado, karpuz) fotoğrafını çekersin. Meyvenin türünü uygulama kendisi bulur (SerpApi anahtarı varsa Google Lens, yoksa renk tonu + şekil ölçüleri + SVM; kod: `core/meyve_tanima.py`). Her meyveyi ayrı ayrı bulur, olgunluk yüzdesini hesaplar, "alınabilir mi?" diye karar verir ve **en iyi seçimi** resim üzerinde işaretler. | HSV **çift eşikleme**, **K-means** (Lab), **Otsu** (kendi yazdığımız), **açma/kapama/delik doldurma**, **8-komşuluk** bağlantılı bileşen etiketleme, mesafe dönüşümü + **watershed**, sınır çıkarma |

> ⚠️ **Fiyatlar hakkında:** İnternette arama yönteminde fiyatlar Google Alışveriş ve Google Lens sonuçlarından anlık gelir (gerçek veridir, ama Google'ın listelediği satıcılarla sınırlıdır). Çevrimdışı yöntemde (yerel katalog) fiyatlar `data/fiyatlar.csv` dosyasındaki **temsili (sahte)** verilerdir.

Her adımın hangi derse dayandığı ve nasıl çalıştığı [docs/TEKNIK_DOKUMAN.md](docs/TEKNIK_DOKUMAN.md) dosyasında, hocanın sorabileceği sorular ve cevapları [docs/SORU_CEVAP.md](docs/SORU_CEVAP.md) dosyasında.

---

## 1. Kurulum (bir kez)

Projeyi indir: `git clone https://github.com/iroctavia/goruntu-ile-alisveris.git` ya da GitHub sayfasında **Code → Download ZIP**.

**Gerekenler:** Python 3.10 veya üstü. Kontrol için terminale `python --version` yaz (Mac'te `python3 --version`).

```bash
# 1) Proje klasörüne gir
cd goruntu_alisveris

# 2) Sanal ortam oluştur (projenin kütüphaneleri bilgisayarın geri kalanına karışmasın)
python -m venv .venv

# 3) Sanal ortamı etkinleştir
#    Windows (PowerShell):   .venv\Scripts\Activate.ps1
#    Windows (cmd):          .venv\Scripts\activate.bat
#    Mac / Linux:            source .venv/bin/activate

# 4) Kütüphaneleri yükle
pip install -r requirements.txt
```

> Windows'ta PowerShell "betik çalıştırma devre dışı" hatası verirse bir kez şunu çalıştır:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 2. Çalıştırma

```bash
streamlit run app.py           # arayüzü aç -> tarayıcıda http://localhost:8501
```

Teslim edilen klasörde fiyat tablosu, örnek görüntüler ve eğitilmiş model hazır, doğrudan çalışır. Her şeyi sıfırdan üretmek istersen: `python tools/make_samples.py` (temsili fiyatlar + yapay görüntüler), ardından 3. bölümdeki adımlar.

Arayüzde üstteki menüden modu seç (**Fiyat karşılaştır** / **Olgunluk analizi**). Görüntü kaynağı olarak **Kamera ile çek** ya da **Galeriden yükle** seçebilirsin. Arama yöntemini uygulama kendisi seçer: SerpApi anahtarı varsa önce internette görsel arama (Google Lens) yapılır; anahtar yoksa, bağlantı hatası olursa ya da sonuç çıkmazsa yerel katalogda (ORB + RANSAC) aranır. Kullanılan yöntem sonuçların üstünde yazar. Her adımın çıktısı (ön işleme, kenarlar, maske, açma, kapama, k-means kümeleri, Otsu eşiği...) sonuçların altındaki **Görüntü işleme adımları** bölümündedir. Sunumda bu bölümü aç.

**Telefondan kullanmak için:** Bilgisayar ve telefon aynı Wi-Fi ağındaysa `streamlit run app.py` komutunun yazdığı "Network URL" adresini telefonda aç. Not: tarayıcılar kamerayı yalnızca güvenli bağlantıda (https ya da localhost) açar. Telefonda kamera açılmazsa fotoğrafı normal kamerayla çekip **Galeriden yükle** seçeneğini kullan.

## 2a. İnternette görsel arama kurulumu (SerpApi anahtarı)

Google Lens'in herkese açık resmi bir API'si yok. Uygulama Lens ve Google Alışveriş sonuçlarını [SerpApi](https://serpapi.com) üzerinden alır. Ücretsiz planda ayda **250 arama** hakkı var. Bir ürün taraması yaklaşık **2 arama** harcar (1 Lens + 1 fiyat araması), yani ayda yaklaşık 125 tarama yapılabilir. Aynı fotoğraf tekrar taranırsa sonuç önbellekten gelir, hak harcanmaz.

1. https://serpapi.com/users/sign_up adresinden ücretsiz hesap aç (e-posta ve telefon doğrulaması istiyor).
2. Giriş yaptıktan sonra **Dashboard → Your Private API Key** bölümündeki anahtarı kopyala.
3. Proje klasöründe `.streamlit` klasörü oluştur, içine `secrets.toml` adlı bir dosya koy. Örnek dosya hazır: `.streamlit/secrets.toml.example` dosyasını kopyalayıp adını `secrets.toml` yap ve anahtarını yapıştır:
   ```toml
   SERPAPI_KEY = "senin-anahtarin"
   ```
4. Uygulamayı yeniden başlat. Sağ üstte "Çevrimiçi · Google Lens" yazmalı.

> 🔒 `secrets.toml` dosyası `.gitignore` içinde, GitHub'a **yüklenmez**. Anahtarını kimseyle paylaşma; hocana göstermek için uygulamayı kendi bilgisayarında çalıştır.

Anahtar yoksa uygulama otomatik olarak **yerel katalog** yöntemine geçer ve internetsiz çalışır.

## 2b. Yerel katalog (çevrimdışı görsel arama)

`data/katalog/<urun_id>/` klasörlerinde 77 Türk markası ürünün 106 market fotoğrafı var. Çekilen fotoğraf bu fotoğraflarla **ORB anahtar noktaları + RANSAC** ile karşılaştırılır, en çok tutarlı eşleşme veren ürün seçilir. Katalogda olmayan bir ürün bu yöntemle bulunamaz; o durumda internetteki arama kullanılır. Yeni ürün eklemek için 4. bölümdeki `tools/urun_ekle.py` komutu fotoğrafları kataloğa da ekler. İlk çalıştırmada indeks birkaç saniyede oluşturulur ve `data/katalog/indeks.pkl` dosyasına kaydedilir.

Ölçülen başarı (birden fazla fotoğrafı olan ürünlerde, her fotoğraf sırayla dışarıda bırakılarak): **ilk sonuç doğru %86** (51 sorgunun 44'ü), sorgu başına ~0,6 sn.

## 3. Gerçek fotoğraflarla eğitim: Grocery Store Dataset

[Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset) İsveç marketlerinde telefonla çekilmiş yaklaşık 5.500 fotoğraf içerir. GitHub'dan indirdiğin `GroceryStoreDataset-master.zip` dosyasında fotoğraflar da var; ayrıca bir şey indirmene gerek yok.

```bash
python tools/grocery_store_ekle.py GroceryStoreDataset-master.zip   # 20 sınıfı ekler + gerçek reyon örnekleri
python tools/train.py --sadece-gercek                              # yapay görüntüler olmadan eğit (birkaç dakika)
```

Bu komutlar muz, avokado, domates, elma, süt, yoğurt, meyve suyu gibi 20 sınıfı ekler. Ayrıca `data/ornek_goruntuler/` altına `reyon_muz_gercek_*.jpg` gibi gerçek reyon fotoğrafları koyar; olgunluk modunu bunlarla deneyebilirsin. Teslim edilen model bu veriyle eğitildi: SVM **%70,0**, k-NN **%69,7** (20 sınıf, gruplu 5 katlı çapraz doğrulama). Ayrıntılar `models/rapor.txt` dosyasında.

## 4. Kendi ürün fotoğraflarını ekleme

1. Her ürün için ayrı bir klasör aç. Klasör adı Türkçe karakter içerebilir, otomatik düzeltilir.
2. Her ürünün **15-30 fotoğrafını** çek:
   * farklı açılardan (ön, yan, hafif eğik),
   * farklı zeminlerde (masa, tezgah, el içinde),
   * farklı ışıkta (gün ışığı, lamba),
   * ürün kadrajın büyük kısmını kaplasın.
3. Aynı klasörün içine bir `urun_bilgi.csv` dosyası koy:

```csv
klasor,ad,gramaj,kategori,taban_fiyat
ulker_cikolata,Ülker Sütlü Çikolata,80 g,Atıştırmalık,45
eti_karam,Eti Karam Bitter Gofret,50 g,Atıştırmalık,25
```

`taban_fiyat`, temsili market fiyatlarının üretileceği yaklaşık fiyattır (TL).

4. Klasörü zip'le ve şu komutları çalıştır:

```bash
python tools/urun_ekle.py urunlerim.zip --sil sentetik   # yapay örnek ürünleri kaldır, seninkileri ekle
python tools/train.py --sadece-gercek                  # gerçek fotoğraflarla (Grocery + seninkiler) eğit
```

Eğitim sonunda `models/rapor.txt` (doğruluk, sınıf bazlı başarı) ve `models/karisiklik_*.png` (karışıklık matrisi) oluşur. Bunları sunumda kullanabilirsin.

### İsteğe bağlı: Freiburg Groceries veri seti

[Freiburg Groceries Dataset](https://github.com/PhilJd/freiburg_groceries_dataset) 25 kategoride 5000 market ürünü fotoğrafı içerir (çikolata, cips, kahve, makarna...). Bu set marka değil **kategori** içerdiği için ürünler "Çikolata (genel)" gibi genel adlarla eklenir:

```bash
python tools/freiburg_indir.py --adet 60     # 12 kategoriden 60'ar görüntü (indirme birkaç yüz MB olabilir)
python tools/train.py --sadece-gercek
```

Freiburg ürünlerini sonra kaldırmak için: `python tools/urun_ekle.py <zip> --sil freiburg`.

> Not: Freiburg sunucusu (`aisdatasets.informatik.uni-freiburg.de`) bazen yavaştır. Tarayıcıdan indirdiysen: `python tools/freiburg_indir.py --arsiv freiburg_groceries_dataset.tar.gz`

## 5. Olgunluk modunu kendi fotoğraflarına göre ayarlama

Olgunluk modu eğitim gerektirmez, kurallarla çalışır. Eşikler `core/config.py` (maske renk aralıkları) ve `core/ripeness.py` (olgunluk renk sınıfları) dosyalarındadır. Kendi market fotoğraflarında meyveler bulunamıyorsa:

1. "Ara işlem adımlarını göster" kutusunu aç ve **ham maskeye** bak.
2. Meyve maskede yoksa `config.py` içindeki `hue_bands`, `s_min` ve `v_min` değerlerini gevşet.
3. Arka plan da maskeye giriyorsa (kasa, etiket) `config.py` içindeki aralığı daralt ya da ROI ile kırp.
4. "Nesne içi renk tonu histogramı" grafiği, meyvenin gerçek H değerlerini gösterir. Eşikleri buna bakarak seç.

## 6. Klasik ve derin öğrenme karşılaştırması (isteğe bağlı)

```bash
pip install -r requirements-dl.txt        # torch + torchvision, yaklaşık 1 GB
python tools/dl_karsilastir.py --sadece-gercek
```

Bu komut aynı fotoğraflarda el yapımı öznitelikleri (HSV + HOG) ve önceden eğitilmiş MobileNetV3 özniteliklerini aynı k-NN/SVM ile karşılaştırır. Sonuç `models/klasik_vs_derin.txt` dosyasına yazılır.

## 7. Testler

```bash
python -m pytest -q
```

Testler şunları doğrular: kendi Otsu'muz OpenCV ile aynı eşiği buluyor, iteratif eşik algoritması slayttaki 4×4 örnekte T = 109,875 veriyor, k-means'te J her turda azalıyor, sınır çıkarma ve delik doldurma doğru çalışıyor.

## 8. Klasör yapısı

```
goruntu_alisveris/
├── app.py                  Streamlit arayüzü (iki mod)
├── core/
│   ├── config.py           tüm eşikler ve ayarlar
│   ├── preprocessing.py    yeniden örnekleme, medyan, CLAHE, beyaz dengesi, histogram germe
│   ├── segmentation.py     Otsu, iteratif eşik, çift eşikleme, k-means, morfoloji, watershed, kenarlar
│   ├── features.py         ürün kırpma, HSV histogramı, HOG, renk momentleri, veri çoğaltma
│   ├── recognition.py      k-NN / SVM eğitimi, çapraz doğrulama, tahmin
│   ├── lens.py             Google Lens + Google Alışveriş (SerpApi) istemcisi
│   ├── local_search.py     çevrimdışı görsel arama: ORB + RANSAC + renk histogramı
│   ├── ripeness.py         meyve bölütleme ve olgunluk kuralları, en iyi seçim, çizim
│   └── prices.py           temsili fiyat tablosu, filtreleme, sıralama
├── tools/
│   ├── make_samples.py     örnek veri + yapay görüntü üretici
│   ├── urun_ekle.py        kendi fotoğraflarını projeye ekleme
│   ├── grocery_store_ekle.py  Grocery Store Dataset'i içe aktarma
│   ├── freiburg_indir.py   Freiburg Groceries indirme (isteğe bağlı)
│   ├── katalog_fiyat.py    katalog ürünlerine temsili fiyat ekleme
│   ├── train.py            model eğitimi + rapor + karışıklık matrisi
│   └── dl_karsilastir.py   klasik ve derin öğrenme karşılaştırması (isteğe bağlı)
├── data/
│   ├── urunler.csv, fiyatlar.csv
│   ├── train/<urun_id>/    eğitim fotoğrafları (repoda yok, 3. bölümle üretilir)
│   ├── katalog/<urun_id>/  yerel katalog fotoğrafları (Türk markaları)
│   └── ornek_goruntuler/   test görüntüleri
├── models/                 eğitilmiş model ve raporlar
├── docs/                   teknik doküman, soru-cevap
└── tests/                  birim testleri
```

## 9. Bilinen sınırlamalar

* İnternette arama SerpApi'ye bağlıdır: ücretsiz kota ayda 250 arama, internet bağlantısı şart. Lens bazen ürünün tam adını değil benzer ürünleri bulur; bu yüzden bulunan ürün adı arayüzde düzeltilebilir.
* Yerel katalog yalnızca katalogdaki ürünleri tanır. Aynı markanın benzer ambalajları (ör. Şaban nohut ve fasulye) karışabilir.

* Yapay (bilgisayarda çizilmiş) görüntülerle ölçülen doğruluk, gerçek fotoğraflardaki başarıyı göstermez. Sunumda Grocery Store Dataset ve kendi fotoğraflarınla ölçülen sayıları kullan.
* Çok yoğun reyonlarda (200 domates, iç içe muz salkımları) meyveleri tek tek ayırmak klasik yöntemlerle kusursuz olmaz: büyük domatesler bazen ikiye bölünür, muzlarda bölge bazlı analize geçilir. En iyi sonuç birkaç meyvelik yakın çekimde alınır; gerekirse arayüzdeki "İlgi alanı" kaydırıcılarıyla kırp.
* Olgunluk yalnızca kabuk rengine ve şekline dayanır. Sertlik, koku ve karpuzdaki tıklatma sesi görüntüden ölçülemez.
* Avokado kuralları Hass türü içindir. Olgunlaşınca da yeşil kalan türlerde (ör. Fuerte) renk ipucu çalışmaz.
* Market ışığı renkleri kaydırır. Gri-dünya beyaz dengesi kodda hazır (`preprocessing.gray_world_white_balance`) ama tek renkli sahnelerde görüntüyü kaydırdığı için arayüzde kapalıdır.
