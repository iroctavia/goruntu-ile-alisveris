# Anında Görüntü ile Alışveriş: Teknik Doküman

Bu doküman uygulamadaki her görüntü işleme adımını **ne yaptığı**, **neden seçildiği**, **hangi derse dayandığı** ve **hangi parametrelerle çalıştığı** başlıklarıyla anlatır. Kodda her fonksiyonun başında da aynı açıklamalar yer alır (`core/` klasörü).

## İçindekiler
1. [Problem tanımı](#1-problem-tanımı)
2. [Ders eşleştirme tablosu](#2-ders-eşleştirme-tablosu)
3. [Ortak ön işleme hattı](#3-ortak-ön-işleme-hattı)
4. [Mod 1: Ürün tanıma ve fiyat karşılaştırma](#4-mod-1-ürün-tanıma-ve-fiyat-karşılaştırma)
5. [Mod 2: Olgunluk analizi ve en iyi seçim](#5-mod-2-olgunluk-analizi-ve-en-iyi-seçim)
6. [Meyveye özel olgunluk kuralları](#6-meyveye-özel-olgunluk-kuralları)
7. [Değerlendirme yöntemi](#7-değerlendirme-yöntemi)
8. [Klasik yöntem ve derin öğrenme](#8-klasik-yöntem-ve-derin-öğrenme)
9. [Sınırlamalar ve geliştirme fikirleri](#9-sınırlamalar-ve-geliştirme-fikirleri)
10. [Sunum akışı önerisi](#10-sunum-akışı-önerisi)

---

## 1. Problem tanımı

**Senaryo 1:** Arkadaşının evinde bir ürün gördün ve beğendin. Fotoğrafını çekiyorsun (ya da galerideki fotoğrafı yüklüyorsun). Uygulama ürünün ne olduğunu bulup Getir, Migros Sanal Market, Trendyol Go, A101 Kapıda, CarrefourSA ve Şok Market'teki fiyatlarını karşılaştırıyor.

**Senaryo 2:** Marketteyken muz reyonunun ya da karpuz yığınının fotoğrafını çekiyorsun. Uygulama her meyveyi ayrı ayrı buluyor, olgunluk yüzdesini hesaplıyor, "alınabilir mi?" sorusunu cevaplıyor ve en iyi seçimi resim üzerinde işaretliyor.

Bilgisayarlı görü açısından iki farklı problem var:
* Senaryo 1 bir **sınıflandırma** problemi: "Bu görüntü hangi ürüne ait?"
* Senaryo 2 bir **bölütleme ve ölçme** problemi: "Görüntüde kaç meyve var, her biri nerede, her birinin rengi ne söylüyor?"

---

## 2. Ders eşleştirme tablosu

| Adım | Kullanıldığı yer | Ders | Kod |
|---|---|---|---|
| Piksel, matris, BGR/RGB renk sırası | Görüntü okuma | Ders 1 | `preprocessing.load_image` |
| RGB → HSV / Lab renk uzayı dönüşümü | Her iki mod | Ders 1 (renkli görüntü işleme) | `cv2.cvtColor` çağrıları |
| Örnekleme, örtüşme (aliasing), Gauss ile ön yumuşatma | Yeniden boyutlandırma | Ders 2 | `resize_antialias` |
| f(x,y) = i(x,y)·r(x,y) aydınlatma-yansıma modeli | Gri-dünya beyaz dengesi | Ders 2 | `gray_world_white_balance` |
| N4 / N8 komşuluk, bağlantılı bileşen etiketleme | Meyveleri saymak | Ders 2 | `label_components` |
| Noktasal işlem g = a·f + b | Veri çoğaltmada parlaklık/kontrast | Dönüşümler | `features.augment` |
| Histogram, histogram germe, histogram eşitleme | CLAHE, renk histogramı özniteliği | Dönüşümler | `clahe_on_lightness`, `histogram_stretch`, `color_histogram` |
| Lineer uzaysal filtre (Gauss), konvolüsyon | Yumuşatma, Canny ön adımı | Ders 4 | `resize_antialias`, `canny_auto` |
| Lineer olmayan filtre (medyan) | Gürültü giderme | Ders 4 | `denoise` |
| Aşındırma, yayma, açma, kapama | Maske temizleme | Ders 6 | `clean_mask` |
| Sınır çıkarma β(A) = A − (A ⊖ B) | Meyve konturlarını çizme | Ders 6 | `boundary` |
| Global eşikleme, **çift eşikleme** | HSV renk tonu maskesi | Hafta 7 | `hue_double_threshold` |
| **Otsu yöntemi** (sıfırdan yazıldı) | Doygunluk kanalında bölütleme, Canny eşikleri | Hafta 7 | `otsu_threshold` |
| **İteratif eşik algoritması** | Otsu ile karşılaştırma | Hafta 7 | `iterative_threshold` |
| Lokal eşik fikri | CLAHE, watershed tohumları | Hafta 7 | `split_touching` |
| Bölge büyütme | Watershed (tohumdan büyüyen bölgeler) | Hafta 7 | `split_touching` |
| Sobel, Prewitt, Laplacian, LoG, gradyan | Kenar haritaları, HOG | Kenar belirleme | `sobel_magnitude`, `laplacian_of_gaussian`, `hog_features` |
| **K-means** (sıfırdan yazıldı), J amaç fonksiyonu | Renk kümeleme ile bölütleme | Kümeleme | `kmeans_numpy`, `kmeans_segment` |
| Öklid uzaklığı | k-NN sınıflandırıcı | Kümeleme | `recognition.build_models` |
| Köşe noktaları (FAST/Harris), gradyan yönü | ORB anahtar noktaları, yerel katalog araması | Kenar belirleme (gradyan) | `local_search.describe` |
| Histogram karşılaştırma (kesişim) | Yerel aramada renk benzerliği | Dönüşümler (histogram) | `local_search._hist` |
| Geometrik dönüşüm (homografi), RANSAC | Eşleşmeleri doğrulama | Ders 2 (geometrik dönüşümler) + ek konu | `Katalog._inliers` |

---

## 3. Ortak ön işleme hattı

Kod: `core/preprocessing.py` → `preprocess()`

```
Girdi → [1] Gauss + yeniden örnekleme → [2] Medyan filtre → [3] (isteğe bağlı) Gri-dünya beyaz dengesi → [4] CLAHE (L kanalı) → Çıktı
```

### 3.1 Yeniden örnekleme ve örtüşme önleme (Ders 2)
**Ne:** Görüntünün uzun kenarı 800 piksele indirilir.

**Neden:** Telefon fotoğrafları 12 MP ve üzerindedir (ör. 4000×3000). Bu boyutta k-means'in her turu 12 milyon pikselle uğraşır ve yavaşlar. Olgunluk ve ürün tanıma için 800 piksel yeterli ayrıntı sağlar.

**Nasıl:** Ders 2'de gördüğümüz gibi, örnekleme frekansını düşürmeden önce yüksek frekansları atmazsak **örtüşme (aliasing)** olur: karpuz çizgileri ya da ambalaj üzerindeki ince yazılar sahte desenlere (moiré) dönüşür. Bu yüzden önce σ ≈ 0,5/ölçek değerinde bir **Gauss alçak geçiren filtre** uygulanır, ardından `INTER_AREA` (alan ortalaması) ile küçültülür. MATLAB'daki `imresize` bu yumuşatmayı kendiliğinden yapar; biz açıkça yazdık.

**Bellek hesabı (Ders 2: b = M × N × k):** 4000×3000 piksellik 3 kanallı 8 bit görüntü 4000·3000·3·8 bit ≈ 36 MB yer kaplar; 800×600'e inince ≈ 1,4 MB olur.

### 3.2 Medyan filtre (Ders 4)
**Ne:** 5×5 pencerede değerler sıralanır ve ortanca değer seçilir.

**Neden medyan, neden ortalama değil?** Ortalama (kutu) ve Gauss filtreleri **lineerdir** ve kenarları bulanıklaştırır. Medyan **lineer olmayan** bir filtredir: tek bir aşırı değer (tuz-biber gürültüsü, düşük ışıktaki kamera gürültüsü) ortancayı değiştiremez, bu yüzden tamamen yok olur. Basamak biçimindeki kenarlar da korunur. Olgunluk hesabında meyvenin kenarındaki renk geçişini korumak istediğimiz için bu önemli.

### 3.3 Gri-dünya beyaz dengesi (Ders 2), isteğe bağlı
**Model:** Kameraya düşen değer f(x,y) = i(x,y) · r(x,y), yani **aydınlatma × yansıma**. Bizi ilgilendiren r (meyvenin gerçek rengi). Market ışığı sarımsıysa i'nin rengi her pikseli sarıya kaydırır ve yeşil muz olgun görünebilir.

**Gri-dünya varsayımı:** "Sahnenin ortalama rengi gridir." Her kanal (B, G, R), ortalaması üç kanalın genel ortalamasına eşit olacak şekilde ölçeklenir. Böylece i'nin renk etkisi kabaca bölünür.

**Neden varsayılan olarak kapalı?** Reyonun tamamı sarı muzla doluysa sahnenin ortalaması gerçekten sarıdır; algoritma bunu ışık sanar ve görüntüyü maviye kaydırır. Bir yöntemin varsayımının bozulduğu durumu bilmek, sunumda sorulabilecek iyi bir sorudur.

### 3.4 CLAHE: lokal histogram eşitleme (Dönüşümler + Hafta 7)
**Histogram eşitleme:** Dar bir aralığa yığılmış histogramı (düşük kontrast) tüm gri seviyelere yayar. Dönüşüm fonksiyonu birikimli dağılım fonksiyonudur (CDF).

**Neden global değil de CLAHE?** Market fotoğraflarında bir taraf gölgede, bir taraf ışıkta olabilir. Hafta 7'de global eşiklemenin aydınlatma değişince başarısız olduğunu, çözümün **lokal** eşik olduğunu gördük. Aynı mantıkla CLAHE görüntüyü 8×8 bloğa böler ve her bloğu kendi histogramıyla eşitler. "Clip limit = 2" histogram tepelerini kırparak gürültünün aşırı büyütülmesini engeller. Bloklar arasındaki geçiş bilinear interpolasyonla yumuşatılır.

**Neden yalnızca L kanalı?** Görüntü Lab uzayına çevrilir ve CLAHE yalnızca L (aydınlık) kanalına uygulanır. a ve b (renk) kanallarına dokunulmaz; böylece meyvenin rengi, yani olgunluk bilgisi bozulmaz.

**Önemli tasarım kararı:** CLAHE parlaklığı yerel olarak değiştirir. Bu yüzden CLAHE'li görüntü yalnızca **kenar bulma** ve **değen meyveleri ayırma** adımlarında kullanılır. **Renk eşikleme** ve **renk ölçümü** CLAHE'siz görüntüde yapılır. Bu karar gerçek market fotoğraflarıyla yaptığımız testlerden çıktı: CLAHE, domateslerin arasındaki siyah ambalajı da aydınlatıp V ≥ 50 eşiğini geçirdi ve ambalaj "domates" sanıldı. Ayrıca CLAHE'li ölçümde koyu (olgun) bir avokado yapay olarak açılır ve "ham" görünürdü.

### 3.5 Histogram germe (Dönüşümler)
`histogram_stretch` fonksiyonu MATLAB'daki `imadjust` karşılığıdır: [a, b] aralığını doğrusal olarak [0, 255]'e yayar, j = (i − a)·255/(b − a). a ve b uç değerlerden etkilenmemek için %1 ve %99'luk dilimlerden seçilir. Kodda yardımcı fonksiyon olarak var; hattın içinde CLAHE tercih edildi.

---

## 4. Mod 1: Ürün tanıma ve fiyat karşılaştırma

```
Görüntü → Ön işleme → Ürünü kırp → Öznitelik vektörü (587 boyut) → StandardScaler → k-NN / SVM → İlk 3 tahmin
        → Kullanıcı onayı (gerekirse düzeltme) → Fiyat tablosu → Market filtresi + fiyat sıralaması
```

### 4.0 Üç arama yöntemi

Mod 1'de ürünün ne olduğunu bulmak için üç yöntem var. Arayüzde yöntem seçilmez, uygulama kendisi karar verir: SerpApi anahtarı varsa Google Lens; yoksa, hata olursa ya da sonuç çıkmazsa yerel katalog. Sınıflandırıcı arayüzden kaldırıldı; kodu (`core/recognition.py`, `tools/train.py`) ve ölçülen sonuçları ders yöntemlerini göstermek için duruyor.

| Yöntem | Ne zaman? | Hangi ürünleri bulur? | Fiyatlar |
|---|---|---|---|
| 🌐 İnternette görsel arama (Google Lens) | SerpApi anahtarı varsa (varsayılan) | İnternette fotoğrafı olan neredeyse her ürün | Gerçek, anlık (Google Alışveriş) |
| 📁 Yerel katalog | İnternet/anahtar yoksa | Katalogdaki 77 ürün | Temsili |
| 🧠 Sınıflandırıcı (k-NN / SVM) | Ders yöntemlerini göstermek için | Eğitilen 20 sınıf (genel ürün türü) | Temsili |

**Neden sınıflandırıcıdan görsel aramaya geçtik?** Sınıflandırıcı yalnızca eğitimde gördüğü sınıfları tanır; markette binlerce ürün var ve her yeni ürün için fotoğraf toplayıp yeniden eğitmek gerekir. Görsel arama ise "bu fotoğrafa en çok benzeyen fotoğraf hangisi?" sorusunu sorar: yeni ürün eklemek için tek bir fotoğraf yeter, eğitim gerekmez. Bu yaklaşıma **içerik tabanlı görüntü erişimi** (CBIR) denir.

#### 4.0.1 İnternette görsel arama hattı
Kod: `core/lens.py`

```
Fotoğraf → JPEG'e sıkıştır (≤ 480 KB) → SerpApi'ye yükle → Google Lens: görsel olarak benzer sonuçlar
        → Sonuç başlıklarından ürün adı tahmini → Google Alışveriş'te bu adla fiyat araması (Türkiye)
        → Satıcı adlarını market adına eşleştir → Filtre (popüler marketler) + sıralama (ucuz/pahalı)
```

1. **Sıkıştırma:** SerpApi en fazla ~500 KB kabul eder. Görüntü önce en uzun kenarı 1280 piksele **INTER_AREA** ile küçültülür (Ders 2: örtüşmeyi önleyen yeniden örnekleme), JPEG kalitesi 90'dan başlar; dosya hâlâ büyükse boyut %20 ve kalite 5 puan düşürülerek tekrar denenir.
2. **Google Lens** fotoğraftaki nesneye benzeyen web görsellerini döndürür (başlık, satıcı, bağlantı, varsa fiyat).
3. **Ürün adı tahmini:** Lens'in önerdiği arama sorgusu varsa o kullanılır. Yoksa ilk 10 sonuç başlığında **en az iki kez geçen** kelimeler, ilk başlıktaki sırayla birleştirilir ("fiyatı", "Migros", "indirim" gibi gürültü kelimeleri atılır). Kullanıcı bu adı arayüzde düzeltebilir.
4. **Fiyat araması:** Bu adla Google Alışveriş'te Türkiye için arama yapılır. Lens sonuçlarındaki TL fiyatlar da tabloya eklenir; aynı market + aynı fiyat tekrarları atılır.
5. **Market eşleştirme ve filtre:** Satıcı adı ("Migros Sanal Market", "sokmarket.com.tr"...) bilinen market listesine eşlenir. Marketler popülerlik sırasıyla listelenir; "Yalnızca bilinen marketler" kutusu küçük satıcıları gizler. Fiyata göre ucuzdan pahalıya ya da tersi sıralanır.
6. **Önbellek:** Aynı fotoğrafın MD5 özeti anahtar olarak tutulur; aynı fotoğraf tekrar taranınca API'ye gidilmez (ücretsiz kota korunur).

**Görüntü işleme bunun neresinde?** Lens'in kendisi Google'ın derin öğrenme modelidir, bizim yazdığımız bir şey değildir. Projede bu kısım "gerçek ürün" deneyimi için var. Dersteki yöntemlerle aynı işi yapan çevrimdışı karşılığı 4.0.2'deki yerel katalog aramasıdır; ikisini sunumda yan yana gösterip farkı anlatmak iyi olur.

#### 4.0.2 Yerel katalog: ORB + RANSAC ile görsel arama
Kod: `core/local_search.py`

```
Fotoğraf → 640 piksele küçült (Gauss + INTER_AREA) → Gri + CLAHE → ORB anahtar noktaları (1500) + ikili tanımlayıcılar
        → Katalogdaki her fotoğrafla Hamming eşleştirme → Lowe oran testi → RANSAC homografi → tutarlı eşleşme sayısı
        → + HSV renk histogramı kesişimi → Skor → En yüksek skorlu 5 ürün
```

1. **Ön işleme:** Gauss yumuşatma + INTER_AREA küçültme (Ders 2), gri seviye, **CLAHE** (yerel kontrast; parlak market ışığında ambalaj yazıları belirginleşir).
2. **ORB anahtar noktaları:** FAST köşe bulucu ile köşe noktaları bulunur (bir pikselin çevresindeki 16 pikselden yeterince çoğu ondan belirgin açık ya da koyuysa köşedir). Noktalar Harris köşe ölçüsüyle sıralanır, en iyi 1500 tanesi kalır. Her nokta için yön (yoğunluk merkezine göre) hesaplanır; böylece döndürülmüş ürün de eşleşir. Görüntü piramidiyle farklı ölçeklerde aranır; uzaktan çekilmiş ürün de eşleşir.
3. **Tanımlayıcı (BRIEF):** Noktanın çevresinde 256 piksel çifti karşılaştırılır (p1 < p2 ise 1, değilse 0). Sonuç 256 bitlik ikili bir vektördür. İki tanımlayıcının farkı **Hamming uzaklığı** (farklı bit sayısı) ile ölçülür; XOR + bit sayma olduğu için çok hızlıdır.
4. **Lowe oran testi:** Her nokta için katalog fotoğrafındaki en yakın iki eşleşme bulunur. En yakını ikincisinden belirgin şekilde yakın değilse (d1 ≥ 0,75·d2) eşleşme belirsizdir ve atılır. Tekrarlayan desenlerdeki (ör. ambalajdaki aynı harfler) yanlış eşleşmeleri azaltır.
5. **RANSAC homografi:** Düz bir ambalaj yüzeyi iki fotoğraf arasında bir **homografi** (3×3 perspektif dönüşüm) ile birbirine taşınır. RANSAC rastgele 4 eşleşme seçip homografiyi hesaplar, kaç eşleşmenin bu dönüşüme 6 pikselden yakın uyduğunu sayar ve en çok uyanı seçer. Geometrik olarak tutarlı bu eşleşmelere **inlier** denir. Yanlış ürünle rastgele eşleşmeler tutarlı bir dönüşüm oluşturmadığı için inlier sayısı düşük kalır.
6. **Renk benzerliği:** HSV uzayında H×S = 30×8 kutulu histogram çıkarılır ve **histogram kesişimi** Σ min(h1, h2) ile karşılaştırılır (0-1). Doku az olan ürünlerde (düz renkli şişe) yardımcı olur.
7. **Skor = inlier sayısı + 40 × renk benzerliği.** Ürünün birden fazla fotoğrafı varsa en iyi skor kullanılır. **Güven** = (1. skor − 2. skor) / 1. skor × 2, [0, 1] aralığına kırpılır; ilk iki sonuç yakınsa kullanıcıdan seçim istenir.
8. **İndeks:** Katalog fotoğraflarının tanımlayıcıları bir kez hesaplanıp `indeks.pkl` dosyasına kaydedilir; dosyalar değişmedikçe yeniden hesaplanmaz.

**Neden SIFT değil ORB?** SIFT de kullanılabilirdi (OpenCV'de var), ama ORB ikili tanımlayıcı kullandığı için yaklaşık 10 kat hızlı ve telefon görüntülerinde yeterince başarılı. Ayrıca ORB patentsiz olarak tasarlanmıştır.

### 4.1 Ürünü arka plandan ayırma (Kenar belirleme + Ders 6)
Kod: `features.isolate_product`

1. Gri seviyeye çevir, 5×5 Gauss ile yumuşat.
2. **Canny** kenar bulma. Canny'nin aşamaları: Gauss yumuşatma → Sobel ile Gx, Gy → gradyan genliği ve yönü → maksimum olmayanı bastırma (kenarı tek piksele inceltme) → **çift eşik** ve histerezis. Eşikleri elle seçmek yerine **Otsu eşiğinden** türettik: yüksek = T_otsu, düşük = T_otsu/2.
3. **Morfolojik kapama** (15×15 disk): Ambalajın kenarlarındaki kopuklukları birleştirir.
4. **Delik doldurma:** Kapalı konturun içi doldurulur.
5. En büyük kontur seçilir ve sınırlayıcı kutusu ile kırpılır. Kontur görüntünün %5'inden küçük ya da %98'inden büyükse (bulunamadıysa) görüntünün ortasındaki %80'lik alan kullanılır.

**Neden kırpıyoruz?** Arka plan (masa, duvar) renk histogramını kirletir. Aynı çikolata farklı masalarda farklı histogram verir.

### 4.2 Öznitelik çıkarma
Kod: `core/features.py`. Bir sınıflandırıcıya milyonlarca ham piksel vermek yerine ürünü özetleyen sabit uzunlukta bir vektör veriyoruz.

| Öznitelik | Boyut | Neyi yakalar? | Ders |
|---|---|---|---|
| HSV renk histogramı (H:16, S:4, V:4 kutu) | 256 | Ambalaj renkleri | Dönüşümler (histogram), Ders 1 (renk uzayı) |
| Lab renk momentleri (ortalama + std) | 6 | Genel renk tonu ve renk çeşitliliği | Ders 1 |
| HOG (yönlü gradyan histogramı) | 324 | Logo, yazı, şişe/kutu şekli | Kenar belirleme (Sobel gradyanı) |
| Kenar yoğunluğu | 1 | Ambalajın sade ya da kalabalık oluşu | Kenar belirleme |

**Neden HSV histogramı?** RGB'de parlaklık değişince üç kanal birden değişir. HSV'de renk tonu (H) parlaklıktan (V) ayrıdır. H'ye 16 kutu, S ve V'ye 4'er kutu verdik: ambalajı en çok renk tonu ayırt eder; parlaklık ışığa bağlı olduğu için kaba tutuldu. Histogram L1 normalize edilir (toplam = 1), böylece ürünün görüntüdeki büyüklüğünden bağımsız olur.

**HOG nasıl hesaplanır?** Görüntü 128×128'e küçültülür. Her pikselde Sobel ile Gx, Gy bulunur; genlik = √(Gx² + Gy²), yön = atan(Gy/Gx). Görüntü 32×32'lik hücrelere bölünür ve her hücrede yönlerin 9 kutulu histogramı çıkarılır (genlikle ağırlıklı). 2×2 hücrelik bloklar L2 normalize edilir (ışık değişimine dayanıklılık). 3×3 blok × 4 hücre × 9 yön = **324 boyut**.

### 4.3 Veri çoğaltma (data augmentation)
Her fotoğraftan 4 ek örnek üretilir: ayna çevirme, ±15° döndürme ve %90-110 ölçekleme, **noktasal parlaklık/kontrast** değişimi (g = a·f + b, a ∈ [0,75; 1,25], b ∈ [−25, 25]) ve Gauss bulanıklığı. Az fotoğrafla daha sağlam bir model elde etmek için yapılır.

### 4.4 Sınıflandırıcılar
Kod: `core/recognition.py`

**StandardScaler:** Her öznitelik ortalama 0, standart sapma 1 olacak şekilde ölçeklenir. Aksi halde değerleri büyük olan boyutlar (ör. HOG) uzaklık hesabını domine eder ve renk histogramının etkisi kaybolur.

**k-NN (k = 3, uzaklıkla ağırlıklı):** Yeni ürünün vektörüne **Öklid uzaklığı** en küçük olan 3 eğitim örneğine bakılır. Yakın komşunun oyu daha fazla sayılır (1/uzaklık). Eğitim aşaması yoktur, örnekler saklanır ("tembel öğrenme"). Kümeleme dersindeki uzaklık fikrinin denetimli versiyonudur.

**SVM (RBF çekirdek, C = 10):** Sınıflar arasındaki **marjı** (sınıra en yakın örneklere, yani destek vektörlerine olan uzaklık) en büyük yapan sınırı öğrenir. RBF çekirdek K(x, x') = exp(−γ‖x − x'‖²), verileri doğrusal ayrılabilir oldukları yüksek boyutlu bir uzaya örtük olarak taşır. Çok sınıflı durumda "bire karşı bir" yapılır. Güven yüzdesi için çıktı **Platt ölçeklemesiyle** olasılığa kalibre edilir.

**Düşük güven:** En yüksek olasılık %45'in altındaysa kullanıcıdan listeden onay istenir. Sistem yanlış ürünün fiyatını göstermektense "emin değilim" der.

### 4.5 Fiyat karşılaştırma
Kod: `core/prices.py`. Seçilen ürünün satırları `fiyatlar.csv` dosyasından okunur. Kullanıcı marketleri seçer (popülerlik sırasıyla listelenir), fiyata göre artan ya da azalan sıralar, isterse yalnızca stokta olanları görür. En ucuz market, en pahalı fiyat ve olası tasarruf gösterilir.

> **Fiyatlar temsilidir.** Gerçek fiyatlar için marketlerin resmi API'leri gerekir. Projenin konusu görüntü işleme olduğu için bu katman bilerek basit tutuldu.

---

## 5. Mod 2: Olgunluk analizi ve en iyi seçim

```
Görüntü → (isteğe bağlı) İlgi alanı kırpma → Ön işleme → Bölütleme (3 yöntemden biri) → Morfoloji
        → Değen meyveleri ayırma (kenar + mesafe dönüşümü + watershed) → Nesne başına delik doldurma
        → (muz, yoğun reyon) Izgara bölgeleri → Küçük bileşenleri atma
        → Her meyve için: kenarı aşındır → HSV renk oranları + şekil → olgunluk % → alınabilirlik puanı
        → En yüksek puan = EN İYİ SEÇİM → Sınır çıkarma ile çizim
```

**İlgi alanı (ROI):** Market fotoğrafında yan reyondaki ürünler de görünür (domatesin yanında salatalık, muzun yanında portakal). Arayüzdeki kaydırıcılarla fotoğraf kırpılır ve analiz yalnızca istenen reyonla sınırlanır. Bu, en basit ama en etkili "ön bölütleme" adımıdır.

### 5.1 Bölütleme: üç yöntem (karşılaştırmak için)

**a) HSV çift eşikleme (Hafta 7).** Slayttaki `spine.tif` örneğinde `s > 115 & s < 125` ile dar bir gri aralığı seçmiştik. Aynı fikri gri seviye yerine **renk tonu (H)** kanalında uyguluyoruz: T1 ≤ H ≤ T2. Bir meyvenin rengi birden fazla aralıkta olabilir (yeşil ve sarı muz; kırmızı ise H ekseninin iki ucunda: 0-10 ve 165-179). Bu yüzden bantların birleşimi (mantıksal VEYA) alınır. S ≥ s_min ve V ≥ v_min koşulları gri rafı, beyaz etiketi ve siyah gölgeyi dışarıda bırakır.

*OpenCV notu:* 8 bit görüntüde H 0-179 aralığındadır (360°/2). Yani sarı (60°) OpenCV'de H = 30 olarak görünür.

**b) K-means renk kümeleme (Kümeleme dersi).** Slayttaki adımlarla numpy ile sıfırdan yazıldı (`kmeans_numpy`):
1. **Başlangıç: k-means++.** Slaytta "rastgele yerine birbirinden uzak noktaları seçmek" önerilmişti. k-means++ ilk merkezi rastgele seçer; sonrakileri mevcut merkezlere uzaklığın karesiyle orantılı olasılıkla seçer.
2. Her piksel **Öklid uzaklığına** göre en yakın merkeze atanır.
3. Her merkez, atanan piksellerin ortalaması olarak güncellenir.
4. **J = Σ ‖x − c‖²** (küme içi uzaklıklar toplamı) hesaplanır. J'deki göreli değişim %0,1'in altına inince ya da 30 tur dolunca durulur. J'nin turlara göre grafiği arayüzde gösterilir.

*Hangi uzayda?* **Lab uzayının a-b kanalları.** Lab algısal olarak düzgündür: iki renk arasındaki Öklid uzaklığı gözün algıladığı farka yakındır. L (aydınlık) atılınca gölgede ve ışıkta kalan aynı meyve aynı kümeye düşer.

*k = 4 neden?* Tipik bir reyon fotoğrafında arka plan, raf/kasa, meyvenin ana rengi ve ikinci rengi (yeşil uç, leke) vardır. Slaytta söylendiği gibi en iyi yol farklı k değerlerini deneyip işe yarayanı seçmektir; `kmeans_fruit_mask(k=...)` ile değiştirilebilir.

*Hız:* Merkezler rastgele seçilen 6000 piksel ile bulunur, sonra tüm pikseller en yakın merkeze atanır.

*Hangi kümeler meyve?* Her kümenin ortanca H ve S değeri hesaplanır; H meyvenin renk bandına düşen ve yeterince doygun olan kümeler maskeye alınır.

**c) Doygunluk kanalında Otsu (Hafta 7).** Meyveler doygun renklidir, raf ve duvar ise genellikle soluk/gridir. Bu yüzden S kanalının histogramı iki tepelidir ve Otsu bu iki tepe arasındaki çukuru bulur. Arayüzde üç eşik yan yana gösterilir: **kendi Otsu'muz**, **OpenCV Otsu'su** ve **iteratif algoritma**.

**Otsu nasıl çalışır?** 0'dan 255'e kadar her T denenir. Her T için pikseller iki gruba ayrılır ve gruplar arası varyans hesaplanır:

σ²_B(T) = w₀(T) · w₁(T) · [μ₀(T) − μ₁(T)]²

Burada w₀, w₁ grupların ağırlıkları (piksel oranları), μ₀, μ₁ grup ortalamalarıdır. σ²_B'yi en büyük yapan T seçilir. Toplam varyans sabit olduğu için bu, grup içi varyansı en küçük yapmakla aynıdır (slayttaki tanım). Birikimli toplamlar sayesinde 256 deneme tek geçişte yapılır. **Doğrulama:** `tests/test_temel.py`, kendi Otsu'muzun OpenCV ile en fazla 1 seviye farkla aynı eşiği bulduğunu test eder (slayttaki ödev ölçütü: fark 1-2 seviyeyi geçmemeli).

**İteratif algoritma:** T = (min + max)/2 → iki grup → μ₁, μ₂ → T = (μ₁ + μ₂)/2 → değişim < 0,5 olana kadar tekrarla. Test, slayttaki 4×4 örnekte T = 109,875 bulunduğunu doğrular.

### 5.2 Morfolojik temizlik (Ders 6)
Kod: `segmentation.clean_mask`. Yapı elemanı **disk** biçimindedir (meyveler yuvarlak; kare eleman köşeli izler bırakır). Boyutu görüntüye göre ölçeklenir (s = kısa kenar/120).

* **Açma** A ∘ B = (A ⊖ B) ⊕ B: Önce aşındır, sonra yay. Yapı elemanından küçük beyaz lekeler (arka plandaki yeşil etiket, parlama) silinir; büyük nesnelerin şekli korunur.
* **Kapama** A • B = (A ⊕ B) ⊖ B: Önce yay, sonra aşındır. Meyve içindeki küçük siyah boşluklar (kahverengi lekeler, parlama noktaları) kapanır.
* **Delik doldurma:** Görüntünün kenarından **flood-fill** ile arka plan doldurulur; dışarıdan ulaşılamayan siyah bölgeler deliktir ve nesneye eklenir. Bu adım şart, çünkü muzun üzerindeki büyük kahverengi leke ya da karpuzun sarı tarla lekesi maskeye girmezse **ölçülemez**.
  * *Gerçek fotoğraflarda öğrendiğimiz ders:* Yoğun bir domates reyonunda domateslerin arasındaki siyah ambalaj boşlukları da "delik"tir; hepsi doldurulunca reyonun tamamı tek bir beyaz leke oldu. Çözüm iki aşamalı: (1) Bu aşamada yalnızca **küçük** delikler doldurulur (`max_delik_orani`, ör. domateste görüntünün %0,3'ü). (2) Meyveler ayrıldıktan sonra **her nesnenin kendi içindeki** delikler doldurulur (`fill_holes_per_object`). Bir domatesin üzerindeki çürük leke yalnızca o domatesle çevrilidir, doldurulur. İki domates arasındaki boşluk birden fazla nesneyle çevrilidir, doldurulmaz.

**Sıra neden önce açma, sonra kapama?** Önce kapama yapsaydık, arka plandaki küçük gürültüler büyüyüp birbirine bağlanabilirdi.

### 5.3 Birbirine değen meyveleri ayırma
Kod: `segmentation.split_touching`. Reyonda domatesler ve karpuzlar birbirine değer; maske tek bir büyük leke olur.

1. **Kenar yardımı (Kenar belirleme dersi + Ders 6):** Reyonda bütün domatesler aynı renktedir; renk maskesi tek bir büyük leke olur. Ama iki domatesin arasında her zaman bir kenar (gölge çizgisi) vardır. CLAHE'li görüntüde **Canny** ile kenarlar bulunur, 3×3 disk ile **yayılır** (kalınlaştırılır) ve maskeden çıkarılır. Böylece meyveler arasında ince "kanallar" açılır.
2. **Mesafe dönüşümü:** Her ön plan pikseline en yakın arka plan/kanal pikseline olan Öklid uzaklığı yazılır. Her meyvenin merkezi bir "tepe" olur.
3. **Meyve boyutunu kestirme:** Mesafe haritasının yerel tepelerinin **%90'lık dilimi** tipik meyve yarıçapı (r) kabul edilir. Ortanca yerine üst dilim kullanıyoruz, çünkü sap ve yansıma kenarları çok sayıda küçük sahte tepe üretir.
4. **Düzgünleştirme (Ders 4):** Mesafe haritası σ = r/3 olan bir Gauss filtresinden geçirilir; sapın açtığı küçük çukurlar kaybolur, her meyvede tek tepe kalır.
5. **Tohumlar:** Birbirine en az r uzaklıkta olan yerel maksimumlar (`peak_local_max`). Aynı meyvede iki tohum oluşmasını engeller.
6. **Watershed:** Ters mesafe haritası bir topoğrafya gibi düşünülür (meyve merkezleri çukur). Tohumlardan başlayarak "su" yükselir; iki tohumun suyunun karşılaştığı yer sınır olur. Bu, Hafta 7'deki **bölge büyütme** yönteminin tohumlu ve topografik versiyonudur. Su yalnızca maskenin içinde yayılır.
7. **Küçük parçaları atma:** Ortanca nesne alanının 1/4'ünden küçük parçalar (sap, yaprak, yansıma) atılır.

*Neden ters mesafe haritası, neden görüntünün kendisi değil?* Görüntünün gradyanını kullansaydık karpuzun çizgileri sahte sınırlar oluştururdu. Aynı nedenle karpuzda **kenar yardımı kapalıdır** (`kenar_yardimi: False`): kabuk çizgileri güçlü Canny kenarları üretir ve karpuzu dilimlere bölerdi.

*Muzda neden kapalı?* Muz uzun ve kavislidir; mesafe dönüşümünde tek bir tepe yerine bir sırt oluşur ve watershed muzu birden fazla parçaya böler. Bu yüzden muzda yalnızca bağlantılı bileşen etiketleme kullanılır (`split_touching: False`).

### 5.3.1 Yoğun muz reyonu: ızgara bölgeleri
Gerçek market fotoğraflarında muz salkımları o kadar iç içedir ki klasik yöntemlerle tek tek ayrılamaz. Görüntü alanının %25'inden büyük tek bir muz bileşeni bulunursa, bileşenin sınırlayıcı kutusu **3×3 bölgeye** ayrılır ve her bölgenin olgunluğu ayrı ölçülür (`grid_regions`). Sonuç "en uygun bölge" olarak gösterilir ve kullanıcıya bunun bir bölge analizi olduğu söylenir. Bu modda büyük koyu alanlar (salkımlar arası gölge) ezik sayılmaz, ölçümden çıkarılır. Tek meyveye ayıramadığımız durumda yanlış bir "meyve sayısı" vermek yerine bunu açıkça söylemeyi seçtik.

### 5.4 Bağlantılı bileşen etiketleme (Ders 2)
Her ayrık beyaz bölgeye bir numara verilir. **8-komşuluk (N8)** kullanılır: çapraz değen pikseller de aynı nesne sayılır. 4-komşuluk seçilseydi ince bir muz sapı ya da çapraz bir bağlantı nesneyi ikiye bölebilirdi. Görüntü alanının belirli bir oranından küçük bileşenler (muz %0,4, karpuz %2) atılır.

### 5.5 Ölçüm öncesi kenar aşındırma
Her meyvenin maskesi 5×5 disk ile **aşındırılır** (Ders 6) ve renk ölçümü bu iç bölgede yapılır. Kenardaki pikseller meyve ile arka planın karışımıdır; ölçüme katılırlarsa renk oranlarını bozarlar.

### 5.6 Alınabilirlik puanı ve en iyi seçim
Kullanıcı "Ne zaman tüketeceksin?" sorusunu cevaplar: Bugün → hedef %90, 2-3 gün içinde → %70, yaklaşık 1 hafta sonra → %50.

```
alınabilirlik = 100 − 1,2 · |olgunluk − hedef| − 150 · ezik_oranı
aşırı olgunsa  alınabilirlik ≤ 30
```

**Karar:** Olgunluk ≥ hedef − 10 ise "Alınabilir ✓". Daha azsa "Henüz erken (~X gün)"; X = (hedef − olgunluk)/günlük olgunlaşma hızı (muz %12, domates %10, avokado %15 / gün, oda sıcaklığında kaba tahmin). Aşırı olgunsa "Aşırı olgun ✗".

**En iyi seçim:** Alınabilirlik puanı en yüksek olan meyve. Resimde kalın yeşil kontur ve "EN İYİ SEÇİM" etiketiyle gösterilir. Konturlar Ders 6'daki **sınır çıkarma** ile çizilir: β(A) = A − (A ⊖ B). Meyveler kullanıcının reyonda kolayca bulabilmesi için soldan sağa, yukarıdan aşağı numaralandırılır.

**Karpuz istisnası:** Karpuz **klimakterik olmayan** bir meyvedir; hasattan sonra olgunlaşmaz (yalnızca yumuşar). Bu yüzden "bekletirim" seçeneği gösterilmez ve puan doğrudan olgunluk yüzdesidir.

---

## 6. Meyveye özel olgunluk kuralları

Kod: `core/ripeness.py`. Hepsi HSV uzayında, CLAHE'siz ölçüm görüntüsünde, aşındırılmış iç bölgede hesaplanır.

### 6.1 Muz
**Biyolojik temel:** Muz olgunlaştıkça klorofil parçalanır (yeşil → sarı) ve nişasta şekere döner. Son evrede kabukta küçük kahverengi "şeker lekeleri" çıkar; bu, muzun en tatlı halidir. Sektörde 7 evreli renk skalası kullanılır.

| Sınıf | Koşul (OpenCV HSV) |
|---|---|
| Kahverengi | V < 100 **veya** (H < 14 ve S > 40) **veya** H > 160 |
| Yeşil | kahverengi değil ve H ≥ 35 |
| Sarı | geri kalan |

**Olgunluk** = 100 · (0,8 · sarı + 2,0 · kahverengi), en fazla 100. Tamamen sarı muz %80; şeker lekeleri arttıkça %100'e çıkar. Kahverengi oranı > %30 ise **aşırı olgun**.

**Leke mi, ezik mi?** Kahverengi pikseller kendi içinde bağlantılı bileşenlere ayrılır. Muz alanının %4'ünden küçük lekeler şeker lekesidir (olumlu); büyük olanlar ezik/çürük sayılır ve alınabilirlikten düşülür. Aynı renk, **boyutuna göre** farklı anlam taşır.

**Evre (1-7):** yeşil, sarı ve kahverengi oranlarından skalaya eşlenir (ör. yeşil < %3 ve leke yok → Evre 6).

### 6.2 Domates
**Biyolojik temel:** Klorofil azalır, likopen (kırmızı pigment) artar. USDA'nın 6 sınıflı renk skalası kullanılır: Yeşil, Kırılma (Breaker), Dönüşen (Turning), Pembe (Pink), Açık kırmızı (Light red), Kırmızı (Red).

| Sınıf | Koşul |
|---|---|
| Kırmızı | (H ≤ 10 veya H ≥ 165) ve S ≥ 90 |
| Turuncu | 10 < H ≤ 22 |
| Yeşil | 22 < H ≤ 90 |

**Olgunluk** = 100 · (kırmızı + 0,6 · turuncu). Evre, renkli yüzey oranına göre belirlenir (> %90 Kırmızı, > %60 Açık kırmızı, > %30 Pembe, > %10 Dönüşen...). V < 60 olan ve domates alanının %3'ünden büyük koyu lekeler ezik/çürük sayılır; oranları %12'yi geçerse "aşırı olgun".

### 6.3 Avokado (Hass)
**Biyolojik temel:** Hass avokadonun kabuğu olgunlaştıkça parlak yeşilden koyu mor-siyaha döner. Renk tonu değil **koyuluk (V)** belirleyicidir. Bu yüzden maske de yeşil bandın yanında V ≤ 90 olan koyu pikselleri içerir.

**Olgunluk** = 100 · (koyu + 0,5 · orta); koyu: V < 85, orta: 85 ≤ V < 130. **Sınırlama:** Renk tek başına kesin değildir; uygulama sapın altına bakmayı ve hafif bastırma testini önerir. Fuerte gibi yeşil kalan türlerde çalışmaz.

### 6.4 Karpuz
Karpuzda olgunluğu tek bir renk vermez; dört görsel ipucu birleştirilir:

| İpucu | Ölçüm | Ağırlık | Gerekçe |
|---|---|---|---|
| **Tarla lekesi** | Sarı leke (12 ≤ H ≤ 32, S ≥ 60, V ≥ 120) / (sarı + beyaz leke) | 0,45 | Karpuz tarlada olgunlaşırken toprağa değen yeri sarı-kremsi olur. Beyaz ya da soluk leke erken toplandığını gösterir. |
| **Mat kabuk** | 1 − (parlama oranı / %2); parlama: V ≥ 240 ve S < 25 | 0,25 | Ham karpuzun kabuğu parlak, olgun karpuzunki mattır. |
| **Düzgün şekil** | Dışbükeylik (solidity) = alan / dışbükey zarf alanı | 0,15 | Girintili ya da çarpık karpuzlar düzensiz su almış olabilir. |
| **Çizgi kontrastı** | Yeşil bölgede V'nin varyasyon katsayısı (std/ortalama) | 0,15 | Koyu ve açık şeritler arasındaki belirgin fark olgunluk ipucudur. |

Tarla lekesi görünmüyorsa leke puanı 0,5 (nötr) alınır ve kullanıcıya "karpuzu çevirip tekrar çekin" mesajı verilir. Karar: ≥ %65 Alınabilir, %45-65 Belirsiz, < %45 Olgun görünmüyor.

**Dürüst not:** Ağırlıklar ve eşikler halk bilgisi ile ziraat kaynaklarındaki ipuçlarından **sezgisel olarak** seçildi, etiketli veriyle öğrenilmedi. Tıklatma sesi gibi en güçlü ipuçları görüntüyle ölçülemez.

---

## 7. Değerlendirme yöntemi

### 7.1 Ürün tanıma
* **Gruplu tabakalı k-katlı çapraz doğrulama** (`StratifiedGroupKFold`, k ≤ 5).
  * **Tabakalı:** Her katta sınıf oranları korunur.
  * **Gruplu:** Bir fotoğrafın çoğaltılmış kopyaları hep aynı katta tutulur. Aksi halde aynı fotoğrafın döndürülmüş hali eğitimde, orijinali testte olur ve doğruluk yapay olarak yüksek çıkar (**veri sızıntısı**).
* Başarı yalnızca **orijinal fotoğraflar** üzerinden raporlanır; çoğaltılmış kopyalar yalnızca eğitimde kullanılır.
* Çıktılar: doğruluk, sınıf bazlı precision/recall/F1 (`models/rapor.txt`), karışıklık matrisi (`models/karisiklik_*.png`).

### 7.1.1 Veri setleri
| Veri | İçerik | Kullanım | Komut |
|---|---|---|---|
| **Grocery Store Dataset** (Klasson ve ark., WACV 2019) | İsveç marketlerinde telefonla çekilmiş ~5.500 fotoğraf; 20 kaba sınıf seçildi (muz, avokado, domates, elma, süt, yoğurt, meyve suyu...) | Gerçek fotoğraflarla eğitim/değerlendirme + olgunluk modu için gerçek reyon fotoğrafları | `python tools/grocery_store_ekle.py <zip>` |
| **Kendi fotoğraflarımız** | Türk market ürünleri (çikolata, gofret...) | Asıl hedef sınıflar | `python tools/urun_ekle.py <zip>` |
| Freiburg Groceries (isteğe bağlı) | 25 kategori, 5.000 paketli ürün | Ek paketli ürün kategorileri | `python tools/freiburg_indir.py` |
| Yapay görüntüler | Bilgisayarda çizilmiş ambalaj ve meyveler | Yalnızca kodun çalıştığını göstermek için | `python tools/make_samples.py` |

### 7.1.2 Sonuçlar: Grocery Store Dataset, 20 sınıf
1.541 fotoğraf (sınıf başına en fazla 150), veri çoğaltma ile 7.705 eğitim örneği, gruplu 5 katlı çapraz doğrulama:

| Model | Doğruluk |
|---|---|
| k-NN (k = 3) | **%69,7** |
| SVM (RBF) | **%70,0** |
| Rastgele tahmin (karşılaştırma için) | %5 |

* **En başarılı:** süt (%97 isabet), yoğurt (%96), meyve suyu (%94), muz (%91). Paketli ürünlerde ambalaj yazısı ve deseni HOG'a güçlü kenar bilgisi verir.
* **En çok karışanlar:** armut → elma, biber → domates, elma → domates, soğan → patates, nar → domates. Benzer renk ve benzer yuvarlak şekil; renk histogramı ile HOG bunları ayırmakta zorlanır.
* **Yorum:** Türk paketli ürünlerinin (çikolata, gofret) ambalajları da yazılı ve desenli olduğu için benzer şekilde yüksek başarı bekliyoruz; kendi fotoğraflarımızla tekrar ölçülecek.
* Eğitim süresi: 1.541 fotoğraf için normal bir dizüstü bilgisayarda birkaç dakika (öznitelik çıkarma + çapraz doğrulama).

### 7.1.3 Sonuçlar: Yerel katalog araması (ŞOK market fotoğrafları)

77 ürün, 106 fotoğraf (raf fotoğrafları). Birden fazla fotoğrafı olan ürünlerin her fotoğrafı sırayla sorgu yapıldı ve kendisi katalogdan çıkarıldı (birini-dışarıda-bırak). 51 sorgu:

| Ölçüt | Sonuç |
|---|---|
| İlk sonuç doğru | **%86** (44/51) |
| İlk 3 içinde doğru | %86 |
| Sorgu süresi | ~0,57 sn |
| İndeks oluşturma | ~2,8 sn (bir kez) |

Hatalar: aynı markanın neredeyse aynı ambalajları (Şaban nohut → Şaban fasulye), az desenli ya da çok farklı açıdan çekilmiş ürünler (Ülker Çubuk Kraker, Halley, Filiz makarna). Aynı veri üzerinde 20 sınıflı sınıflandırıcıdan çok daha iyi bir sonuç almamızın sebebi: sınıflandırıcı "ürün türü" öğrenmeye çalışırken ORB ambalajın kendisine ait (logo, yazı) noktaları eşleştiriyor.

### 7.2 Olgunluk
Bu modül kural tabanlı olduğu için eğitim/test ayrımı yoktur. Grocery Store Dataset'teki gerçek muz, avokado ve domates reyonu fotoğraflarıyla nitel test yapıldı; bu testler 5.2 ve 5.3'teki iyileştirmeleri (CLAHE'siz renk eşikleme, nesne başına delik doldurma, kenar destekli ayırma, muz için ızgara) doğurdu. Önerilen nicel değerlendirme:
1. Her meyveden 20-30 fotoğraf çek ve her meyve için kendi kararını not et (ör. "olgun / ham / aşırı olgun", muz için 1-7 evre).
2. Uygulamanın kararıyla karşılaştırıp bir karışıklık matrisi çıkar.
3. Üç bölütleme yönteminin kaç meyveyi doğru bulduğunu (sayım doğruluğu) karşılaştır.

### 7.3 Birim testleri (`tests/test_temel.py`)
Otsu = OpenCV (±1), iteratif eşik = 109,875 (slayt örneği), k-means'te J her turda azalıyor, sınır çıkarma ve delik doldurma doğru çalışıyor.

---

## 8. Klasik yöntem ve derin öğrenme

| | Klasik (bu proje) | Derin öğrenme (MobileNet / YOLO) |
|---|---|---|
| Öznitelik | İnsan tasarlar (HSV, HOG) | Ağ öğrenir |
| Gereken veri | Sınıf başına 15-30 fotoğraf yeter | Sıfırdan eğitimde binlerce; transfer öğrenmede yüzlerce |
| Açıklanabilirlik | Her adım gösterilebilir | "Kara kutu" |
| Hız (CPU) | ~10 ms/görüntü öznitelik | MobileNetV3-Small ~20-50 ms, YOLO daha fazla |
| Benzer ambalajlar | Zorlanır (aynı renk, farklı marka) | Daha başarılı |
| Karmaşık arka plan | Zorlanır | Daha dayanıklı |

Ders 1'deki ayrımla: klasik yöntemde **insan → filtre → sonuç**, derin öğrenmede **veri → ağ → sonuç**. `tools/dl_karsilastir.py` aynı fotoğraflarda iki yaklaşımı aynı sınıflandırıcıyla karşılaştırır. Derin öğrenme tarafı isteğe bağlıdır ve `torch` kurulumu gerektirir.

**YOLO ne zaman gerekir?** Tek görüntüde birden çok farklı ürünü (ör. buzdolabı rafı) kutularıyla bulmak istersek. Olgunluk modunda bunu klasik bölütleme ile yaptık; çünkü meyveler renk bakımından arka plandan ayrışıyor ve ölçüm de zaten renge dayanıyor.

---

## 9. Sınırlamalar ve geliştirme fikirleri

**Sınırlamalar**
* Fiyatlar temsilidir.
* Benzer renkli farklı ürünler (ör. aynı markanın iki çikolatası) karışabilir.
* Yoğun gölge, renkli market ışığı ve yansıma yapan ambalajlar başarıyı düşürür.
* Olgunlukta yalnızca görsel ipuçları kullanılır.
* Meyve türünü kullanıcı seçer; otomatik algılanmaz.

**Geliştirme fikirleri**
* Barkod okuma (pyzbar) ile ürün tanımayı kesinleştirme.
* OCR ile ambalajdaki marka/gramaj yazısını okuma.
* ORB/SIFT anahtar nokta eşleştirmesi ile aynı renkli ürünleri ayırma.
* Meyve türünü otomatik tanıma (renk + şekil özniteliğiyle k-NN).
* Bulanık c-ortalamalar (Kümeleme dersindeki FCM): Kenar piksellerinin iki kümeye kısmi üyeliği olduğu için meyve sınırlarında daha yumuşak bölütleme sağlar.
* Etiketli olgunluk verisiyle kural ağırlıklarını öğrenme (ör. lojistik regresyon).

---

## 10. Sunum akışı önerisi

1. **Problem (1 dk):** İki senaryo, gerçek hayattan örnek.
2. **Canlı demo, Mod 1 (2 dk):** Galeriden bir ürün yükle → tanıma sonucu → marketleri filtrele → sıralamayı değiştir.
3. **Arka planda ne oldu? (3 dk):** "Ara işlem adımları"nı aç: ön işleme → Canny/Sobel/LoG → kırpma → renk histogramı. k-NN ile SVM'i değiştirip sonucu göster. Karışıklık matrisini göster.
4. **Canlı demo, Mod 2 (2 dk):** Muz reyonu → olgunluk yüzdeleri → en iyi seçim. "Ne zaman tüketeceksin?" seçimini değiştirince en iyi seçimin değiştiğini göster.
5. **Arka planda ne oldu? (4 dk):** Ham maske → açma → kapama → delik doldurma → etiketler. Bölütleme yöntemini değiştir: K-means kümeleri ve J grafiği; Otsu'da üç eşik (kendi Otsu'muz, OpenCV, iteratif) yan yana.
6. **Karpuz (1 dk):** Dört ipucu ve "karpuz neden bekletilmez?".
7. **Sınırlamalar ve dürüstlük (1 dk):** Sahte fiyatlar, renge dayalı olgunluk, ışık etkisi.
8. **Sorular.**
