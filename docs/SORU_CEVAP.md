# Sunumda Sorulabilecek Sorular ve Cevapları

Cevaplar kısa tutuldu; ayrıntılar [TEKNIK_DOKUMAN.md](TEKNIK_DOKUMAN.md) dosyasında. Parantez içindeki ders adı, konunun hangi derste geçtiğini gösterir.

---

## A. Genel tasarım

**1. Neden derin öğrenme yerine klasik yöntemler kullandınız?**
Dersin konusu klasik görüntü işleme; her adımı gösterip açıklayabilmek istedik. Klasik yöntemler az veriyle (sınıf başına 15-30 fotoğraf) çalışır, CPU'da hızlıdır ve kara kutu değildir. Karşılaştırma için `tools/dl_karsilastir.py` ile MobileNetV3 özniteliklerini de denedik. Derin öğrenmenin benzer ambalajlarda ve karmaşık arka planda daha başarılı olacağını bekliyoruz.

**2. Bu iki mod birbirinden ne kadar farklı?**
Mod 1 bir **sınıflandırma** problemi ("bu hangi ürün?"), Mod 2 ise bir **bölütleme + ölçme** problemi ("kaç meyve var, her biri ne kadar olgun?"). Ön işleme ortak; sonrası farklı.

**3. Fiyatlar gerçek mi?**
Hayır, temsili. Market sitelerinden otomatik veri çekmek kullanım koşullarına aykırı olabilir ve siteler değiştikçe bozulur. Projenin konusu görüntü işleme olduğu için fiyat katmanını basit bir CSV tablosu olarak tuttuk. Gerçek üründe bu katmanın yerini resmi API'ler alır.

**4. Görüntü işleme hattınızın adımlarını sırayla söyler misiniz?**
Görüntü alma → ön işleme (yeniden örnekleme, medyan, CLAHE) → bölütleme (eşikleme / kümeleme) → morfolojik son işlem → nesne etiketleme → öznitelik çıkarma → karar (sınıflandırma ya da kural). Bu, Ders 1'deki görüntü işleme hattının adımlarıyla aynıdır.

---

## B. Ön işleme

**5. Görüntüyü neden küçültüyorsunuz? Bilgi kaybı olmuyor mu?**
12 MP'lik bir fotoğrafla k-means çok yavaş çalışır. 800 piksel, meyve rengi ve ambalaj deseni için yeterli. Küçültmeden önce Gauss filtresi uyguluyoruz; böylece kaybolan bilgi yalnızca zaten kullanmadığımız çok ince ayrıntı oluyor ve **örtüşme** (aliasing) oluşmuyor (Ders 2).

**6. Örtüşme (aliasing) nedir? Sizin projede nerede görülürdü?**
Sinyali, içindeki en yüksek frekansın iki katından daha düşük bir hızla örneklersek (Nyquist koşulu sağlanmazsa) yüksek frekanslar sahte düşük frekanslı desenler gibi görünür. Karpuz çizgileri ve ambalaj yazıları küçültülünce moiré desenleri oluşturabilirdi. Çözüm: küçültmeden önce alçak geçiren (Gauss) filtre (Ders 2).

**7. Neden medyan filtre? Gauss olmaz mıydı?**
Gauss lineer bir filtredir ve kenarları yumuşatır. Medyan lineer olmayan bir filtredir: tek piksellik aşırı değerleri (tuz-biber, düşük ışık gürültüsü) tamamen yok eder ve kenarları korur (Ders 4). Meyvenin kenarındaki renk geçişini korumak istediğimiz için medyanı seçtik.

**8. Medyan filtre nasıl çalışır? Bir örnek verir misiniz?**
3×3 pencerede değerler {10, 12, 11, 255, 13, 12, 11, 10, 12} olsun. Sıralayınca {10, 10, 11, 11, **12**, 12, 12, 13, 255} olur; ortanca 12'dir. 255 değerindeki gürültü tamamen yok olur. Ortalama filtre ise (10+12+...+255)/9 ≈ 38 verirdi ve gürültü çevreye yayılırdı.

**9. CLAHE nedir? Histogram eşitlemeden farkı ne?**
Histogram eşitleme, dar bir aralığa yığılmış histogramı tüm aralığa yayarak kontrastı artırır (Dönüşümler). Global eşitleme tüm görüntü için tek bir dönüşüm kullanır. CLAHE görüntüyü 8×8 bloğa böler ve her bloğu kendi histogramıyla eşitler (lokal); "clip limit" ile histogram tepelerini kırparak gürültünün büyümesini engeller. Market fotoğraflarında bir taraf gölgede kalabildiği için lokal yöntem daha uygun. Bu, Hafta 7'deki global ve lokal eşikleme ayrımının kontrast versiyonudur.

**10. CLAHE'yi neden RGB'ye değil de Lab'ın L kanalına uyguladınız?**
RGB'nin üç kanalına ayrı ayrı uygularsak kanalların oranı değişir ve **renk tonu bozulur**. Muzun sarısı yeşile kayabilir. Lab'da L yalnızca aydınlığı taşır; a ve b'ye dokunmayınca renk korunur.

**11. Peki CLAHE olgunluk ölçümünü bozmuyor mu?**
Bozardı, bu yüzden ölçümü CLAHE'siz görüntüde yapıyoruz. CLAHE yalnızca **bölütleme** için kullanılıyor. Aksi halde koyu (olgun) bir avokado yapay olarak açılır ve ham görünürdü.

**12. Beyaz dengesi neden varsayılan olarak kapalı?**
Gri-dünya yöntemi "sahnenin ortalaması gridir" varsayımına dayanır (Ders 2: f = i · r modelinde i'nin rengini bölmeye çalışır). Reyonun tamamı sarı muzla doluysa ortalama gerçekten sarıdır; algoritma bunu ışık sanar ve görüntüyü maviye kaydırır. Kullanıcı sarı market ışığında açabilir.

**13. f(x,y) = i(x,y) · r(x,y) ne demek?**
Kameraya gelen parlaklık, sahneye düşen ışık (aydınlatma, i) ile nesnenin o ışığı ne kadar yansıttığının (yansıma, r) çarpımıdır. Meyvenin gerçek rengi r'dedir; i'yi (ışığı) ayıklamak isteriz (Ders 2).

---

## C. Renk uzayları

**14. Neden RGB değil de HSV?**
RGB'de parlaklık değişince R, G ve B birlikte değişir; "sarı" tek bir aralıkla tanımlanamaz. HSV'de renk tonu (H), doygunluk (S) ve parlaklık (V) ayrıdır. Gölgedeki ve ışıktaki muzun H değeri hemen hemen aynıdır, yalnızca V değişir. Bu yüzden eşikleme H üzerinde kolaylaşır.

**15. OpenCV'de H neden 0-179?**
8 bitlik bir kanal en fazla 255 tutabilir; 360 dereceyi sığdırmak için OpenCV açıyı 2'ye böler. Sarı (60°) OpenCV'de H = 30 olur.

**16. Kırmızı için neden iki aralık kullanıyorsunuz?**
Renk tonu dairesel bir eksendir: kırmızı hem 0°'nin hemen üstünde hem 360°'nin hemen altındadır. OpenCV'de 0-10 ve 165-179. İkisinin birleşimini (VEYA) alıyoruz.

**17. K-means'i neden Lab uzayında yaptınız?**
Lab **algısal olarak düzgündür**: iki renk arasındaki Öklid uzaklığı, insan gözünün algıladığı farka yakındır. K-means Öklid uzaklığı kullandığı için doğal eşleşme budur. Ayrıca L'yi atıp yalnızca a-b kullandığımızda gölgedeki ve ışıktaki aynı meyve aynı kümeye düşer.

---

## D. Bölütleme ve eşikleme

**18. Segmentasyon nedir, neden bu kadar önemli?**
Görüntüyü anlamlı bölgelere ayırmaktır: "burası meyve, burası arka plan". Bir nesneyi saymak, ölçmek ya da tanımak için önce onu arka plandan ayırmamız gerekir (Hafta 7). Olgunluk ölçümü tamamen buna dayanıyor: yanlış bölütlenmiş bir maske, arka planın rengini de ölçer.

**19. Bölütlemenin 5 kuralı sizin projede sağlanıyor mu?**
Etiket görüntüsünde her piksel tam olarak bir bölgeye (bir meyve ya da arka plan) aittir: 1. kural (tamlık) ve 3. kural (örtüşmeme) sağlanır. Her meyve, renk koşulunu sağlayan piksellerden oluşur: 2. ve 4. kural. Watershed, değen iki meyveyi farklı bölgelere ayırır: 5. kural. Bilerek esnettiğimiz yer: delik doldurma ile lekeleri meyveye katıyoruz, yani bölge rengi tam homojen değil. Çünkü amacımız lekeyi de ölçmek.

**20. Çift eşikleme ne demek, siz nerede kullandınız?**
Tek eşik pikselleri ikiye ayırır (f > T). Çift eşik yalnızca bir aralığı seçer: T1 < f < T2 (Hafta 7, spine.tif örneği). Biz bunu H kanalında yapıyoruz: örneğin muz için 12 ≤ H ≤ 45 (sarı) ve 35 ≤ H ≤ 85 (yeşil).

**21. Otsu yöntemini anlatır mısınız?**
0'dan 255'e kadar her T denenir. Her T için iki grubun ağırlıkları (w₀, w₁) ve ortalamaları (μ₀, μ₁) hesaplanır. Gruplar arası varyans σ²_B = w₀·w₁·(μ₀ − μ₁)² en büyük olan T seçilir. Toplam varyans sabit olduğu için bu, grup içi varyansı en küçük yapmakla aynıdır: gruplar kendi içinde benzer, birbirinden farklı olur.

**22. Otsu'yu kendiniz mi yazdınız? Doğru çalıştığını nasıl biliyorsunuz?**
Evet, `segmentation.otsu_threshold` fonksiyonu; slayttaki ödevle aynı imzaya sahip. Birikimli toplamlar (`cumsum`) sayesinde 256 deneme tek geçişte yapılır. Test, OpenCV'nin Otsu'su ile en fazla 1 gri seviye fark olduğunu doğrular (slayttaki ölçüt 1-2 seviyeydi). Arayüzde de iki değer yan yana gösteriliyor.

**23. Otsu ne zaman başarısız olur?**
Histogram iki belirgin tepe vermediğinde: nesne çok küçükse (histogramda görünmez), iki tepe iç içe geçmişse ya da aydınlatma görüntü boyunca değişiyorsa. Bu durumda lokal eşikleme ya da başka bir yöntem (bizde HSV veya k-means) gerekir.

**24. İteratif eşik algoritması ile Otsu aynı sonucu verir mi?**
Genellikle yakın sonuç verir ama aynı değildir. İteratif yöntem iki grup ortalamasının orta noktasına yakınsar; Otsu grup ağırlıklarını da hesaba katar. Gruplar çok farklı büyüklükteyse sonuçlar ayrışır. Arayüzde üçü yan yana: kendi Otsu'muz, OpenCV ve iteratif. Test, slayttaki 4×4 örnekte iteratif yöntemin T = 109,875 bulduğunu doğrular.

**25. Neden doygunluk (S) kanalında Otsu?**
Meyveler doygun renklidir; raf, duvar ve etiketler ise gri/soluktur. S histogramı bu yüzden iki tepelidir ve Otsu'ya uygundur. Parlaklık (V) kanalı ise gölgeden etkilendiği için uygun değildir.

**26. Üç bölütleme yönteminden hangisi en iyi?**
Duruma göre değişir; hepsini aynı fotoğrafta deneyip karşılaştırabiliyoruz. HSV en hızlısı ama eşiklerin elle ayarlanması gerekir. K-means eşik istemez ama k seçimine ve başlangıca duyarlıdır. Otsu da eşik istemez ama arka plan renkliyse (ör. turuncu kasa) başarısız olur.

---

## E. K-means

**27. K-means'in adımlarını anlatır mısınız?**
(1) k merkez seç (biz k-means++ kullandık). (2) Her pikseli Öklid uzaklığına göre en yakın merkeze ata. (3) Her merkezi, kendisine atanan piksellerin ortalaması yap. (4) J = Σ‖x − c‖² değişmeyi bırakana ya da en fazla tur sayısına ulaşana kadar 2-3'ü tekrarla.

**28. k'yı nasıl seçtiniz?**
Slaytta söylendiği gibi farklı k değerlerini deneyip işe yarayanı seçtik. Tipik bir reyonda arka plan, raf/kasa, meyvenin ana rengi ve ikinci rengi (yeşil uç, leke) vardır: k = 4. Kodda değiştirilebilir. Daha sistematik bir yol "dirsek yöntemi" olur: J'yi k'ya göre çizip kırılma noktasını bulmak.

**29. Başlangıç merkezleri sonucu etkiler mi?**
Evet, slaytta da vurgulanıyor: farklı başlangıçlar farklı kümelemelere yol açabilir. Bu yüzden **k-means++** kullandık: ilk merkez rastgele seçilir, sonrakiler mevcut merkezlere uzaklığın karesiyle orantılı olasılıkla seçilir. Böylece merkezler birbirinden uzak başlar. Tekrarlanabilirlik için rastgele sayı tohumunu sabitledik.

**30. J grafiği neden azalıyor? Hiç artabilir mi?**
Her iki adım da J'yi artıramaz: atama adımı her noktayı en yakın merkeze verir; güncelleme adımında ortalama, karesel uzaklıklar toplamını en küçük yapan noktadır. Bu yüzden J monoton azalır (testimiz de bunu doğruluyor). Ancak bulunan sonuç global değil **yerel** minimum olabilir.

**31. Neden tüm pikseller yerine 6000 piksel ile merkez buluyorsunuz?**
Hız için. 480.000 piksel × 4 merkez × 30 tur yerine 6000 piksel yeterli bir renk dağılımı örneği verir. Merkezler bulunduktan sonra tüm pikseller bir kez en yakın merkeze atanır.

**32. Fuzzy C-Means'i neden kullanmadınız?**
FCM'de her piksel her kümeye 0-1 arası bir üyelik derecesiyle aittir; meyve kenarlarındaki karışık pikseller için daha doğal olurdu. Ancak hesap yükü daha fazladır ve bizim kararımız zaten "bu piksel meyve mi değil mi" biçiminde ikili. Geliştirme fikri olarak not ettik.

---

## F. Morfoloji

**33. Açma ile kapama arasındaki fark nedir?**
Açma (aşındır → yay) yapı elemanından küçük **beyaz** lekeleri siler, büyük nesnelerin şeklini korur. Kapama (yay → aşındır) nesne içindeki küçük **siyah** boşlukları kapatır (Ders 6).

**34. Neden önce açma, sonra kapama?**
Önce kapama yapsaydık arka plandaki küçük gürültüler büyüyüp birbirine bağlanır ve sonradan silinemeyecek kadar büyüyebilirdi. Önce gürültüyü siliyoruz, sonra meyvenin içini dolduruyoruz.

**35. Yapı elemanının şeklini ve boyutunu nasıl seçtiniz?**
Disk (elips) seçtik çünkü meyveler yuvarlak; kare eleman köşeli izler bırakır. Boyut görüntü boyutuna göre ölçekleniyor (kısa kenar/120): 800 piksellik görüntüde açma için yaklaşık 13, kapama için 25 piksel. Çok küçük olursa gürültü kalır, çok büyük olursa ince muzlar silinir.

**36. Delik doldurmayı nasıl yaptınız, neden gerekli?**
Görüntünün kenarından arka planı flood-fill ile dolduruyoruz. Dışarıdan ulaşılamayan siyah bölgeler deliktir; bunları maskeye ekliyoruz. Gerekli, çünkü muzun üzerindeki büyük kahverengi leke ya da karpuzun sarı tarla lekesi renk eşiğinden geçmez ve maske dışında kalır. O zaman ölçemezdik; oysa olgunluk bilgisinin önemli kısmı tam da bu lekelerde.

**37. Sınır çıkarmayı nerede kullandınız?**
Sonuç görüntüsündeki konturları β(A) = A − (A ⊖ B) ile çiziyoruz: maskeden aşındırılmış halini çıkarınca geriye yalnızca kenar kalır (Ders 6). En iyi seçim daha büyük bir yapı elemanıyla çizildiği için kalın görünüyor.

**38. Ölçümden önce maskeyi neden aşındırıyorsunuz?**
Kenar pikselleri meyve ile arka planın karışımıdır (kısmi hacim etkisi). Ölçüme katılırsa renk oranları bozulur. 5×5 disk ile aşındırıp yalnızca iç bölgeyi ölçüyoruz.

---

## G. Nesne ayırma ve etiketleme

**39. 4-komşuluk mu, 8-komşuluk mu? Neden?**
8-komşuluk (Ders 2: N8). Çapraz değen pikseller de aynı nesneye ait sayılır. 4-komşulukta ince bir muz ucu ya da çapraz bir bağlantı nesneyi ikiye bölebilirdi.

**40. Birbirine değen meyveleri nasıl ayırdınız?**
Mesafe dönüşümü + watershed. Her ön plan pikseline en yakın arka plana uzaklığı yazınca her meyvenin merkezi bir tepe olur. Tepeler tohum olur. Watershed tohumlardan bölge büyütür; iki bölgenin karşılaştığı yer sınırdır. Bu, Hafta 7'deki bölge büyütme fikrinin tohumlu versiyonudur.

**41. Watershed'e neden görüntünün kendisini değil, mesafe haritasını verdiniz?**
Görüntünün gradyanını kullansaydık karpuz çizgileri ve parlamalar sahte sınırlar oluştururdu (aşırı bölütleme). Mesafe haritası yalnızca şekle bakar.

**42. Muzda watershed neden kapalı?**
Muz uzun ve kavislidir; mesafe dönüşümünde tek bir tepe yerine bir sırt oluşur ve watershed muzu birkaç parçaya böler. Muzda yalnızca bağlantılı bileşen etiketleme kullanıyoruz. Bunun bedeli: üst üste binmiş muz salkımı tek nesne sayılabilir. Bu durumda salkımın ortalama olgunluğu verilir, ki bu da salkım halinde satılan muz için anlamlı.

**43. Küçük nesneleri nasıl atıyorsunuz?**
Görüntü alanının belirli bir oranından küçük bileşenler atılır (muz %0,4, domates %0,3, karpuz %2). Oran kullanıyoruz çünkü sabit piksel sayısı görüntü çözünürlüğüne bağlı olurdu.

---

## H. Kenar bulma

**44. Sobel nasıl çalışır?**
Gx = [−1 0 1; −2 0 2; −1 0 1] ve Gy (devriği) maskeleriyle konvolüsyon yapılır; gradyan genliği |∇f| = √(Gx² + Gy²). Ortadaki 2 katsayısı merkeze daha fazla ağırlık vererek gürültüyü biraz bastırır. Prewitt'te bu katsayı 1'dir.

**45. Laplacian ile Sobel'in farkı nedir?**
Sobel birinci türevdir: kalın kenarlar verir ve yöne duyarlıdır. Laplacian ikinci türevdir: yönden bağımsızdır, ince ayrıntıya ve gürültüye çok duyarlıdır, kenarda sıfır geçişi verir. Maske katsayılarının toplamı 0'dır, bu yüzden düz bölgede çıktı 0 olur (Hafta 7).

**46. LoG neden gerekli?**
Laplacian gürültüye çok duyarlı olduğu için önce Gauss ile yumuşatıp sonra Laplacian alıyoruz (Marr-Hildreth). Gauss'un σ değeri hangi ölçekteki kenarların bulunacağını belirler.

**47. Canny'nin eşiklerini nasıl seçtiniz?**
Otsu eşiğinden türettik: yüksek eşik = T_otsu, düşük eşik = T_otsu/2. Güçlü kenarlar (yüksek eşiğin üstü) kesin kabul edilir; zayıf kenarlar (iki eşik arası) yalnızca güçlü bir kenara bağlıysa kabul edilir (histerezis). Böylece eşikler her görüntüye göre otomatik ayarlanır.

---

## I. Ürün tanıma

**48. Öznitelik vektörünüzde neler var?**
HSV renk histogramı (256), Lab renk momentleri (6), HOG (324) ve kenar yoğunluğu (1): toplam 587 boyut. Renk "hangi renkler, ne oranda", HOG "logo, yazı ve şekil" bilgisini taşır.

**49. HOG nedir?**
Yönlü Gradyan Histogramı. Görüntü hücrelere bölünür; her hücrede Sobel gradyanlarının **yönleri**, genlikle ağırlıklı bir histograma toplanır. Bloklar normalize edilerek ışığa karşı dayanıklı hale getirilir. Şekli ve dokuyu renkten bağımsız olarak özetler.

**50. Renk histogramı uzamsal bilgiyi kaybetmiyor mu?**
Evet, histogram "nerede" bilgisini atar; yalnızca "ne kadar" bilgisini tutar. Bu hem avantaj (ürün döndürülse de histogram aynı kalır) hem dezavantajdır (aynı renkler farklı düzende olsa ayırt edilemez). HOG'u bu yüzden ekledik: uzamsal yapı bilgisi onda.

**51. Neden StandardScaler kullandınız?**
k-NN ve RBF-SVM uzaklık tabanlıdır. Değerleri büyük olan öznitelikler uzaklığı domine eder. Standartlaştırma (ortalama 0, std 1) her özniteliğe eşit söz hakkı verir.

**52. k-NN ile SVM'in farkı nedir?**
k-NN eğitimde hiçbir şey öğrenmez, örnekleri saklar ve yeni örneğe en yakın k komşunun oyuyla karar verir. Basit ve sezgiseldir; ama tüm örneklerle uzaklık hesapladığı için yavaştır ve gürültülü örneklere duyarlıdır. SVM sınıfları en geniş marjla ayıran sınırı öğrenir; daha iyi genelleme yapar ama parametre (C, γ) seçimi gerektirir.

**53. k = 3 neden?**
Tek sayı olduğu için iki sınıf arasında eşitlik riski azalır. k = 1 gürültüye çok duyarlı olur; az veriyle çok büyük k ise başka sınıfların örneklerini de oya katar. Uzaklıkla ağırlıklandırma ile yakın komşunun sözü daha çok geçer.

**54. Güven yüzdesi nereden geliyor?**
k-NN'de komşuların ağırlıklı oy oranından. SVM'de karar fonksiyonunun çıktısı **Platt ölçeklemesi** (sigmoid ile kalibrasyon) ile olasılığa çevrilir. %45'in altında "emin değilim" diyip kullanıcıdan onay istiyoruz.

**55. Doğruluğu nasıl ölçtünüz? Veri sızıntısı var mı?**
Gruplu, tabakalı 5 katlı çapraz doğrulama. Veri çoğaltma ile üretilen kopyalar orijinal fotoğrafla aynı grupta tutulur. Böylece aynı fotoğrafın döndürülmüş hali eğitimde, orijinali testte olamaz. Bunu yapmasaydık doğruluk yapay olarak yüksek çıkardı.

**56. Karışıklık matrisinde en çok hangi ürünler karıştı, neden?**
Grocery Store Dataset ile (20 sınıf) en çok **armut → elma** (39 fotoğraf), **biber → domates** (38), **elma → domates** (28), **soğan → patates** (27) ve **nar → domates** (16) karıştı; nar ve soğan hiç doğru bilinemedi. Hepsi benzer renkte ve benzer yuvarlak şekilde; renk histogramı + HOG bunları ayırmakta zorlanıyor (kırmızı biber, kırmızı elma ve nar aynı H aralığında). Paketli ürünler (süt %97, yoğurt %96, meyve suyu %94 isabet) ise en iyi sonucu aldı, çünkü ambalaj desenleri ve yazıları HOG'a güçlü kenar bilgisi veriyor. Bu, Türk ürünlerinde (çikolata, gofret) de iyi sonuç beklememizin nedeni. Çözüm önerileri: doku öznitelikleri (ör. LBP), barkod, OCR ya da anahtar nokta eşleştirme (ORB). *(Kendi fotoğraflarınla eğittikten sonra `models/karisiklik_svm.png` ile güncelle.)*

**57. Veritabanında olmayan bir ürün gösterirsem ne olur?**
Sınıflandırıcı kapalı kümeli olduğu için yine bildiği ürünlerden birini söyler, ama güveni düşük çıkar. Güven eşiği bu yüzden var: düşük güvende kullanıcıdan ürünü listeden seçmesi istenir. Daha iyi bir çözüm "bilinmeyen" sınıfı ya da en yakın komşu uzaklığına eşik koymak olurdu.

---

## J. Olgunluk

**58. Olgunluk yüzdesini nasıl hesaplıyorsunuz? Bu sayılar nereden geliyor?**
Meyveye özel renk sınıflarının oranlarından. Muzda 100 · (0,8 · sarı + 2,0 · kahverengi), domateste 100 · (kırmızı + 0,6 · turuncu). Renk sınıfları biyolojik süreçten geliyor (klorofil kaybı, likopen, şeker lekeleri) ve sektörde kullanılan renk skalalarına (muzda 7 evre, domateste USDA'nın 6 sınıfı) dayanıyor. Ağırlıkların kendisi sezgiseldir ve kalibre edilebilir. Bunu açıkça söylüyoruz.

**59. Muzdaki kahverengi lekeler kötü değil mi?**
Küçük lekeler (şeker lekeleri) nişastanın şekere döndüğünü, yani muzun en tatlı halini gösterir. Büyük lekeler ise ezik ya da çürüktür. İkisini **bağlantılı bileşen boyutuna** göre ayırıyoruz: muz alanının %4'ünden küçükse şeker lekesi, büyükse ezik.

**60. Neden kullanıcıya "ne zaman yiyeceksin" diye soruyorsunuz?**
Muz, domates ve avokado **klimakterik** meyvelerdir; toplandıktan sonra da olgunlaşmaya devam eder. Bugün yiyecek biri için en olgun muz en iyisidir; bir hafta sonra yiyecek biri içinse yarı yeşil muz daha iyidir. En iyi seçim bu yüzden kişiye göre değişir.

**61. Karpuzda neden bu seçenek yok?**
Karpuz klimakterik değildir; hasattan sonra şeker oranı artmaz. Bugün olgun değilse bekletince de olgunlaşmaz. Bu yüzden her zaman şu anda en olgun görüneni seçiyoruz.

**62. Karpuzun olgunluğu görüntüden gerçekten anlaşılır mı?**
Kısmen. Kullandığımız dört ipucu: sarı-kremsi tarla lekesi, mat kabuk, düzgün şekil ve belirgin çizgiler. Bunlar halk bilgisinde ve ziraat rehberlerinde geçen görsel ipuçları. En güçlü ipuçları (tıklatma sesi, ağırlık) görüntüyle ölçülemez. Bu yüzden karpuzda "belirsiz" diye bir karar sınıfı da var.

**63. Avokadoda renk yanıltıcı değil mi?**
Evet. Hass türünde kabuk olgunlaştıkça koyulaşır ama bu kesin bir gösterge değildir; uygulama da sapın altına bakmayı ve hafif bastırma testini öneriyor. Yeşil kalan türlerde (Fuerte gibi) renk ipucu hiç çalışmaz.

**64. Market ışığı renkleri değiştirirse?**
Üç önlemimiz var: (1) Renk tonu (H) parlaklıktan bağımsız olduğu için ışık şiddetinden az etkilenir. (2) İsteğe bağlı gri-dünya beyaz dengesi ışığın rengini düzeltir. (3) Eşikler `config.py`'de toplu duruyor ve gerçek fotoğraflara göre kalibre edilebilir. Tamamen çözülmüş bir sorun değil; sınırlamalarda belirtiyoruz.

**65. Olgunluk modülünün doğruluğunu nasıl ölçtünüz?**
Kural tabanlı olduğu için eğitim/test ayrımı yok. Kendi çektiğimiz fotoğraflarda her meyveye elle etiket verip (ör. muz için 1-7 evre) uygulamanın kararıyla karşılaştırdık *(gerçek fotoğraflardan sonra doldurulacak)*. Ayrıca üç bölütleme yönteminin kaç meyveyi doğru saydığını karşılaştırdık.

---

**65b. Gerçek market fotoğraflarında ne gibi sorunlarla karşılaştınız?**
Yapay görüntülerde her şey çalışıyordu; Grocery Store Dataset'teki gerçek reyon fotoğraflarında üç sorun çıktı: (1) CLAHE, domateslerin arasındaki siyah ambalajı aydınlattı ve ambalaj maskeye girdi; renk eşiklemeyi CLAHE'siz görüntüye taşıdık. (2) Delik doldurma, meyveler arasındaki boşlukları da doldurup reyonu tek leke yaptı; delikleri meyveler ayrıldıktan sonra nesne başına doldurduk. (3) İç içe muz salkımları ayrılamadı; ızgara bölgelerine geçip bunu kullanıcıya açıkça söyledik.

**65c. Tek bir domates bulmakla 200 domatesli bir reyonu ayırmak arasında fark var mı?**
Çok fark var. Aynı renkteki meyveler birbirine değince renk maskesi tek bir leke olur. Bunu Canny kenarlarını maskeden çıkarıp mesafe dönüşümü ve watershed ile ayırıyoruz. Yine de büyük domateslerin sapı bazen bir domatesi ikiye böler (aşırı bölütleme), çok sıkışık reyonlarda iki domates bazen birleşir (eksik bölütleme). En iyi sonuç birkaç meyvelik yakın çekimde alınır.

**65d. Meyve büyüklüğünü önceden bilmeden watershed tohumlarını nasıl seçtiniz?**
Mesafe haritasının yerel tepelerinin %90'lık dilimini tipik yarıçap kabul ettik. Tohumlar arasında en az bu kadar mesafe istedik ve haritayı σ = r/3 ile yumuşattık. Böylece aynı kod hem 20 piksellik kiraz domatese hem 150 piksellik karpuza uyum sağlıyor.

## L. Görsel arama (Google Lens ve yerel katalog)

**70. Ürünü neden sınıflandırıcı yerine görsel aramayla buluyorsunuz?**
Sınıflandırıcı yalnızca eğitimde gördüğü sınıfları tanır; markette binlerce ürün var, her yeni ürün için fotoğraf toplayıp yeniden eğitmek gerekir. Görsel arama "en çok benzeyen fotoğraf hangisi?" diye sorar. Yeni ürün için tek fotoğraf yeter. Bu yaklaşıma içerik tabanlı görüntü erişimi (CBIR) denir.

**71. Google Lens kısmını siz mi yazdınız?**
Hayır. Lens, Google'ın derin öğrenme tabanlı servisidir; SerpApi üzerinden çağırıyoruz. Bizim yazdığımız kısım: görüntüyü sınıra göre sıkıştırma, sonuçlardan ürün adını çıkarma, fiyat araması, market eşleştirme, filtreleme ve sıralama. Aynı işi dersteki yöntemlerle yapan çevrimdışı karşılığı ORB + RANSAC ile yazdığımız yerel katalog araması.

**72. Google Lens'in resmi API'si var mı? Neden SerpApi?**
Google Lens'in herkese açık resmi bir API'si yok. Google Cloud Vision'da "web detection" var ama fiyat bilgisi vermiyor ve kredi kartı istiyor. SerpApi Lens ve Google Alışveriş sonuçlarını JSON olarak veriyor ve ayda 250 ücretsiz arama hakkı tanıyor.

**73. API anahtarını kodun içine mi yazdınız?**
Hayır. Anahtar `.streamlit/secrets.toml` dosyasında ya da `SERPAPI_KEY` ortam değişkeninde duruyor; bu dosya `.gitignore`'da olduğu için GitHub'a yüklenmiyor. Anahtar kodda olsaydı repoyu gören herkes kotamızı kullanabilirdi.

**74. ORB nedir?**
"Oriented FAST and Rotated BRIEF". FAST ile köşe noktaları bulunur, Harris ölçüsüyle en iyileri seçilir, her noktaya yön atanır (döndürmeye dayanıklılık), görüntü piramidiyle farklı ölçeklerde aranır (ölçeğe dayanıklılık). Her nokta 256 bitlik BRIEF tanımlayıcıyla (piksel çifti karşılaştırmaları) temsil edilir.

**75. FAST köşe bulucu nasıl çalışır?**
Adaylık için pikselin çevresindeki 16 piksellik çembere bakılır. Bu çemberde art arda en az 9 piksel merkezden eşik kadar açık ya da koyuysa nokta köşedir. Kenar belirleme dersindeki gradyan fikrinin çok hızlı bir yaklaşığıdır.

**76. Tanımlayıcıları neden Hamming uzaklığıyla karşılaştırıyorsunuz?**
ORB tanımlayıcısı ikili (0/1) bir vektör. İki ikili vektörün farkı, farklı bit sayısıdır (XOR + bit sayma). Öklid uzaklığı bu tür veri için anlamlı değil; Hamming hem doğru hem çok hızlı.

**77. Lowe oran testi neden gerekli?**
Bir nokta için en yakın iki eşleşme birbirine çok yakınsa (d1 ≥ 0,75·d2) eşleşme belirsizdir; ambalajdaki tekrarlayan harfler, desenler buna yol açar. Bu eşleşmeleri atınca yanlış eşleşmelerin çoğu gider.

**78. RANSAC ne işe yarıyor?**
Düz bir ambalaj iki fotoğraf arasında bir homografi (3×3 perspektif dönüşüm) ile taşınır. RANSAC rastgele 4 eşleşmeden homografi hesaplar, bu dönüşüme 6 pikselden yakın uyan eşleşmeleri sayar ve bunu defalarca tekrarlayıp en çok uyanı seçer. Doğru üründe çok sayıda eşleşme aynı dönüşüme uyar; yanlış üründe rastgele eşleşmeler tutarlı bir dönüşüm oluşturmaz. Bu yüzden skor olarak ham eşleşme sayısı değil, RANSAC inlier sayısı kullanılıyor.

**79. Renk histogramını neden ekliyorsunuz?**
Az desenli ürünlerde (düz renkli şişe, kutu) ORB az nokta bulur. HSV H×S histogram kesişimi bu durumda ek bir ipucu verir. V kanalını kullanmıyoruz çünkü parlaklık ışığa bağlı. Skor = inlier + 40 × renk benzerliği; 40 katsayısı deneyle seçildi (renk benzerliği 0-1, inlier sayısı genellikle 10-200).

**80. Yerel aramanın başarısını nasıl ölçtünüz?**
Birden fazla fotoğrafı olan ürünlerin her fotoğrafını sırayla sorgu yaptık ve o fotoğrafı katalogdan çıkardık (birini-dışarıda-bırak). 51 sorgunun 44'ünde ilk sonuç doğru: %86. Hatalar aynı markanın neredeyse aynı ambalajlarında (Şaban nohut ve fasulye) ve az desenli ürünlerde.

**81. Katalogda olmayan bir ürün çekilirse ne olur?**
Yerel arama yine en benzer ürünü döndürür ama güven düşük olur (ilk iki skor birbirine yakın). Arayüz bu durumda uyarı verir. İnternetteki arama ise katalogdan bağımsızdır, internette fotoğrafı olan herhangi bir ürünü bulabilir.

**82. Neden SIFT değil de ORB?**
ORB ikili tanımlayıcı kullandığı için SIFT'ten yaklaşık 10 kat hızlı, eşleştirmesi de Hamming ile çok ucuz. Telefon fotoğraflarındaki ambalajlarda yeterince başarılı. SIFT ölçek değişimine daha dayanıklıdır; geliştirme olarak denenebilir.

## K. Uygulama ve gelecek

**66. Kamera ile galeri yükleme arasında işleme farkı var mı?**
Hayır, ikisi de aynı byte dizisinden OpenCV görüntüsüne çevrilir (`load_image`) ve aynı hattan geçer. Fark yalnızca arayüzde.

**67. OpenCV ile MATLAB arasında dikkat ettiğiniz bir fark var mı?**
OpenCV renkleri **BGR** sırasında tutar; ekranda göstermeden önce RGB'ye çeviriyoruz (Ders 1). MATLAB'da diziler 1'den, Python'da 0'dan başlar (Ders 2). OpenCV'de HSV'nin H kanalı 0-179'dur.

**68. Bu proje gerçek hayata nasıl taşınır?**
Fiyat için resmi market API'leri; ürün tanıma için barkod + OCR + derin öğrenme; olgunluk için etiketli veriyle kalibre edilmiş ağırlıklar ve mümkünse ek algılayıcılar (ör. spektral kamera). Mobil uygulama için hafif modeller (MobileNet, TFLite).

**69. Projenin en zayıf noktası ne?**
Dürüst cevap: olgunluk kurallarındaki ağırlıklar veriyle öğrenilmedi, sezgisel olarak seçildi; ürün tanımada benzer renkli ambalajlar karışabilir. İkisi de daha fazla etiketli veriyle iyileştirilebilir.
