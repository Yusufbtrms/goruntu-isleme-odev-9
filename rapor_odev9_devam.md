# Ödev 9 (devam) – Kendi SGM Gerçeklemesi, Smoothness Parametresi ve Seyrek Stereo

**Programlar:** `odev9_sgm.cpp` + `sgm_cekirdek.hpp` (C++ / OpenCV, MSYS2 UCRT64)
**Çıktılar:** `sgm_sonuclari.txt`, `cikti_sgm/` (renkli fark haritaları, kenarlar, seyrek sonuçlar)

Çalıştırma:

```
g++ -O2 odev9_sgm.cpp -o sgm.exe -std=c++17 $(pkg-config --cflags --libs opencv5)
./sgm.exe tsukuba/scene1.row3.col1.ppm tsukuba/scene1.row3.col3.ppm --ref 3 \
  --gt tsukuba/truedisp.row3.col3.pgm --gtdiv 16 --gtmul 2 | tee sgm_sonuclari.txt
```

Veri, referans geometrisi (3. resim), gerçek fark haritası ölçeği (×2/16) ve ölçütler (kötü piksel = |hata| > 1, RMSE) raporun ilk bölümündeki gibidir. Maksimum fark 64, Tsukuba 384x288.

> Not: Ödevde "SGBC" yazıyor. Bunu SGBM / SGM (Semi-Global Matching) olarak yorumladım.

---

## 4. Kendi SGM (Semi-Global Matching) Gerçeklemesi

### 4.1 Algoritma

1. **Maliyet hacmi** C(x,y,d): sol resimde (x,y) ile sağ resimde (x−d,y) arasında 5x5 pencerede ortalama mutlak fark (0–255). Sağ resim dışına taşan d için 255.
2. **Yön boyunca toplama:** her yön r için

   Lr(p,d) = C(p,d) + min( Lr(p−r,d), Lr(p−r,d±1) + P1, min_k Lr(p−r,k) + P2 ) − min_k Lr(p−r,k)

   Son terim sadece değerlerin büyümesini engeller. 8 yön kullanıldı (sağ, sol, aşağı, yukarı, 4 çapraz).
3. **Toplam maliyet:** S(p,d) = Σ_r Lr(p,d). Fark = argmin_d S(p,d), alt-piksel için parabol uydurma.
4. **Sol-sağ tutarlılık:** sağ resim için de fark bulunur, ikisi ±1'den fazla ayrışırsa piksel geçersiz (−1) bırakılır.

Kod: `aggregate()` yön döngüsünü, `decide()` karar ve tutarlılık kontrolünü yapar. Çekirdek ayrıca OpenCV'siz bir sentetik stereo çiftinde denendi, doğru farkları buldu.

### 4.2 OpenCV StereoSGBM ile karşılaştırma

| Yöntem | Geçerli % | Süre (ms) | Kötü piksel % | RMSE | OpenCV uyumu % |
|---|---|---|---|---|---|
| OpenCV StereoSGBM | 79.8 | 4.3 | 6.7 | 1.69 | 100 |
| Kendi SGM (P1=8, P2=32, 8 yön) | 92.2 | 250.3 | 9.6 | 2.46 | 97.2 |

- Kendi SGM OpenCV'den biraz daha hatalı (9.6 % / 2.46 vs 6.7 % / 1.69) ama sol-sağ kontrolü geçen piksellerde birbirine çok yakın (uyum %97.2).
- Kendi SGM daha çok piksele değer veriyor (%92.2 vs %79.8). OpenCV'nin ek filtreleri (uniqueness, speckle) zor pikselleri geçersiz bırakıyor. **Bu yüzden kötü piksel oranları aynı piksel kümesi üzerinde değil, tam adil bir kıyas değil.**
- Süre: yaklaşık 58 kat yavaş (250 ms vs 4.3 ms). OpenCV optimize (SIMD, çok çekirdek), benim kodum basit döngüler. Bunun 98 ms'si maliyet hacmi oluşturma.

## 5. Smoothness (Yumuşak Geçiş) Parametresi Ne İşe Yarar?

SGM'de smoothness iki ceza terimidir:

- **P1:** komşu pikselin farkı 1 birim değiştiğinde eklenen küçük ceza. Eğimli yüzeylere (zemin, duvar) izin verir.
- **P2:** farkın 1'den fazla değiştiği durumda eklenen büyük ceza. Nesne sınırlarındaki gerçek süreksizliklere izin verir ama gürültü kaynaklı ani sıçramaları baskılar.

Amaç, her pikseli bağımsız seçmek (gürültülü) ile komşularla uyumlu bir yüzey seçmek arasında denge kurmak. Böylece dokusuz veya belirsiz bölgelerde komşulardan bilgi taşınır.

### 5.1 Ölçülen etki (8 yön, aynı maliyet hacmi)

| P1, P2 | Geçerli % | Kötü piksel % | RMSE |
|---|---|---|---|
| 0, 0 (ceza yok) | 76.2 | 20.5 | 3.92 |
| 8, 8 | 90.2 | 10.9 | 2.88 |
| **8, 32** | 92.2 | **9.6** | 2.46 |
| 8, 128 | 90.9 | 10.7 | **2.25** |
| 40, 160 | 92.4 | 12.8 | 2.58 |
| 100, 400 | 92.3 | 17.7 | 2.92 |

- **Ceza yoksa (0, 0)** kötü piksel oranı en yüksek ve geçerli piksel en az: toplama pikseller arasında bilgi taşımıyor, sonuç pikselden piksele rastgele, sol-sağ kontrolü de daha çok pikseli eliyor.
- **Orta değerlerde** (8, 32 ve 8, 128) en iyi sonuç. Kötü piksel en düşük 8/32'de, RMSE en düşük 8/128'de.
- **Çok büyük cezalarda** (100, 400) hata tekrar artıyor (17.7 %, RMSE 2.92). Yüzeyin sabit kalması aşırı tercih ediliyor ve gerçek farktaki değişimler bastırılıyor.
- Yani hata, P büyüdükçe U biçiminde değişiyor. Optimum ara bir değerde. Bu çalışmada **P1 ve P2 aynı anda değiştirildi**, bu yüzden etkilerini tek tek ayıramıyorum. Büyük P'de hatanın nedeninin nesne sınırlarının düzleşmesi olduğu, olası bir açıklama; fark haritalarını görsel olarak incelemeden doğrulanmadı.

### 5.2 Yön sayısı (P1=8, P2=32)

| Yön | Süre (ms) | Kötü piksel % | RMSE |
|---|---|---|---|
| 1 | 141.8 | 17.4 | 3.02 |
| 2 | 157.3 | 11.8 | 2.58 |
| 4 | 190.0 | 10.3 | 2.56 |
| 8 | 237.1 | 9.6 | 2.46 |

Daha çok yön hatayı azaltıyor, ama kazanç azalan: 4 yönden 8 yöne geçişte kötü piksel yalnızca 10.3 % → 9.6 %, süre ise 190 → 237 ms. Tek yönde hata en yüksek (17.4 %), tek yöne bağlı bilgi taşınıyor ve o yön boyunca iz bırakıyor olabilir, bu görsel olarak doğrulanmadı. Süre tablosunda maliyet hacmi (~98 ms) her satırda sabit olarak dahil.

---

## 6. Ev Ödevi – Seyrek (Kenar Tabanlı) Stereo ve Yoğun Yöntemlerle Karşılaştırma

### 6.1 Yöntem

1. Sol resimde **Canny** (eşikler 50 / 150) ile kenarlar bulundu: **15 743 piksel**, resmin %14.2'si.
2. Yalnızca bu piksellerde 9x9 blok eşleştirme (SAD ve ZNCC, winner-takes-all) yapıldı. Fonksiyonlar aynı imzayla yazıldı ve fonksiyon göstericisiyle seçiliyor.
3. İsteğe bağlı **belirsizlik elemesi:** en iyi maliyet, ikinci iyi (en iyiden 1'den fazla uzak fark) maliyetten en az %10 küçük değilse piksel reddedilir.
4. Karşılaştırma **aynı piksel kümesi (kenar pikselleri)** üzerinde yapıldı, böylece yoğun ve seyrek yöntemler adil kıyaslanır. Gerçek fark haritası olmayan pikseller dışarıda.

### 6.2 Sonuçlar (yalnızca kenar pikselleri üzerinde ölçüm)

| Yöntem | Hesaplanan % (resim) | Süre (ms) | ms / 1000 piksel | Kenarda geçerli % | Kötü piksel % | RMSE |
|---|---|---|---|---|---|---|
| OpenCV StereoSGBM (yoğun) | – (tüm resim) | 4.3 | – | 86.8 | 9.1 | 2.17 |
| Kendi SGM (yoğun) | 100 | 250.3 | 2.26 | 92.7 | 10.9 | 2.58 |
| Kendi blok eşleştirme, SAD (yoğun) | 95.2 | 329.3 | 3.13 | 100 | 21.9 | 6.02 |
| **Seyrek SAD** | 13.1 | **46.7** | 3.24 | 100 | 21.9 | 6.02 |
| Seyrek SAD + belirsizlik | 13.1 | 45.2 | 3.13 | 88.0 | 15.2 | 4.32 |
| Seyrek ZNCC | 13.1 | 80.9 | 5.61 | 100 | 22.2 | 8.16 |
| Seyrek ZNCC + belirsizlik | 13.1 | 78.5 | 5.44 | 91.9 | 17.4 | 6.77 |

("Hesaplanan %": maliyet döngüsüne giren piksel oranı. Canny'nin 14.2 %'sinden pencere sığmayan kenar pikselleri çıkınca 13.1 %.)

### 6.3 Yorum

**Hız**
- Aynı kodla (SAD blok eşleştirme) **seyrek yöntem yoğundan yaklaşık 7 kat hızlı** (46.7 ms vs 329.3 ms). Piksel başına maliyet aynı (3.2 vs 3.1 ms/1000 piksel), kazanç yalnızca eşleştirilen piksel sayısının azlığından geliyor (%13 vs %95).
- Seyrek SAD, kendi SGM'den yaklaşık 5 kat hızlı (46.7 vs 250.3 ms). OpenCV StereoSGBM ise hepsinden hızlı (4.3 ms). Bu OpenCV'nin optimize edilmiş olmasından, benim kodlarımla adil bir kıyas değil.

**Doğruluk**
- Seyrek ve yoğun blok eşleştirme SAD, kenar pikselleri üzerinde **aynı hatayı** veriyor (21.9 %, RMSE 6.02), çünkü o piksellerde aynı hesap yapılıyor. Seyrek olmanın kendisi doğruluğu değiştirmiyor, yalnızca daha az piksele sonuç veriyor.
- Kenar pikselleri blok eşleştirme için kolay değil: bu bölgelerde pencere farklı derinlikteki yüzeyleri birlikte kapsıyor olabilir (olası neden, ayrıca test edilmedi). Kenarda blok eşleştirme hatası %21.9 iken SGM'de %10.9 (kendi) ve %9.1 (OpenCV). SGM'in smoothness terimi kenarlarda hatayı yaklaşık yarıya indiriyor.
- Belirsizlik elemesi hatayı azalttı (21.9 % → 15.2 %, RMSE 6.02 → 4.32) ama kenar piksellerinin %12'sini geçersiz bıraktı. Daha az piksel, daha az hata takası.
- Bu denemede ZNCC, SAD'den daha iyi çıkmadı (RMSE 8.16, SAD 6.02) ve yaklaşık 1.7 kat yavaş. Işık sabit olduğu için ZNCC'nin avantajı görünmüyor.

**Kapsama**
- Seyrek yöntem resmin yalnızca %14'üne fark üretiyor. Dokusuz yüzeyler (duvar, masa üstü) hiç yok. Yoğun harita gereken uygulamalarda (derinlik haritası, engel algılama) yetersiz, hızlı ve az nokta yeterliyse (iz sürme, SLAM, 3B nokta bulutu) mantıklı.

### 6.4 Seyrek ve yoğun stereo özeti

| Özellik | Seyrek (kenar) | Yoğun |
|---|---|---|
| Çıktı | Yalnızca kenar pikselleri (~%14) | Tüm resim |
| Hız | Hızlı (bu denemede aynı kodla ~7×) | Daha yavaş |
| Doğruluk (kenar piksellerinde) | Blok eşleştirme zayıf (%21.9 kötü) | SGM ile belirgin iyi (%9–11 kötü) |
| Dokusuz bölge | Hiç değer yok | Smoothness terimi ile doldurulur |
| Uygun kullanım | Hızlı 3B nokta, takip, az hesap gücü | Derinlik haritası, tam sahne |

---

## 7. Sınırlılıklar

- Tek stereo çift, tek Canny eşiği (50/150), tek blok boyutu (9x9). Sonuçlar bunlara bağlı.
- P1 ve P2 birlikte değiştirildi, ayrı etkileri ölçülmedi. P2'nin P1'e oranı, görüntüye göre uyarlanan P2 (kenarda P2'yi düşürme) denenmedi.
- Kendi SGM ile OpenCV'nin kötü piksel oranları farklı piksel kümelerinde hesaplanıyor (92.2 % vs 79.8 % geçerli).
- Süre ölçümleri yalnızca birkaç çalıştırma ve optimize OpenCV ile basit kod karşılaştırması adil değil. Seyrek ve yoğun blok eşleştirme için süre en küçük 3 çalıştırma, SGM için tek çalıştırma.
- Maliyet olarak 5x5 ortalama mutlak fark kullanıldı (census, Birchfield-Tomasi gibi dayanıklı maliyetler denenmedi).
- Fark haritası görselleri (`cikti_sgm`) bu raporu yazarken incelenmedi, yorumlar sayısal sonuçlara dayanıyor.
