# RADAR_SIM PROJE DENETİMİ — KAPSAMLI DOĞRULAMA

Bu projeyi baştan sona denetle. Her modülü oku, çalıştır, test et ve aşağıdaki formatta raporla.
Hiçbir modülü atlama, hiçbir varsayımda bulunma — kodu oku ve gerçekte ne yaptığını raporla.

---

## BÖLÜM 1: MODÜL BAZLI KOD ANALİZİ

Her modül için şu soruları cevapla:

### signal_generator.py
- Kaç farklı hedef tipi üretilebiliyor?
- Chirp (ivmeli hedef) desteği var mı? Varsa nasıl implemente edilmiş?
- Gürültü modeli nedir? Sadece beyaz Gauss mu yoksa daha gerçekçi bir model mi?
- Birden fazla hedef üretildiğinde sinyaller nasıl birleştiriliyor (toplanıyor mu)?
- HB100 parametreleri (f_0 = 10.525 GHz, c = 3e8) hardcoded mı yoksa konfigüre edilebilir mi?

### fft_processor.py
- Hangi pencere fonksiyonları destekleniyor?
- FFT boyutu (N) parametrik mi yoksa sabit mi?
- Çıktı formatı nedir? (frekans dizisi + genlik dizisi mi, başka bir yapı mı?)
- Doppler → hız dönüşümü doğru mu? Formülü kontrol et: v = (f_d × c) / (2 × f_0)
- dB dönüşümü var mı? Varsa referans noktası ne (0 dB ne anlama geliyor)?
- Zero-padding desteği var mı?

### cfar.py
- Hangi CFAR tipleri implemente edilmiş? (CA, OS, GO, SOCA, başka?)
- Her CFAR tipinin parametreleri neler? (guard cells, training cells, threshold factor)
- Parametreler dışarıdan konfigüre edilebilir mi?
- CFAR çıktısı nedir? (boolean maske mi, indeks listesi mi, tespit nesneleri mi?)
- Kümeleme (clustering) var mı? Varsa nasıl çalışıyor?
- Edge handling nasıl yapılmış? (dizinin başı ve sonu, yeterli training cell olmadığında)

### kalman.py
- Durum vektörü ne? (kaç boyut, hangi değişkenler: x, y, vx, vy, ax, ay?)
- Sabit hız modeli mi, sabit ivme modeli mi?
- F (state transition), H (observation), Q (process noise), R (measurement noise) matrisleri nasıl tanımlı?
- EKF var mı? Varsa Jacobian nasıl hesaplanıyor? (analitik mi, nümerik mi?)
- Predict ve update aşamaları ayrı fonksiyonlar mı?
- Innovation (ölçüm - tahmin farkı) hesaplanıp döndürülüyor mu?
- Mahalanobis mesafesi hesaplama var mı?

### tracker.py
- Track durumları neler? (tentative, confirmed, coasting, deleted?)
- Tentative → confirmed geçiş kuralı ne? (kaç ardışık hit?)
- Confirmed → deleted geçiş kuralı ne? (kaç ardışık miss?)
- Data association algoritması ne? (Nearest Neighbor, GNN, JPDA?)
- Association metriği ne? (Öklid mesafesi mi, Mahalanobis mi?)
- Gate (kabul kapısı) var mı? Yarıçap/eşik ne?
- Yeni track oluşturma mantığı ne? (atanamayan ölçüm → yeni track mi?)
- Track ID yönetimi nasıl? (artan sayaç mı?)
- Aynı anda kaç track destekleniyor? Limit var mı?

### classifier.py
- Hangi feature'lar çıkarılıyor? (ortalama hız, varyans, spektral genişlik, harmonikler, başka?)
- Feature extraction FFT verisinden mi yoksa track verisinden mi yapılıyor?
- Hangi ML modeli kullanılıyor? (Random Forest, SVM, başka?)
- Model nasıl eğitilmiş? (sentetik veriyle mi? Eğitim scripti var mı?)
- Kaç sınıf var? (drone, insan, kuş, araç, gürültü?)
- Eğitilmiş model dosyası (pickle/joblib) var mı yoksa her çalışmada yeniden mi eğitiliyor?
- Cross-validation yapılmış mı? Accuracy/F1 skoru ne?

### visualizer.py
- Hangi paneller var? (PPI, B-Scope, spektrum, track geçmişi, waterfall, başka?)
- Gerçek zamanlı güncelleme var mı? (matplotlib animation mı, başka mekanizma mı?)
- PPI'da range ekseni neyi temsil ediyor? (gerçek ölçüm mü, sinyal gücünden tahmin mi, simülasyon değeri mi?)
- Track izleri (trail) gösteriliyor mu?
- CFAR eşiği spektrum üzerinde çiziliyor mu?

### websocket_server.py
- Framework ne? (FastAPI, başka?)
- WebSocket endpoint'i ne? Hangi formatta veri gönderiyor?
- REST endpoint'leri var mı? Varsa neler? (config değiştirme, kayıt başlatma vs.)
- React frontend ayrı bir repo mu yoksa bu proje içinde mi?
- CORS ayarı yapılmış mı?

### data_logger.py
- Hangi formatta kaydediyor? (HDF5, SQLite, CSV, başka?)
- Neler kaydediliyor? (ham ADC, FFT çıktısı, CFAR tespitleri, track bilgisi?)
- Playback fonksiyonu var mı? (kaydedilmiş veriyi tekrar oynatma)
- Dosya boyutu yönetimi var mı? (rotation, max size?)

### main.py
- Pipeline sıralaması doğru mu? (Source → FFT → CFAR → Tracker → Classifier → Output)
- Modüller arası veri aktarımı nasıl? (fonksiyon çağrısı mı, queue mu, event mu?)
- Çalışma modları var mı? (sim, playback, live?)
- Hata yönetimi var mı? (bir modül çökerse ne oluyor?)
- Graceful shutdown var mı? (Ctrl+C ile temiz kapanma)

---

## BÖLÜM 2: FONKSİYONEL DOĞRULAMA TESTLERİ

Her testi gerçekten çalıştır ve sonucu raporla.

### Test 1: Doppler Doğruluğu
```
5.0 m/s hızında tek hedef üret → FFT uygula → pik frekansını bul → hıza çevir
Beklenen: ~350.8 Hz Doppler, ~5.0 m/s geri dönüşüm
Gerçekleşen: ?
Hata: ? m/s (? %)
```

### Test 2: Çoklu Hedef Ayrıştırma
```
3 hedef üret: 2.0, 8.0, 20.0 m/s
FFT → CFAR uygula
Beklenen: 3 ayrı tespit
Gerçekleşen: kaç tespit? Hızlar doğru mu?
```

### Test 3: Yakın Hızlı Hedefler
```
2 hedef: 5.0 ve 5.5 m/s (Δv = 0.5 m/s, Δf ≈ 35 Hz)
FFT (N=2048) → CFAR
Ayrışıyor mu?
N=4096 ile tekrarla — şimdi ayrışıyor mu?
```

### Test 4: CFAR Tipleri Karşılaştırması
```
Aynı senaryo (3 hedef + gürültü) ile CA-CFAR, OS-CFAR, GO-CFAR çalıştır
Her biri kaç hedef tespit ediyor?
Yanlış alarm var mı?
```

### Test 5: Kalman Filter Takip
```
Sabit hızlı hedef (10 m/s, 50 frame) üret, ölçüm gürültüsü ekle
Kalman Filter'dan geçir
Gerçek yol vs tahmin edilen yol RMSE'si: ? m/s
Filter kaçıncı frame'de yakınsıyor?
```

### Test 6: Kalman Manevra Testi
```
Hedef 20 frame 10 m/s → aniden 20 m/s'ye çık → 20 frame devam
Filter tahmini ile gerçek hız arasındaki maksimum sapma: ?
Toparlanma süresi: kaç frame?
```

### Test 7: Tracker Yaşam Döngüsü
```
1 hedef: 30 frame görünür → 10 frame kaybolur → 20 frame tekrar görünür
Track durumu doğru geçiş yapıyor mu?
  - tentative → confirmed (ilk kaç frame?)
  - confirmed → coasting (kaybolunca)
  - coasting → deleted mi yoksa tekrar confirmed mı?
Aynı track ID korunuyor mu?
```

### Test 8: Tracker Çaprazlama
```
2 hedef birbirine doğru hareket ediyor, çaprazlıyor, ayrılıyor
Track ID'leri swap oluyor mu?
Association doğru çalışıyor mu?
```

### Test 9: Classifier Doğruluğu
```
4 farklı hedef tipi (drone, insan, kuş, araç) için sentetik veri üret
Classifier'ın tahminleri neler?
Confusion matrix çıkar
Overall accuracy: ?
```

### Test 10: Uçtan Uca Pipeline
```
main.py'yi sim modunda 100 frame çalıştır
Hedefler: [2.0, 8.0, 15.0] m/s
Pipeline çökmeden tamamlanıyor mu?
Son frame'de kaç aktif track var?
Track'lerin hızları beklenenle uyuşuyor mu?
Logger dosya oluşturuyor mu?
```

---

## BÖLÜM 3: KRİTİK MANTIK HATALARI KONTROLÜ

### Fizik Doğruluğu
- Doppler denklemi her yerde tutarlı mı? (f_d = 2vf_0/c, tersi v = f_d*c/2f_0)
- Birim tutarlılığı var mı? (m/s vs km/h karışmış mı, Hz vs kHz karışmış mı?)
- Range hesabı varsa neye dayanıyor? CW radar range ölçemez — bu belgelenmiş mi?

### FFT Doğruluğu
- Tek taraflı spektrum mu çift taraflı mı? (tek taraflı olmalı — DC'den Nyquist'e)
- Genlik normalizasyonu doğru mu? (2/N çarpanı var mı?)
- DC bileşeni (0 Hz) filtreleniyor mu? (hedef değil, statik offset)

### CFAR Doğruluğu
- Guard cell + training cell sayısı sinyal uzunluğunu aşıyor mu hiçbir durumda?
- CFAR çıktısı ile FFT çıktısının indeksleri uyuşuyor mu? (off-by-one hatası?)
- CFAR sadece pozitif frekanslar üzerinde mi çalışıyor?

### Kalman Doğruluğu
- P (kovaryans) matrisi her zaman pozitif semi-definite kalıyor mu?
- P matrisi simetrik kalıyor mu? (numerik hata ile bozulabiliyor — Joseph form kullanılıyor mu?)
- Innovation kovaryansı (S = H*P*H' + R) hesaplanırken R ekleniyor mu?

### Tracker Doğruluğu
- Silinmiş track'in ID'si tekrar kullanılıyor mu? (kullanılmamalı)
- Boş ölçüm listesi geldiğinde crash oluyor mu?
- Tek ölçüm + tek track durumunda association doğru çalışıyor mu?

---

## BÖLÜM 4: EKSİK ÖZELLİKLER VE ÖNERİLER

Aşağıdakilerin hangisi var, hangisi yok — her birini kontrol et:

- [ ] Konfigürasyon dosyası (YAML/JSON) — tüm parametreler tek yerde mi?
- [ ] Unit testler — her modül için test dosyası var mı? Testler geçiyor mu?
- [ ] Logging (Python logging modülü) — print yerine yapılandırılmış log kullanılıyor mu?
- [ ] Hata yönetimi — try/except var mı, edge case'ler handle ediliyor mu?
- [ ] Type hints — fonksiyon imzalarında tip belirtilmiş mi?
- [ ] Docstring — her fonksiyonda açıklama var mı?
- [ ] Pan-tilt açı verisi entegrasyon noktası tanımlı mı?
- [ ] Firmware haberleşme protokolü tanımlı mı?
- [ ] Performans profiling yapılmış mı? (bir frame kaç ms sürüyor?)
- [ ] Senaryo test framework'ü var mı?

---

## BÖLÜM 5: ÇIKTI FORMATI

Tüm sonuçları şu tablo formatında özetle:

```
┌─────────────────────┬────────┬──────────────────────────────────────────┐
│ Modül / Test        │ Durum  │ Not                                      │
├─────────────────────┼────────┼──────────────────────────────────────────┤
│ signal_generator    │ ✅/⚠/❌│ ...                                      │
│ fft_processor       │ ✅/⚠/❌│ ...                                      │
│ cfar                │ ✅/⚠/❌│ ...                                      │
│ kalman              │ ✅/⚠/❌│ ...                                      │
│ tracker             │ ✅/⚠/❌│ ...                                      │
│ classifier          │ ✅/⚠/❌│ ...                                      │
│ visualizer          │ ✅/⚠/❌│ ...                                      │
│ websocket_server    │ ✅/⚠/❌│ ...                                      │
│ data_logger         │ ✅/⚠/❌│ ...                                      │
│ main pipeline       │ ✅/⚠/❌│ ...                                      │
├─────────────────────┼────────┼──────────────────────────────────────────┤
│ Test 1: Doppler     │ ✅/❌  │ Hata: ? m/s                              │
│ Test 2: Çoklu hedef │ ✅/❌  │ ?/3 tespit                               │
│ Test 3: Yakın hız   │ ✅/❌  │ N=2048: ? / N=4096: ?                    │
│ Test 4: CFAR        │ ✅/❌  │ CA:? OS:? GO:?                           │
│ Test 5: KF yakın.   │ ✅/❌  │ RMSE: ? / Yakınsama: ? frame             │
│ Test 6: KF manevra  │ ✅/❌  │ Maks sapma: ? / Toparlanma: ? frame      │
│ Test 7: Track döngü │ ✅/❌  │ Geçişler doğru mu?                       │
│ Test 8: Çaprazlama  │ ✅/❌  │ Track swap var mı?                       │
│ Test 9: Classifier  │ ✅/❌  │ Accuracy: ?%                             │
│ Test 10: Pipeline   │ ✅/❌  │ ?/3 track, crash: evet/hayır             │
├─────────────────────┼────────┼──────────────────────────────────────────┤
│ Kritik Hata         │ Sayı   │ Listele                                  │
│ Uyarı               │ Sayı   │ Listele                                  │
│ Eksik Özellik       │ Sayı   │ Listele                                  │
└─────────────────────┴────────┴──────────────────────────────────────────┘
```

Her kritik hata için düzeltme önerisi yaz.
Her eksik özellik için öncelik sıralaması yap (P0: acil, P1: önemli, P2: nice-to-have).

**Hiçbir modülü "büyük ihtimalle doğrudur" diye atlama — kodu oku, çalıştır, doğrula.**
