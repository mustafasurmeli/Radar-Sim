# radar_sim — Proje Baglami

## Proje Amaci
Doppler radar tabanli hava hedef tespit ve takip sisteminin **yazilim katmani**.
Uc projeli bir hava savunma demonstratorunun ilk halkasi (Tespit -> Takip -> Ates Kontrol -> Gudum).
Donanim edinilmeden once tum pipeline sentetik veriyle calisir hale getirilecek.
Donanim geldiginde **yalnizca veri kaynagi degisecek**, mimari sabit kalacak.

## Gelistirici
- **Mustafa** — Yazilim & AI (bu repo)
- **Huseyin** — Donanim & Gomulu Sistemler (STM32 firmware, PCB, mekanik)

---

## Teknik Parametreler

| Parametre | Deger |
|---|---|
| Radar modulu | HB100 — 10.525 GHz X-band CW Doppler |
| Tasiyici frekans (f_0) | 10.525 GHz |
| ADC ornekleme hizi (f_s) | 20.000 Hz |
| FFT pencere boyutu (N) | 2048 ornek |
| Doppler denklemi | f_d = (2 * v * f_0) / c |
| Hiz denklemi | v = (f_d * c) / (2 * f_0) |
| Frekans cozunurlugu | df = f_s / N = 9.8 Hz |
| Hiz cozunurlugu | ~0.14 m/s |

---

## Klasor Yapisi

```
radar_sim/
├── config.yaml                 # merkezi konfigürasyon (tum parametreler)
├── config.py                   # config yukleyici
├── main.py                     # pipeline'i birlestiren ana modul (sim/playback/serve)
├── signal_generator.py         # sentetik Doppler sinyali uretimi
├── fft_processor.py            # DC blok + pencere + FFT + Doppler -> hiz
├── cfar.py                     # CA-CFAR, OS-CFAR, GO-CFAR (kenar isleme dahil)
├── kalman.py                   # Kalman Filter + EKF (adaptive Q, fading memory)
├── tracker.py                  # coklu hedef yonetimi (coasting state destekli)
├── classifier.py               # ML siniflandirma — spektral + temporal feature
├── visualizer.py               # matplotlib PPI/B-Scope radar ekrani
├── live_dashboard.py           # gercek zamanli animasyonlu dashboard
├── websocket_server.py         # FastAPI WebSocket — gercek zamanli veri akisi (CORS)
├── serial_reader.py            # [DONANIM] pyserial ile STM32'den ADC verisi okur
│                               #  -> donanim gelince signal_generator'in yerini alir
├── data_logger.py              # ham + islenmis veriyi HDF5'e kaydeder
├── static/
│   └── index.html              # web tarayici radar dashboard
└── tests/                      # 94 unit test
    ├── test_signal_generator.py
    ├── test_fft_processor.py
    ├── test_cfar.py
    ├── test_kalman.py
    ├── test_tracker.py
    └── test_config.py
```

---

## Pipeline

```
[Veri Kaynagi]
  Simdi:    signal_generator.py  (sentetik)
  Sonra:    serial_reader.py     (STM32 UART)
       |
       v
[On Isleme]          fft_processor.py
  - DC bloklama (Butterworth high-pass, 30 Hz)
  - Pencere (Hann/Hamming/Blackman)
  - FFT (2048 nokta, tek tarafli)
  - Guc spektrumu
  - Doppler -> hiz donusumu
       |
       v
[Hedef Tespiti]     cfar.py
  - CA-CFAR (temel)
  - OS-CFAR (coklu hedef)
  - GO-CFAR (clutter edge)
  - Kenar bolgesi isleme (asimetrik referans)
  - Kumeleme (cluster_detections)
       |
       v
[Hedef Takibi]      kalman.py + tracker.py
  - Kalman Filter (kartezyen, CV modeli)
  - EKF (polar koordinat, Jacobian)
  - Adaptive Q (innovation-based Mahalanobis + fading memory)
  - Track yonetimi: tentative -> confirmed -> coasting -> deleted
  - Data association (Nearest Neighbor, coasting gate)
       |
       v
[Siniflandirma]     classifier.py
  - Spektral feature extraction (7 boyut)
  - Temporal feature extraction (5 boyut — hiz gecmisi)
  - Random Forest siniflandirici
  - Siniflar: insan, drone, kus, arac
  - Dogruluk: %97.5 (sentetik, 5-fold CV)
       |
       v
[Cikti]
  - visualizer.py       -> PPI + B-Scope + spektrum + track gecmisi
  - live_dashboard.py   -> gercek zamanli animasyonlu ekran
  - websocket_server.py -> React/web frontend'e JSON akisi
  - data_logger.py      -> HDF5 kayit & playback
```

---

## Haberlesme Protokolu (Proje 2 Entegrasyonu Icin)

```json
{
  "track_id": 1,
  "azimuth": 45.2,
  "range": 12.5,
  "velocity": 5.1,
  "classification": "drone",
  "confidence": 0.87,
  "timestamp": 1710000000.123
}
```

---

## Gelistirme Felsefesi

- Her modul **bagimsiz test edilebilir** olmali
- Fonksiyonlar kucuk ve tek sorumlu olmali
- Magic number yok — tum parametreler config.yaml'da
- Donanim bagimliligi **yalnizca** `serial_reader.py` icinde olmali
- Her modulde unit test bulunmali (94 test, tumu geciyor)
- Merkezi konfigürasyon: config.yaml + config.py

---

## Bagimliliklar

```
numpy
scipy
matplotlib
scikit-learn
h5py
fastapi
uvicorn
websockets
pyyaml
pyserial       # donanim icin (simdilik opsiyonel)
pytest
```

---

## Mevcut Durum

- [x] signal_generator.py — 3 sinyal tipi (tek, coklu, chirp)
- [x] fft_processor.py — DC blok + 4 pencere + FFT + hiz
- [x] cfar.py — CA/OS/GO-CFAR + kenar isleme + kumeleme
- [x] kalman.py — KF + EKF + adaptive Q + fading memory
- [x] tracker.py — NN association + coasting state + ID koruma
- [x] classifier.py — spektral + temporal feature, %97.5 dogruluk
- [x] visualizer.py — 4 panel dashboard
- [x] live_dashboard.py — gercek zamanli animasyon
- [x] websocket_server.py — FastAPI + WebSocket + CORS
- [x] data_logger.py — HDF5 kayit/playback
- [x] main.py — 3 mod (sim/playback/serve) + config entegrasyonu
- [x] config.yaml + config.py — merkezi konfigürasyon
- [x] static/index.html — web dashboard
- [x] tests/ — 94 unit test (tumu geciyor)
- [ ] serial_reader.py — donanim bekleniyor
