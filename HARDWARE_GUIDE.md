# Donanim Entegrasyon Rehberi
**Hedef kitle:** Gomulu sistemler gelistiricisi (Huseyin)
**Son guncelleme:** 2026-04-01

---

## 1. Projenin Genel Gorunumu

Bu yazilim, HB100 Doppler radar modulunden gelen ham ADC verisini alip
hedef tespit, takip ve siniflandirma yapan bir pipeline. Su an sentetik
veriyle calisiyor. Donanim geldiginde **sadece veri kaynagi degisecek**,
geri kalan pipeline ayni kalacak.

```
[STM32 + HB100]                 [Bu Yazilim]
                    UART
  ADC okuma  ─────────────>  serial_reader.py ──> FFT ──> CFAR ──> Tracker ──> Siniflandirma
  20 kHz, 12-bit               (henuz yazilmadi)         |                          |
                                                         v                          v
                                                    WebSocket/Dashboard        JSON cikti
```

---

## 2. Yazilimin Beklentileri — STM32 Firmware'den Ne Geliyor?

### 2.1 Veri Formati

Yazilim su anda `signal_generator.py` ile sentetik sinyal uretiyor.
Donanim geldiginde bunun yerini `serial_reader.py` alacak.

**Beklenen veri:**
- **Kaynak:** HB100 Doppler radar modulu + op-amp + STM32 ADC
- **Ornekleme hizi:** 20.000 Hz (f_s = 20 kHz)
- **Cozunurluk:** 12-bit ADC (0-4095 arasi tamsayi)
- **Frame boyutu:** 2048 ornek (N = 2048) — bir FFT penceresi
- **Format:** Her ornek 2 byte (uint16, little-endian)
- **Iletim:** Bir frame = 2048 x 2 = 4096 byte

### 2.2 UART Protokolu (Onerilen)

```
Frame yapisi:
[HEADER] [DATA] [CHECKSUM]

HEADER:    0xAA 0x55          (2 byte — frame baslangic isaretcisi)
DATA:      2048 x uint16_LE   (4096 byte — ham ADC ornekleri)
CHECKSUM:  uint16_LE          (2 byte — DATA'nin XOR checksum'i)

Toplam: 4100 byte/frame
```

**Baudrate hesabi:**
- Frame suresi = N / f_s = 2048 / 20000 = 0.1024 saniye
- Frame basi veri = 4100 byte = 32800 bit
- Minimum baudrate = 32800 / 0.1024 = ~320 kbps
- **Onerilen: 460800 baud** (guvenli marin ile)

### 2.3 Zamanlama

```
        |<--- 102.4 ms --->|<--- 102.4 ms --->|
Frame:  |     Frame 0      |     Frame 1      |  ...
ADC:    |====2048 ornek====|====2048 ornek====|
UART:   |---gonder---------|---gonder---------|
```

- ADC surekli ornekler (DMA ile circular buffer onerisi)
- Her 2048 ornek tamamlandiginda UART ile gonder
- Frame arasi bosluk olmasin — surekli veri akisi

---

## 3. Fiziksel Parametreler

### 3.1 HB100 Radar Modulu

| Parametre | Deger |
|---|---|
| Tasiyi frekans (f_0) | 10.525 GHz |
| Cikis sinyali | IF (Intermediate Frequency) — Doppler kaymasi |
| Cikis genlik | ~50-100 mVpp (op-amp ile yukseltilmeli) |
| Algilama mesafesi | ~5-20 m (hedef buyuklugune bagli) |
| Anten kazanci | ~8 dBi |

### 3.2 Doppler Fizigi

```
Doppler frekansi:  f_d = (2 * v * f_0) / c
Hiz denklemi:      v = (f_d * c) / (2 * f_0)
```

| Hedef | Hiz (m/s) | Doppler (Hz) |
|---|---|---|
| Duran | 0 | 0 |
| Yuruyen insan | 1.4 | ~98 |
| Kosan insan | 5.0 | ~351 |
| Bisiklet | 10.0 | ~702 |
| Arac (50 km/h) | 13.9 | ~977 |
| Drone | 2-15 | 140-1054 |

**Nyquist siniri:** f_s/2 = 10.000 Hz → maksimum olculebilir hiz = ~142 m/s
Bu, beklenen tum hedefler icin fazlasiyla yeterli.

### 3.3 ADC Gereksinimleri

- **Ornekleme hizi:** 20 kHz (timer interrupt veya DMA)
- **Cozunurluk:** 12-bit yeterli (SNR siniri radardan gelir, ADC'den degil)
- **Giris gerilimi:** 0-3.3V (STM32 ADC referansi)
- **Op-amp devresi:** HB100 cikisini 0-3.3V araligina yukseltmeli ve offset eklemeli

**Op-amp onerisi:**
```
HB100 IF cikis (~50mVpp, DC merkezli)
       |
  [Yukseltme: kazanc ~30-50x]
       |
  [DC Offset: +1.65V (Vcc/2)]
       |
  [Anti-aliasing LPF: 8 kHz kesim]
       |
  STM32 ADC Pin
```

Anti-aliasing filtresi kritik: 10 kHz ustundeki frekanslari kesmeli (Nyquist = 10 kHz).
Basit 2. derece RC low-pass yeterli: R=2kOhm, C=10nF → f_c = 8 kHz.

---

## 4. serial_reader.py — Yazilim Tarafindaki Entegrasyon Noktasi

Bu dosya henuz yazilmadi. Asagidaki arayuze uyumlu olmali:

```python
class SerialReader:
    """STM32'den UART uzerinden ADC frame'leri okur.

    signal_generator.generate_signal() ile ayni ciktiyi uretir:
    (t, signal) tuple'i — boylece pipeline'in gerisi degismez.
    """

    def __init__(self, port="COM3", baudrate=460800, frame_size=2048):
        ...

    def read_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Bir frame (2048 ornek) okur.

        Returns
        -------
        t : np.ndarray
            Zaman ekseni (saniye).
        signal : np.ndarray
            ADC ornekleri (float, -1.0 ile 1.0 arasi normalize).
        """
        ...

    def close(self):
        ...
```

**Normalizasyon:** ADC 0-4095 arasi tamsayi verir. Yazilim bunu -1.0 ile +1.0
arasina normalize eder:
```python
signal_float = (adc_values - 2048) / 2048.0
```

---

## 5. Pipeline Detaylari — Veriye Ne Oluyor?

STM32'den gelen ham veri su adimlardan gecer:

### Adim 1: DC Bloklama (fft_processor.py)
```
Ham sinyal → 4. derece Butterworth high-pass (30 Hz) → DC ofset ve
statik yansimalar kaldirilir
```
STM32'de DC offset varsa (ADC ortalama != 0) bu adim halleder.

### Adim 2: Pencereleme (fft_processor.py)
```
Filtrelenmis sinyal → Hann penceresi → spektral sizinti azalir
```

### Adim 3: FFT (fft_processor.py)
```
Pencerlenmis sinyal → 2048-nokta FFT → frekans + buyukluk spektrumu
Cikti: 1025 bin (0 Hz - 10 kHz), her bin = 9.77 Hz = 0.14 m/s
```

### Adim 4: CFAR Tespit (cfar.py)
```
Guc spektrumu → CA-CFAR (veya OS/GO) → dinamik esik → tespit indeksleri
Her tespit = bir potansiyel hedef, frekans → hiz donusumu yapilir
```
Uc CFAR algoritmasi var:
- **CA-CFAR**: Temel, referans hucrelerinin ortalamasi
- **OS-CFAR**: Coklu hedefte daha iyi
- **GO-CFAR**: Clutter kenarinda daha iyi

### Adim 5: Hedef Takibi (tracker.py + kalman.py)
```
Tespitler → Nearest Neighbor association → Kalman Filter guncelleme
Her hedef bir "track" — benzersiz ID, konum, hiz tahmini
```
Track durumlari: tentative → confirmed → coasting → deleted
- **Coasting**: Hedef gecici kaybolursa track ID korunur (15 frame'e kadar)
- **Adaptive Q**: Kalman Filter manevra aninda surec gurultusunu otomatik arttirir

### Adim 6: Siniflandirma (classifier.py)
```
Spektral feature'lar (7) + temporal feature'lar (5) → Random Forest → sinif tahmini
Siniflar: insan, drone, kus, arac
Dogruluk: %97.5 (sentetik veri uzerinde)
```

### Adim 7: Cikti
- **WebSocket**: JSON formatinda gercek zamanli track verisi
- **HDF5 Log**: Ham sinyal + spektrum + track bilgisi
- **Dashboard**: PPI + B-Scope + spektrum + track gecmisi

---

## 6. Haberlesme Protokolu — Proje 2 Entegrasyonu

Yazilimin ciktisi (websocket veya dogrudan fonksiyon cagrisi):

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

| Alan | Tip | Birim | Aciklama |
|---|---|---|---|
| track_id | int | — | Benzersiz hedef ID (degismez) |
| azimuth | float | derece | Aci (su an 0 — pan-tilt lazim) |
| range | float | m | Mesafe (su an Doppler proxy) |
| velocity | float | m/s | Radyal hiz |
| classification | string | — | insan/drone/kus/arac |
| confidence | float | 0-1 | Siniflandirma guveni |
| timestamp | float | epoch s | Unix zamani |

**Not:** CW radar gercek range olcemez. Range icin FMCW'ye gecis veya
ikinci bir sensor (ultrasonik, lidar) gerekir. Su anki "range" degeri
Doppler hizina dayali bir proxy.

---

## 7. Kalibrasyon — Donanim Geldiginde Yapilacaklar

### 7.1 ADC Kalibrasyon
1. Radar kapatik halde (hedef yok) 10 saniye veri kaydet
2. DC ofset ve gurultu tabanini olc
3. `config.yaml`'da `dc_block_cutoff_hz` ayarla (varsayilan 30 Hz)

### 7.2 CFAR Kalibrasyon
1. Bilinen mesafede bilinen hizda hedef koy (orn. yuruyenperson)
2. `python main.py sim --targets 1.4 --snr 20 --frames 100` ile benchmark al
3. Tespit orani %95'in altindaysa `config.yaml`'da `bias_db` dusur
4. False alarm coksa `bias_db` yukselt

### 7.3 Siniflandirici Yeniden Egitim
Sentetik veriyle egitildi. Gercek veriyle yeniden egitmek icin:
1. Her siniftan (drone, insan, kus, arac) 50+ ornek topla
2. `data_logger.py` ile HDF5'e kaydet
3. Feature extraction + model egitimi scripti yaz

### 7.4 config.yaml Parametre Ayari
```yaml
signal:
  sample_rate: 20000        # ADC ornekleme hizi
  dc_block_cutoff_hz: 30.0  # ortama gore ayarla (RF karisma varsa yukselt)

cfar:
  bias_db: 12.0             # tespit hassasiyeti
  num_guard: 4              # hedef bant genisligine gore
  num_ref: 16               # ortam gurultusune gore

kalman:
  process_noise_std: 1.0    # hedef manevra kabiliyetine gore
  measurement_noise_std: 0.5 # ADC gurultusune gore

tracker:
  gate_distance: 5.0        # olcum gurultusune gore
  coast_misses: 15          # gecici kayip toleransi
```

---

## 8. STM32 Firmware Kontrol Listesi

Asagidakilerin firmware'de implemente edilmesi gerekiyor:

- [ ] ADC 20 kHz ornekleme (Timer + DMA)
- [ ] Circular buffer (2048 ornek)
- [ ] Frame tamamlandiginda UART gonderimi
- [ ] Frame baslik (0xAA 0x55) ve checksum
- [ ] Baudrate 460800
- [ ] LED/pin toggle ile frame zamanlama dogrulama
- [ ] Op-amp devresi: HB100 IF → 0-3.3V, anti-aliasing LPF

### Opsiyonel ama onerilen:
- [ ] Frame numarasi (uint32, artan) — kayip frame tespiti
- [ ] ADC overflow/underflow kontrol
- [ ] Seri komut arayuzu (ornekleme hizi degistirme, kalibrasyon modu)

---

## 9. Test Proseduru — Entegrasyon Dogrulama

### Test 1: Veri Akisi
1. STM32'yi PC'ye bagla
2. `python -c "import serial; s=serial.Serial('COM3', 460800); print(s.read(4100).hex()[:20])"`
3. Beklenen: `aa55` ile baslayan 4100 byte

### Test 2: Sinyal Kalitesi
1. HB100 onune ~2 m mesafede elde sallanir
2. Yazilimda `python main.py sim` yerine serial_reader ile calis
3. FFT spektrumunda ~1-2 m/s'de tepe gorunmeli

### Test 3: Tam Pipeline
1. Drone veya model araba kullan
2. `python main.py serve` ile WebSocket baslat
3. Tarayicide `localhost:8000` ac
4. Hedef PPI'da gorunuyor mu, track ID stabil mi, sinif dogru mu kontrol et

---

## 10. Dosya Yapisi Ozeti

```
radar_sim/
├── config.yaml            ← PARAMETRELERI BURADAN DEGISTIR
├── config.py              ← config yukleyici
├── main.py                ← ana giris noktasi (sim/playback/serve)
├── signal_generator.py    ← sentetik veri (donanim gelince devre disi)
├── serial_reader.py       ← [YAZILACAK] STM32 UART veri okuyucu
├── fft_processor.py       ← DC blok + pencere + FFT + hiz donusumu
├── cfar.py                ← hedef tespit (CA/OS/GO-CFAR)
├── kalman.py              ← Kalman Filter + EKF (adaptive Q)
├── tracker.py             ← coklu hedef yonetimi (coasting destekli)
├── classifier.py          ← ML siniflandirma (spektral + temporal)
├── visualizer.py          ← matplotlib radar ekrani
├── live_dashboard.py      ← canli animasyonlu dashboard
├── websocket_server.py    ← FastAPI WebSocket sunucu
├── data_logger.py         ← HDF5 kayit/playback
├── static/index.html      ← web dashboard
└── tests/                 ← 94 unit test
    ├── test_signal_generator.py
    ├── test_fft_processor.py
    ├── test_cfar.py
    ├── test_kalman.py
    ├── test_tracker.py
    └── test_config.py
```

---

## 11. Sikca Sorulan Sorular

**S: CW radarla mesafe olculebilir mi?**
H: Hayir. CW radar sadece hiz olcer (Doppler). Mesafe icin FMCW gerekir veya harici sensor kullanilir.

**S: Ornekleme hizi neden 20 kHz?**
H: Nyquist: f_s/2 = 10 kHz → max Doppler = 10 kHz → max hiz ~142 m/s. Beklenen hedefler icin fazlasiyla yeterli. Daha dusuk f_s olabilir ama marin iyi.

**S: FFT boyutu neden 2048?**
H: Frekans cozunurlugu: df = f_s/N = 20000/2048 = 9.77 Hz → hiz cozunurlugu = 0.14 m/s. Yeterli hassasiyet. 4096'ya cikmak cozunurlugu 2x arttirir ama gecikmeyi de 2x arttirir.

**S: Donanim geldiginde hangi dosyalar degisecek?**
H: Sadece `serial_reader.py` yazilacak. `main.py`'de veri kaynagi `signal_generator` yerine `serial_reader` olacak. Geri kalan pipeline ayni.

**S: Pan-tilt aci verisi nasil entegre edilecek?**
H: STM32'den frame verisiyle birlikte aci bilgisi (azimuth, elevation) gonderilecek. `serial_reader.py`'de parse edilecek, tracker'a aktarilacak. Protokole 2 x float32 (8 byte) eklenmesi yeterli.
