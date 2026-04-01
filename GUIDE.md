# Radar Sim — Kullanim Rehberi

## Kurulum

```bash
cd radar_sim
pip install -r ../requirements.txt
```

Veya tek tek:
```bash
pip install numpy scipy matplotlib scikit-learn h5py fastapi uvicorn websockets pyyaml pyserial pytest
```

---

## 1. Merkezi Konfigürasyon

Tum ayarlanabilir parametreler `config.yaml` dosyasinda:

```bash
# Parametreleri duzenle
notepad config.yaml     # Windows
nano config.yaml        # Linux/Mac
```

Config'den Python'da okuma:
```python
from config import load_config, get

cfg = load_config()                          # tum config
bias = get("cfar", "bias_db")               # tek deger
tracker_cfg = get("tracker")                 # tum bolum
```

Config dosyasi yoksa veya pyyaml kurulu degilse hardcoded varsayilanlar kullanilir.

---

## 2. Modulleri Tek Tek Test Etme

Her modul `__main__` blogu icerir:

```bash
cd radar_sim

python signal_generator.py      # Doppler donusum + sinyal uretimi
python fft_processor.py         # FFT + pencere karsilastirmasi
python cfar.py                  # CA/OS/GO-CFAR karsilastirmasi
python kalman.py                # KF + EKF yakinsama testi
python tracker.py               # Coklu hedef takibi (coasting dahil)
python classifier.py            # Egitim + cross-val + confusion matrix
python visualizer.py            # Dashboard PNG (radar_dashboard.png)
python data_logger.py           # HDF5 kayit + playback
```

---

## 3. Tam Pipeline (main.py)

### Simulasyon Modu

```bash
# Varsayilan: 3 hedef (1.4, 5.0, 10.0 m/s), 30 frame, SNR=25 dB
python main.py sim

# Ozel parametreler
python main.py sim --targets 2.0 8.0 15.0 --snr 30 --frames 100

# Dashboard PNG olustur
python main.py sim --targets 5.0 10.0 --frames 20 --visualize

# Siniflandirma kapali (daha hizli)
python main.py sim --targets 5.0 --frames 10 --no-classify

# Loglama kapali
python main.py sim --no-log
```

Cikti:
- Konsola frame-frame ilerleme ve FPS
- `logs/session_YYYYMMDD_HHMMSS.h5` (--no-log yoksa)
- `radar_dashboard.png` (--visualize varsa)

### Playback Modu

```bash
python main.py playback logs/session_20260401_120000.h5
```

### WebSocket Sunucusu

```bash
python main.py serve
```

Tarayicida `http://localhost:8000` ac — canli radar dashboard.

Endpointler:
- `GET /` — Web dashboard (HTML)
- `GET /health` — saglik kontrolu
- `GET /status` — aktif track ozeti (JSON)
- `WS /ws/radar` — gercek zamanli veri akisi

WebSocket client ornegi (Python):
```python
import asyncio, websockets, json

async def listen():
    async with websockets.connect("ws://localhost:8000/ws/radar") as ws:
        await ws.send(json.dumps({"velocities": [3.0, 7.0], "snr_db": 25.0}))
        for _ in range(10):
            data = json.loads(await ws.recv())
            print(f"Frame: {data['num_tracks']} track")
            for tr in data["tracks"]:
                print(f"  T{tr['track_id']}: v={tr['velocity']} m/s")

asyncio.run(listen())
```

### Canli Dashboard (matplotlib)

```bash
python live_dashboard.py                          # varsayilan senaryo
python live_dashboard.py --senaryo yogun          # 5 hedef, dusuk SNR
python live_dashboard.py --senaryo hizli --hiz 200  # yavas animasyon
```

---

## 4. Unit Testler

```bash
# Tum testleri calistir (94 test)
python -m pytest tests/ -v

# Modul bazli
python -m pytest tests/test_signal_generator.py -v
python -m pytest tests/test_fft_processor.py -v
python -m pytest tests/test_cfar.py -v
python -m pytest tests/test_kalman.py -v
python -m pytest tests/test_tracker.py -v
python -m pytest tests/test_config.py -v

# Belirli sinif veya test
python -m pytest tests/test_kalman.py::TestAdaptiveQ -v
python -m pytest tests/test_tracker.py::TestCoastingBasic -v
```

---

## 5. Modulleri Import Ederek Kullanma

```python
import numpy as np
from signal_generator import generate_signal, generate_multi_target, F_S, N
from fft_processor import apply_dc_block, apply_window, compute_fft, process_frame
from cfar import ca_cfar, cluster_detections
from kalman import KalmanFilter, ExtendedKalmanFilter
from tracker import Tracker
from classifier import DopplerClassifier, build_dataset, extract_temporal_features

# Sinyal uret + DC bloklama + FFT
t, sig = generate_signal(velocity=5.0, duration=N/F_S, snr_db=25.0)
sig = apply_dc_block(sig)
result = process_frame(sig, dc_block=False)  # zaten uyguladik
print(f"Tepe hiz: {result['peak_velocity']:.2f} m/s")

# CFAR tespit
power = result["magnitude"] ** 2
dets, thresh = ca_cfar(power, bias_db=12.0)
peaks = cluster_detections(dets, power)
print(f"Tespit: {len(peaks)} hedef")
```

---

## 6. Parametre Referansi

Tum parametreler `config.yaml`'dan yonetilir:

| Bolum | Parametre | Varsayilan | Etkisi |
|---|---|---|---|
| signal | `dc_block_enabled` | true | DC bloklama acik/kapali |
| signal | `dc_block_cutoff_hz` | 30.0 | High-pass kesim frekansi |
| signal | `window` | "hann" | FFT pencere tipi |
| cfar | `type` | "ca" | CFAR algoritmasi (ca/os/go) |
| cfar | `bias_db` | 12.0 | Yuksek = az false alarm, kacirma riski |
| cfar | `num_guard` | 4 | Koruma hucresi sayisi |
| cfar | `num_ref` | 16 | Referans hucresi sayisi |
| kalman | `adaptive` | true | Manevra adaptasyonu |
| kalman | `chi2_threshold` | 3.0 | Dusuk = daha hassas manevra algisi |
| kalman | `adaptive_decay` | 0.8 | Fading memory (0=anlik, 1=sonsuz) |
| tracker | `confirm_hits` | 3 | Onay icin gereken ardisik tespit |
| tracker | `coast_misses` | 15 | Coasting timeout (frame) |
| tracker | `gate_distance` | 5.0 | Association esik mesafesi |
| tracker | `coast_gate_factor` | 2.0 | Coasting genisletme carpani |
| classifier | `n_estimators` | 100 | Random Forest agac sayisi |

---

## 7. Track Yasam Dongusu

```
tentative ──(N hit)──> confirmed ──(miss)──> coasting ──(miss>=15)──> deleted
                           ^                     |
                           +─────(tek hit)───────+
```

- **tentative**: Yeni tespit, henuz onaylanmadi
- **confirmed**: Aktif hedef, olcum aliniyor
- **coasting**: Olcum kaybi — Kalman predict devam eder, olcum bekler
- **deleted**: Track silindi

Coasting sayesinde gecici kayiplarda track ID korunur.

---

## 8. Bilinen Sinirlamalar

- **CW radar**: Range olcumu yok — "range" aslinda Doppler hiz proxy'si
- **1D**: Azimut yok — pan-tilt mekanik entegrasyonu bekleniyor
- **Siniflandirma**: Egitim verisi sentetik, gercek veriyle yeniden egitilmeli
- **serial_reader.py**: Henuz yazilmadi — donanim (STM32 + HB100) bekleniyor
