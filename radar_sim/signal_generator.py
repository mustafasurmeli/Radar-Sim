# signal_generator.py — Sentetik Doppler sinyali üretimi

import numpy as np

# --------------- Fiziksel Sabitler ---------------
C = 299_792_458.0          # ışık hızı (m/s)
F_0 = 10.525e9             # HB100 taşıyıcı frekans (Hz)
F_S = 20_000               # ADC örnekleme hızı (Hz)
N = 2048                   # FFT pencere boyutu (örnek)


def doppler_frequency(velocity: float) -> float:
    """Hızdan Doppler frekansı hesaplar.

    f_d = (2 * v * f_0) / c

    Parameters
    ----------
    velocity : float
        Hedef hızı (m/s). Pozitif = radara yaklaşan.

    Returns
    -------
    float
        Doppler frekans kayması (Hz).
    """
    return (2.0 * velocity * F_0) / C


def velocity_from_doppler(f_d: float) -> float:
    """Doppler frekansından hız hesaplar.

    v = (f_d * c) / (2 * f_0)

    Parameters
    ----------
    f_d : float
        Doppler frekans kayması (Hz).

    Returns
    -------
    float
        Hedef hızı (m/s).
    """
    return (f_d * C) / (2.0 * F_0)


def generate_signal(
    velocity: float,
    duration: float = 0.1,
    fs: int = F_S,
    snr_db: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek hedef için sentetik Doppler sinyali üretir.

    Sinüzoidal sinyal + AWGN (Additive White Gaussian Noise).

    Parameters
    ----------
    velocity : float
        Hedef hızı (m/s).
    duration : float
        Sinyal süresi (saniye).
    fs : int
        Örnekleme frekansı (Hz).
    snr_db : float
        Sinyal-gürültü oranı (dB).

    Returns
    -------
    t : np.ndarray
        Zaman ekseni (saniye).
    signal : np.ndarray
        Gürültülü Doppler sinyali.
    """
    f_d = doppler_frequency(velocity)
    t = np.arange(0, duration, 1.0 / fs)
    clean = np.sin(2.0 * np.pi * f_d * t)

    signal_power = np.mean(clean ** 2)
    noise_std = np.sqrt(signal_power / (10.0 ** (snr_db / 10.0)))
    noise = np.random.normal(0.0, noise_std, len(t))

    return t, clean + noise


def generate_multi_target(
    velocities: list[float],
    duration: float = 0.1,
    fs: int = F_S,
    snr_db: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Birden fazla hedef için bileşik Doppler sinyali üretir.

    Her hedefin sinüsünü toplar, ardından ortak gürültü ekler.

    Parameters
    ----------
    velocities : list[float]
        Hedef hızları listesi (m/s).
    duration : float
        Sinyal süresi (saniye).
    fs : int
        Örnekleme frekansı (Hz).
    snr_db : float
        Sinyal-gürültü oranı (dB).

    Returns
    -------
    t : np.ndarray
        Zaman ekseni (saniye).
    signal : np.ndarray
        Gürültülü bileşik sinyal.
    """
    t = np.arange(0, duration, 1.0 / fs)
    clean = np.zeros_like(t)

    for v in velocities:
        f_d = doppler_frequency(v)
        clean += np.sin(2.0 * np.pi * f_d * t)

    signal_power = np.mean(clean ** 2)
    noise_std = np.sqrt(signal_power / (10.0 ** (snr_db / 10.0)))
    noise = np.random.normal(0.0, noise_std, len(t))

    return t, clean + noise


def generate_chirp(
    v_start: float,
    v_end: float,
    duration: float = 0.1,
    fs: int = F_S,
    snr_db: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """İvmeli hedef için chirp (doğrusal frekans kaymalı) sinyal üretir.

    Frekans, başlangıç Doppler'inden bitiş Doppler'ine doğrusal değişir.
    Anlık faz: phi(t) = 2*pi * (f_start*t + 0.5*chirp_rate*t^2)

    Parameters
    ----------
    v_start : float
        Başlangıç hızı (m/s).
    v_end : float
        Bitiş hızı (m/s).
    duration : float
        Sinyal süresi (saniye).
    fs : int
        Örnekleme frekansı (Hz).
    snr_db : float
        Sinyal-gürültü oranı (dB).

    Returns
    -------
    t : np.ndarray
        Zaman ekseni (saniye).
    signal : np.ndarray
        Gürültülü chirp sinyali.
    """
    f_start = doppler_frequency(v_start)
    f_end = doppler_frequency(v_end)
    chirp_rate = (f_end - f_start) / duration

    t = np.arange(0, duration, 1.0 / fs)
    phase = 2.0 * np.pi * (f_start * t + 0.5 * chirp_rate * t ** 2)
    clean = np.sin(phase)

    signal_power = np.mean(clean ** 2)
    noise_std = np.sqrt(signal_power / (10.0 ** (snr_db / 10.0)))
    noise = np.random.normal(0.0, noise_std, len(t))

    return t, clean + noise


if __name__ == "__main__":
    # --- Doppler dönüşüm testi ---
    test_velocities = [0.0, 1.4, 5.0, 10.0]
    labels = ["durağan", "yürüyen insan", "koşan insan", "bisiklet/araç"]

    print("=== Doppler Dönüşüm Tablosu ===")
    print(f"{'Senaryo':<20} {'v (m/s)':>10} {'f_d (Hz)':>12} {'v_geri (m/s)':>14} {'Hata (m/s)':>12}")
    print("-" * 72)
    for v, label in zip(test_velocities, labels):
        f_d = doppler_frequency(v)
        v_back = velocity_from_doppler(f_d)
        error = abs(v - v_back)
        print(f"{label:<20} {v:>10.2f} {f_d:>12.2f} {v_back:>14.6f} {error:>12.2e}")

    # --- Tek hedef sinyal üretimi ---
    print("\n=== Tek Hedef Sinyali (v=5 m/s, SNR=20 dB) ===")
    t, sig = generate_signal(velocity=5.0, duration=0.05, snr_db=20.0)
    print(f"Örnekleme: {len(t)} örnek, süre: {t[-1]:.4f} s")
    print(f"Sinyal std: {np.std(sig):.4f}, min: {sig.min():.4f}, max: {sig.max():.4f}")

    # --- Çoklu hedef sinyal üretimi ---
    print("\n=== Çoklu Hedef Sinyali (v=[1.4, 5.0, 10.0] m/s, SNR=15 dB) ===")
    t, sig = generate_multi_target(velocities=[1.4, 5.0, 10.0], duration=0.05, snr_db=15.0)
    print(f"Örnekleme: {len(t)} örnek, süre: {t[-1]:.4f} s")
    print(f"Sinyal std: {np.std(sig):.4f}, min: {sig.min():.4f}, max: {sig.max():.4f}")

    # --- Chirp sinyal üretimi (ivmeli hedef) ---
    print("\n=== Chirp Sinyali (v: 2->8 m/s, SNR=20 dB) ===")
    t, sig = generate_chirp(v_start=2.0, v_end=8.0, duration=0.05, snr_db=20.0)
    print(f"Örnekleme: {len(t)} örnek, süre: {t[-1]:.4f} s")
    print(f"Sinyal std: {np.std(sig):.4f}, min: {sig.min():.4f}, max: {sig.max():.4f}")
