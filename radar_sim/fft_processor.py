# fft_processor.py — FFT isleme ve Doppler -> hiz donusumu

import numpy as np
from scipy.signal import butter, filtfilt
from signal_generator import C, F_0, F_S, N, velocity_from_doppler


def apply_dc_block(
    signal: np.ndarray,
    cutoff_hz: float = 30.0,
    fs: int = F_S,
    order: int = 4,
) -> np.ndarray:
    """DC ve dusuk frekanslari bloklar (high-pass filtre).

    Butterworth high-pass filtre ile DC ofseti ve statik clutter'i
    keser. filtfilt kullanarak sifir faz kaymasi saglar.

    Parameters
    ----------
    signal : np.ndarray
        Ham zaman domeni sinyali.
    cutoff_hz : float
        Kesim frekansi (Hz). Bunun altindaki frekanslar bastilir.
    fs : int
        Ornekleme frekansi (Hz).
    order : int
        Butterworth filtre derecesi.

    Returns
    -------
    np.ndarray
        High-pass filtrelenmis sinyal.
    """
    nyq = fs / 2.0
    normalized_cutoff = cutoff_hz / nyq
    b, a = butter(order, normalized_cutoff, btype="high")
    return filtfilt(b, a, signal)


def apply_window(signal: np.ndarray, window_type: str = "hann") -> np.ndarray:
    """Sinyale pencere fonksiyonu uygular.

    Spektral sizintiyi (spectral leakage) azaltmak icin
    FFT oncesi pencere uygulanir.

    Parameters
    ----------
    signal : np.ndarray
        Ham zaman domeni sinyali.
    window_type : str
        Pencere tipi: "hann", "hamming", "blackman", "rectangular".

    Returns
    -------
    np.ndarray
        Pencerelenmis sinyal.
    """
    n = len(signal)
    windows = {
        "hann": np.hanning(n),
        "hamming": np.hamming(n),
        "blackman": np.blackman(n),
        "rectangular": np.ones(n),
    }
    if window_type not in windows:
        raise ValueError(f"Bilinmeyen pencere tipi: {window_type}. "
                         f"Secenekler: {list(windows.keys())}")
    return signal * windows[window_type]


def compute_fft(signal: np.ndarray, fs: int = F_S) -> tuple[np.ndarray, np.ndarray]:
    """Sinyalin FFT'sini hesaplar, frekans ekseni ile birlikte dondurur.

    Yalnizca pozitif frekanslar (tek tarafli spektrum) dondurulur.

    Parameters
    ----------
    signal : np.ndarray
        Zaman domeni sinyali.
    fs : int
        Ornekleme frekansi (Hz).

    Returns
    -------
    freqs : np.ndarray
        Pozitif frekans ekseni (Hz).
    magnitude : np.ndarray
        FFT buyukluk spektrumu (normalize).
    """
    n = len(signal)
    fft_raw = np.fft.rfft(signal)
    magnitude = (2.0 / n) * np.abs(fft_raw)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, magnitude


def compute_power_spectrum(signal: np.ndarray, fs: int = F_S) -> tuple[np.ndarray, np.ndarray]:
    """Guc spektrumunu dB cinsinden hesaplar.

    P(f) = 10 * log10(|X(f)|^2)

    Parameters
    ----------
    signal : np.ndarray
        Zaman domeni sinyali.
    fs : int
        Ornekleme frekansi (Hz).

    Returns
    -------
    freqs : np.ndarray
        Pozitif frekans ekseni (Hz).
    power_db : np.ndarray
        Guc spektrumu (dB).
    """
    freqs, magnitude = compute_fft(signal, fs)
    power = magnitude ** 2
    power_db = 10.0 * np.log10(power + 1e-12)  # log(0) korunmasi
    return freqs, power_db


def detect_peak_frequency(freqs: np.ndarray, magnitude: np.ndarray) -> float:
    """Spektrumdaki en yuksek tepe frekansini bulur.

    Parameters
    ----------
    freqs : np.ndarray
        Frekans ekseni (Hz).
    magnitude : np.ndarray
        Buyukluk spektrumu.

    Returns
    -------
    float
        Tepe frekansi (Hz).
    """
    peak_idx = np.argmax(magnitude[1:]) + 1  # DC bilesenini atla
    return freqs[peak_idx]


def frequency_to_velocity(freqs: np.ndarray) -> np.ndarray:
    """Frekans eksenini hiz eksenine donusturur.

    Parameters
    ----------
    freqs : np.ndarray
        Frekans ekseni (Hz).

    Returns
    -------
    np.ndarray
        Hiz ekseni (m/s).
    """
    return np.array([velocity_from_doppler(f) for f in freqs])


def process_frame(
    signal: np.ndarray,
    fs: int = F_S,
    window_type: str = "hann",
    dc_block: bool = True,
) -> dict:
    """Tek bir sinyal cercevesini bastan sona isler.

    Pipeline: [dc_block] -> pencere -> FFT -> guc spektrumu -> tepe tespit -> hiz

    Parameters
    ----------
    signal : np.ndarray
        Ham zaman domeni sinyali (bir cerceve).
    fs : int
        Ornekleme frekansi (Hz).
    window_type : str
        Pencere tipi.
    dc_block : bool
        DC bloklama (high-pass filtre) uygulansın mi. Varsayilan acik.

    Returns
    -------
    dict
        freqs        : frekans ekseni (Hz)
        magnitude    : buyukluk spektrumu
        power_db     : guc spektrumu (dB)
        velocities   : hiz ekseni (m/s)
        peak_freq    : tepe frekansi (Hz)
        peak_velocity: tepe hizi (m/s)
    """
    filtered = apply_dc_block(signal, fs=fs) if dc_block else signal
    windowed = apply_window(filtered, window_type)
    freqs, magnitude = compute_fft(windowed, fs)
    power_db = 10.0 * np.log10(magnitude ** 2 + 1e-12)
    peak_freq = detect_peak_frequency(freqs, magnitude)
    peak_velocity = velocity_from_doppler(peak_freq)
    velocities = frequency_to_velocity(freqs)

    return {
        "freqs": freqs,
        "magnitude": magnitude,
        "power_db": power_db,
        "velocities": velocities,
        "peak_freq": peak_freq,
        "peak_velocity": peak_velocity,
    }


if __name__ == "__main__":
    from signal_generator import (
        generate_signal,
        generate_multi_target,
        generate_chirp,
        doppler_frequency,
    )

    # --- Tek hedef ---
    v_true = 5.0
    t, sig = generate_signal(velocity=v_true, duration=N / F_S, snr_db=30.0)
    result = process_frame(sig)
    print("=== Tek Hedef (v=5.0 m/s) ===")
    print(f"Beklenen f_d : {doppler_frequency(v_true):.2f} Hz")
    print(f"Tespit f_d   : {result['peak_freq']:.2f} Hz")
    print(f"Tespit hiz   : {result['peak_velocity']:.4f} m/s")
    print(f"Hata         : {abs(v_true - result['peak_velocity']):.4f} m/s")

    # --- Coklu hedef ---
    velocities = [1.4, 5.0, 10.0]
    t, sig = generate_multi_target(velocities=velocities, duration=N / F_S, snr_db=30.0)
    result = process_frame(sig)
    print(f"\n=== Coklu Hedef (v={velocities}) ===")
    print(f"En guclu tepe: {result['peak_freq']:.2f} Hz -> {result['peak_velocity']:.4f} m/s")

    # --- Pencere karsilastirmasi ---
    t, sig = generate_signal(velocity=5.0, duration=N / F_S, snr_db=20.0)
    print("\n=== Pencere Karsilastirmasi (v=5.0 m/s, SNR=20 dB) ===")
    for wtype in ["rectangular", "hann", "hamming", "blackman"]:
        res = process_frame(sig, window_type=wtype)
        print(f"  {wtype:<14} -> tepe: {res['peak_velocity']:.4f} m/s, "
              f"hata: {abs(5.0 - res['peak_velocity']):.4f} m/s")
