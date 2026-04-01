# cfar.py — CFAR (Constant False Alarm Rate) hedef tespit algoritmalari

import numpy as np


def ca_cfar(
    signal: np.ndarray,
    num_guard: int = 4,
    num_ref: int = 16,
    bias_db: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell Averaging CFAR.

    Her hucre icin sol ve sag referans hucrelerinin ortalamasindan
    dinamik esik hesaplar. Temel CFAR yontemi.

    Parameters
    ----------
    signal : np.ndarray
        Guc spektrumu (lineer, dB degil).
    num_guard : int
        Test hucresinin her iki yanindaki koruma hucresi sayisi.
    num_ref : int
        Her iki yandaki referans hucresi sayisi.
    bias_db : float
        Esik ustu sabit ofset (dB). Yuksek = daha az false alarm.

    Returns
    -------
    detections : np.ndarray
        Tespit edilen hucrelerin indeksleri.
    threshold : np.ndarray
        Her hucre icin hesaplanan esik degeri.
    """
    n = len(signal)
    threshold = np.zeros(n)
    bias_linear = 10.0 ** (bias_db / 10.0)
    half_window = num_guard + num_ref

    # Ana bolge: tam simetrik pencere
    for i in range(half_window, n - half_window):
        left = signal[i - half_window: i - num_guard]
        right = signal[i + num_guard + 1: i + half_window + 1]
        ref_mean = np.mean(np.concatenate([left, right]))
        threshold[i] = ref_mean * bias_linear

    # Kenar bolgesi: tek tarafli referans, +3 dB ek bias (az referans telafisi)
    # DC'yi atla (indeks 0), num_guard+1'den basla
    edge_bias = bias_linear * 4.0  # +6 dB ek (az referans telafisi)
    for i in range(num_guard + 1, half_window):
        right = signal[i + num_guard + 1: i + half_window + 1]
        if len(right) > 0:
            threshold[i] = np.mean(right) * edge_bias
    for i in range(n - half_window, n - num_guard):
        left = signal[i - half_window: i - num_guard]
        if len(left) > 0:
            threshold[i] = np.mean(left) * edge_bias

    detections = np.where(signal > threshold)[0]
    # DC + Nyquist kenar binlerini disla (ilk num_guard ve son num_guard)
    detections = detections[(detections > num_guard) & (detections < n - num_guard)]

    return detections, threshold


def os_cfar(
    signal: np.ndarray,
    num_guard: int = 4,
    num_ref: int = 16,
    k: int = 12,
    bias_db: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ordered Statistic CFAR.

    Referans hucrelerini siralar ve k'inci en buyuk degeri esik
    olarak kullanir. Coklu hedef ortaminda CA-CFAR'dan daha
    dayaniklidir (hedef maskelemeye karsi direncli).

    Parameters
    ----------
    signal : np.ndarray
        Guc spektrumu (lineer).
    num_guard : int
        Koruma hucresi sayisi (her yan).
    num_ref : int
        Referans hucresi sayisi (her yan).
    k : int
        Siralama indeksi (1-indexed). Toplam referans = 2*num_ref,
        k genelde 3/4 * 2*num_ref civarinda secilir.
    bias_db : float
        Esik ofseti (dB).

    Returns
    -------
    detections : np.ndarray
        Tespit edilen hucre indeksleri.
    threshold : np.ndarray
        Hesaplanan esik degerleri.
    """
    n = len(signal)
    threshold = np.zeros(n)
    bias_linear = 10.0 ** (bias_db / 10.0)
    half_window = num_guard + num_ref
    total_ref = 2 * num_ref

    if k > total_ref:
        raise ValueError(f"k ({k}) toplam referans hucresi sayisindan ({total_ref}) buyuk olamaz.")

    for i in range(half_window, n - half_window):
        left = signal[i - half_window: i - num_guard]
        right = signal[i + num_guard + 1: i + half_window + 1]
        ref_cells = np.concatenate([left, right])
        sorted_ref = np.sort(ref_cells)
        threshold[i] = sorted_ref[k - 1] * bias_linear

    # Kenar bolgesi: tek tarafli referans, +3 dB ek bias
    edge_bias = bias_linear * 2.0
    for i in range(num_guard + 1, half_window):
        right = signal[i + num_guard + 1: i + half_window + 1]
        k_eff = min(k, len(right))
        if k_eff > 0:
            sorted_ref = np.sort(right)
            threshold[i] = sorted_ref[k_eff - 1] * edge_bias
    for i in range(n - half_window, n - num_guard):
        left = signal[i - half_window: i - num_guard]
        k_eff = min(k, len(left))
        if k_eff > 0:
            sorted_ref = np.sort(left)
            threshold[i] = sorted_ref[k_eff - 1] * edge_bias

    detections = np.where(signal > threshold)[0]
    detections = detections[(detections > num_guard) & (detections < n - num_guard)]

    return detections, threshold


def go_cfar(
    signal: np.ndarray,
    num_guard: int = 4,
    num_ref: int = 16,
    bias_db: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Greatest Of CFAR.

    Sol ve sag referans ortalamalarinin buyugunu esik olarak alir.
    Clutter kenari (clutter edge) senaryolarinda CA-CFAR'a gore
    daha az false alarm uretir.

    Parameters
    ----------
    signal : np.ndarray
        Guc spektrumu (lineer).
    num_guard : int
        Koruma hucresi sayisi (her yan).
    num_ref : int
        Referans hucresi sayisi (her yan).
    bias_db : float
        Esik ofseti (dB).

    Returns
    -------
    detections : np.ndarray
        Tespit edilen hucre indeksleri.
    threshold : np.ndarray
        Hesaplanan esik degerleri.
    """
    n = len(signal)
    threshold = np.zeros(n)
    bias_linear = 10.0 ** (bias_db / 10.0)
    half_window = num_guard + num_ref

    for i in range(half_window, n - half_window):
        left = signal[i - half_window: i - num_guard]
        right = signal[i + num_guard + 1: i + half_window + 1]
        left_mean = np.mean(left)
        right_mean = np.mean(right)
        threshold[i] = max(left_mean, right_mean) * bias_linear

    # Kenar bolgesi: tek tarafli referans, +3 dB ek bias
    edge_bias = bias_linear * 2.0
    for i in range(num_guard + 1, half_window):
        right = signal[i + num_guard + 1: i + half_window + 1]
        if len(right) > 0:
            threshold[i] = np.mean(right) * edge_bias
    for i in range(n - half_window, n - num_guard):
        left = signal[i - half_window: i - num_guard]
        if len(left) > 0:
            threshold[i] = np.mean(left) * edge_bias

    detections = np.where(signal > threshold)[0]
    detections = detections[(detections > num_guard) & (detections < n - num_guard)]

    return detections, threshold


def cluster_detections(
    detections: np.ndarray,
    signal: np.ndarray,
    min_gap: int = 3,
) -> list[int]:
    """Bitisik tespitleri gruplar, her gruptan tepe indeksini dondurur.

    CFAR ciktisi genelde bir hedef icin birden fazla bitisik hucre
    verir. Bu fonksiyon bunlari tek bir tepe noktasina indirger.

    Parameters
    ----------
    detections : np.ndarray
        CFAR tespit indeksleri.
    signal : np.ndarray
        Orijinal guc spektrumu (tepe secimi icin).
    min_gap : int
        Iki ayri hedef sayilmasi icin gereken minimum indeks farki.

    Returns
    -------
    list[int]
        Her hedef kümesi icin tepe indeksi.
    """
    if len(detections) == 0:
        return []

    clusters = []
    current_cluster = [detections[0]]

    for i in range(1, len(detections)):
        if detections[i] - detections[i - 1] <= min_gap:
            current_cluster.append(detections[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [detections[i]]
    clusters.append(current_cluster)

    peaks = []
    for cluster in clusters:
        cluster_arr = np.array(cluster)
        peak_idx = cluster_arr[np.argmax(signal[cluster_arr])]
        peaks.append(int(peak_idx))

    return peaks


if __name__ == "__main__":
    from signal_generator import generate_signal, generate_multi_target, F_S, N
    from fft_processor import process_frame, compute_fft, apply_window, velocity_from_doppler

    BIAS = 12.0  # dB — false alarm oranini dusurmek icin

    # --- Tek hedef CA-CFAR ---
    print("=== Tek Hedef CA-CFAR (v=5.0 m/s, SNR=30 dB) ===")
    t, sig = generate_signal(velocity=5.0, duration=N / F_S, snr_db=30.0)
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    power = mag ** 2

    dets, thresh = ca_cfar(power, num_guard=4, num_ref=16, bias_db=BIAS)
    peaks = cluster_detections(dets, power)
    print(f"Tespit sayisi (ham): {len(dets)}")
    print(f"Hedef sayisi (kumelenmis): {len(peaks)}")
    for p in peaks:
        print(f"  f={freqs[p]:.2f} Hz -> v={velocity_from_doppler(freqs[p]):.4f} m/s")

    # --- Coklu hedef, uc algoritma karsilastirmasi ---
    velocities = [2.0, 5.0, 10.0]
    print(f"\n=== Coklu Hedef Karsilastirma (v={velocities}, SNR=30 dB) ===")
    t, sig = generate_multi_target(velocities=velocities, duration=N / F_S, snr_db=30.0)
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    power = mag ** 2

    cfar_configs = [
        ("CA-CFAR", ca_cfar, {}),
        ("OS-CFAR", os_cfar, {"k": 24}),
        ("GO-CFAR", go_cfar, {}),
    ]
    for name, cfar_fn, extra in cfar_configs:
        dets, thresh = cfar_fn(power, bias_db=BIAS, **extra)
        peaks = cluster_detections(dets, power)
        v_list = [f"{velocity_from_doppler(freqs[p]):.2f}" for p in peaks]
        print(f"  {name:<10} -> {len(peaks)} hedef: [{', '.join(v_list)}] m/s")
