# classifier.py — Doppler imzasi tabanli hedef siniflandirma

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from signal_generator import F_S, N, doppler_frequency, generate_signal
from fft_processor import apply_window, compute_fft


# --------------- Hedef Siniflari ---------------
CLASSES = ["insan", "drone", "kus", "arac"]

# Tipik hiz araliklari (m/s)
CLASS_VELOCITY_RANGES = {
    "insan": (0.5, 2.5),
    "drone": (2.0, 15.0),
    "kus":   (3.0, 20.0),
    "arac":  (5.0, 40.0),
}

# Mikro-Doppler bant genisligi — hedef tipine ozgu titresim/kanat cirpmasi
CLASS_MICRO_DOPPLER_BW = {
    "insan": (20.0, 80.0),
    "drone": (100.0, 400.0),
    "kus":   (50.0, 200.0),
    "arac":  (5.0, 30.0),
}

# Temporal hareket patternleri (hiz std, jerk std, yon degisim orani)
CLASS_MOTION_PATTERNS = {
    "insan": {"vel_std": (0.05, 0.2),  "jerk_std": (0.01, 0.05), "dir_change_rate": (0.0, 0.1)},
    "drone": {"vel_std": (0.1, 0.5),   "jerk_std": (0.02, 0.1),  "dir_change_rate": (0.0, 0.15)},
    "kus":   {"vel_std": (0.5, 2.0),   "jerk_std": (0.2, 1.0),   "dir_change_rate": (0.2, 0.5)},
    "arac":  {"vel_std": (0.05, 0.15), "jerk_std": (0.01, 0.03), "dir_change_rate": (0.0, 0.05)},
}

N_SPECTRAL_FEATURES = 7
N_TEMPORAL_FEATURES = 5
N_TOTAL_FEATURES = N_SPECTRAL_FEATURES + N_TEMPORAL_FEATURES


def extract_features(spectrum: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Guc spektrumundan siniflandirma icin ozellik cikarir.

    Parameters
    ----------
    spectrum : np.ndarray
        Buyukluk spektrumu (lineer).
    freqs : np.ndarray
        Frekans ekseni (Hz).

    Returns
    -------
    np.ndarray
        Ozellik vektoru (7 boyut):
        [peak_freq, bandwidth, spectral_entropy,
         spectral_centroid, spectral_std,
         peak_to_mean, num_peaks]
    """
    power = spectrum ** 2
    total_power = np.sum(power) + 1e-12

    peak_idx = np.argmax(spectrum[1:]) + 1
    peak_freq = freqs[peak_idx]

    half_power = spectrum[peak_idx] / np.sqrt(2.0)
    above = np.where(spectrum >= half_power)[0]
    if len(above) >= 2:
        bandwidth = freqs[above[-1]] - freqs[above[0]]
    else:
        bandwidth = 0.0

    p_norm = power / total_power
    p_norm = p_norm[p_norm > 0]
    spectral_entropy = -np.sum(p_norm * np.log2(p_norm)) / (np.log2(len(spectrum)) + 1e-12)

    spectral_centroid = np.sum(freqs * power) / total_power

    spectral_std = np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * power) / total_power)

    mean_power = np.mean(power)
    peak_to_mean = (power[peak_idx] / mean_power) if mean_power > 0 else 0.0

    threshold = 0.1 * spectrum[peak_idx]
    peaks = 0
    in_peak = False
    for val in spectrum[1:]:
        if val >= threshold and not in_peak:
            peaks += 1
            in_peak = True
        elif val < threshold:
            in_peak = False
    num_peaks = float(peaks)

    return np.array([
        peak_freq, bandwidth, spectral_entropy,
        spectral_centroid, spectral_std,
        peak_to_mean, num_peaks,
    ])


def extract_features_around_peak(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    peak_idx: int,
    half_width: int = 40,
) -> np.ndarray:
    """CFAR tespitinin frekans bolgesinden ozellik cikarir.

    Parameters
    ----------
    spectrum : np.ndarray
        Tam buyukluk spektrumu (lineer).
    freqs : np.ndarray
        Tam frekans ekseni (Hz).
    peak_idx : int
        CFAR tespitinin pik indeksi.
    half_width : int
        Pikin her iki yaninda alinacak bin sayisi.

    Returns
    -------
    np.ndarray
        Ozellik vektoru (7 boyut).
    """
    lo = max(1, peak_idx - half_width)
    hi = min(len(spectrum), peak_idx + half_width + 1)
    return extract_features(spectrum[lo:hi], freqs[lo:hi])


def extract_temporal_features(
    velocity_history: list[float],
    window: int = 10,
) -> np.ndarray:
    """Track hiz gecmisinden temporal ozellikler cikarir.

    Parameters
    ----------
    velocity_history : list[float]
        Son N frame'deki hiz degerleri (m/s).
    window : int
        Kullanilacak pencere boyutu.

    Returns
    -------
    np.ndarray
        Temporal ozellik vektoru (5 boyut):
        [velocity_mean, velocity_std, velocity_trend,
         jerk, direction_changes]
    """
    if len(velocity_history) < 2:
        return np.zeros(N_TEMPORAL_FEATURES)

    v = np.array(velocity_history[-window:])
    n = len(v)

    velocity_mean = np.mean(v)
    velocity_std = np.std(v)

    # Lineer trend egimi (least-squares)
    t = np.arange(n, dtype=float)
    if n >= 2:
        velocity_trend = np.polyfit(t, v, 1)[0]
    else:
        velocity_trend = 0.0

    # Jerk: hiz degisiminin degisimi
    if n >= 3:
        dv = np.diff(v)
        ddv = np.diff(dv)
        jerk = np.std(ddv)
    else:
        jerk = 0.0

    # Yon degisim sayisi (normalize)
    if n >= 3:
        dv = np.diff(v)
        sign_changes = np.sum(np.diff(np.sign(dv)) != 0)
        direction_changes = sign_changes / (n - 2)
    else:
        direction_changes = 0.0

    return np.array([
        velocity_mean, velocity_std, velocity_trend,
        jerk, direction_changes,
    ])


def _generate_velocity_trajectory(
    class_name: str,
    rng: np.random.Generator,
    n_frames: int = 10,
) -> list[float]:
    """Bir sinif icin sentetik hiz yolu uretir.

    Parameters
    ----------
    class_name : str
        Hedef sinifi.
    rng : np.random.Generator
        Rastgele sayi ureteci.
    n_frames : int
        Frame sayisi.

    Returns
    -------
    list[float]
        Hiz yolu.
    """
    v_min, v_max = CLASS_VELOCITY_RANGES[class_name]
    mp = CLASS_MOTION_PATTERNS[class_name]

    base_v = rng.uniform(v_min, v_max)
    vel_std = rng.uniform(*mp["vel_std"])
    dir_rate = rng.uniform(*mp["dir_change_rate"])

    trajectory = [base_v]
    for _ in range(n_frames - 1):
        dv = rng.normal(0, vel_std)
        # Yon degisimi
        if rng.random() < dir_rate:
            dv = -dv
        new_v = max(0.1, trajectory[-1] + dv)
        trajectory.append(new_v)

    return trajectory


def generate_training_sample(
    class_name: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, str]:
    """Bir sinif icin sentetik egitim ornegi uretir.

    Spektral + temporal feature'lari birlestirir.

    Parameters
    ----------
    class_name : str
        Hedef sinifi.
    rng : np.random.Generator
        Rastgele sayi ureteci.

    Returns
    -------
    features : np.ndarray
        Ozellik vektoru (12 boyut: 7 spektral + 5 temporal).
    class_name : str
        Sinif etiketi.
    """
    v_min, v_max = CLASS_VELOCITY_RANGES[class_name]
    md_min, md_max = CLASS_MICRO_DOPPLER_BW[class_name]

    velocity = rng.uniform(v_min, v_max)
    snr = rng.uniform(15.0, 35.0)
    duration = N / F_S

    # Ana Doppler sinyali
    t, sig = generate_signal(velocity=velocity, duration=duration, snr_db=100.0)

    # Mikro-Doppler bilesenleri
    num_harmonics = rng.integers(2, 6)
    md_bandwidth = rng.uniform(md_min, md_max)

    for _ in range(num_harmonics):
        md_freq = doppler_frequency(velocity) + rng.uniform(-md_bandwidth / 2, md_bandwidth / 2)
        amplitude = rng.uniform(0.1, 0.5)
        sig += amplitude * np.sin(2.0 * np.pi * md_freq * t)

    # Gurultu ekle
    signal_power = np.mean(sig ** 2)
    noise_std = np.sqrt(signal_power / (10.0 ** (snr / 10.0)))
    sig += rng.normal(0.0, noise_std, len(sig))

    # Spektral feature extraction
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    spectral = extract_features(mag, freqs)

    # Temporal feature: sentetik hiz yolu
    trajectory = _generate_velocity_trajectory(class_name, rng, n_frames=10)
    temporal = extract_temporal_features(trajectory)

    features = np.concatenate([spectral, temporal])
    return features, class_name


def build_dataset(
    samples_per_class: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sentetik egitim veri seti olusturur.

    Parameters
    ----------
    samples_per_class : int
        Her sinif icin uretilecek ornek sayisi.
    seed : int
        Rastgele tohum.

    Returns
    -------
    X : np.ndarray
        Ozellik matrisi (n_samples, 12).
    y : np.ndarray
        Sinif etiketleri (integer encoded).
    class_names : list[str]
        Sinif isimleri listesi.
    """
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for cls_idx, cls_name in enumerate(CLASSES):
        for _ in range(samples_per_class):
            features, _ = generate_training_sample(cls_name, rng)
            X_list.append(features)
            y_list.append(cls_idx)

    return np.array(X_list), np.array(y_list), CLASSES


class DopplerClassifier:
    """Doppler imzasi tabanli hedef siniflandirici.

    Random Forest kullanarak drone/insan/kus/arac ayirimi yapar.
    Spektral (7) + temporal (5) = 12 boyutlu feature vektoru.

    Parameters
    ----------
    n_estimators : int
        Random Forest agac sayisi.
    seed : int
        Rastgele tohum.
    """

    FEATURE_NAMES = [
        "peak_freq", "bandwidth", "spectral_entropy",
        "spectral_centroid", "spectral_std",
        "peak_to_mean", "num_peaks",
        "velocity_mean", "velocity_std", "velocity_trend",
        "jerk", "direction_changes",
    ]

    def __init__(self, n_estimators: int = 100, seed: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=seed,
        )
        self.scaler = StandardScaler()
        self.class_names = CLASSES
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray):
        """Modeli egitir.

        Parameters
        ----------
        X : np.ndarray
            Ozellik matrisi.
        y : np.ndarray
            Sinif etiketleri (integer).
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True

    def predict(self, features: np.ndarray) -> tuple[str, float]:
        """Tek bir ozellik vektorunden sinif tahmini yapar.

        Parameters
        ----------
        features : np.ndarray
            Ozellik vektoru (12 boyut). 7'den kucukse veya 12'den
            buyukse hata verir.

        Returns
        -------
        class_name : str
            Tahmin edilen sinif.
        confidence : float
            Tahmin guveni (0-1).
        """
        if not self.is_trained:
            raise RuntimeError("Model henuz egitilmedi. Once train() cagirin.")

        # Eger sadece spektral feature gelirse temporal'i sifirla
        if len(features) == N_SPECTRAL_FEATURES:
            features = np.concatenate([features, np.zeros(N_TEMPORAL_FEATURES)])

        X = self.scaler.transform(features.reshape(1, -1))
        proba = self.model.predict_proba(X)[0]
        cls_idx = np.argmax(proba)
        return self.class_names[cls_idx], proba[cls_idx]

    def predict_from_spectrum(
        self, spectrum: np.ndarray, freqs: np.ndarray,
        velocity_history: list[float] | None = None,
    ) -> tuple[str, float]:
        """Spektrumdan (ve opsiyonel hiz gecmisinden) sinif tahmini yapar.

        Parameters
        ----------
        spectrum : np.ndarray
            Buyukluk spektrumu.
        freqs : np.ndarray
            Frekans ekseni.
        velocity_history : list[float] or None
            Son N frame'deki hiz degerleri. None ise temporal=sifir.

        Returns
        -------
        class_name : str
            Tahmin edilen sinif.
        confidence : float
            Tahmin guveni.
        """
        spectral = extract_features(spectrum, freqs)
        if velocity_history and len(velocity_history) >= 2:
            temporal = extract_temporal_features(velocity_history)
        else:
            temporal = np.zeros(N_TEMPORAL_FEATURES)
        features = np.concatenate([spectral, temporal])
        return self.predict(features)

    @property
    def feature_importances(self) -> dict[str, float]:
        """Ozellik onemlilikleri."""
        if not self.is_trained:
            return {}
        return dict(zip(self.FEATURE_NAMES, self.model.feature_importances_))


if __name__ == "__main__":
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import confusion_matrix, classification_report

    print("=== Veri Seti Olusturuluyor ===")
    X, y, class_names = build_dataset(samples_per_class=200, seed=42)
    print(f"Toplam ornek: {len(y)}, Ozellik sayisi: {X.shape[1]}")

    # Cross-validation
    print("\n=== 5-Fold Cross Validation ===")
    clf = DopplerClassifier(n_estimators=100, seed=42)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    scores = cross_val_score(clf.model, X_scaled, y, cv=5, scoring="accuracy")
    print(f"Dogruluk: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # 80/20 split ile confusion matrix
    print("\n=== Confusion Matrix (80/20 split) ===")
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    split = int(0.8 * len(y))
    X_train, y_train = X[idx[:split]], y[idx[:split]]
    X_test, y_test = X[idx[split:]], y[idx[split:]]
    clf.train(X_train, y_train)
    X_test_scaled = clf.scaler.transform(X_test)
    y_pred = clf.model.predict(X_test_scaled)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # Feature importances
    print("Ozellik Onemlilikleri:")
    for name, imp in sorted(clf.feature_importances.items(), key=lambda x: -x[1]):
        print(f"  {name:<22}: {imp:.4f}")
