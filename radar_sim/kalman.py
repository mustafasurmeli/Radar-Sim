# kalman.py — Kalman Filter ve Extended Kalman Filter (EKF)

import numpy as np


class KalmanFilter:
    """Dogrusal Kalman Filter — kartezyen koordinatlarda hedef takibi.

    Durum vektoru: [x, vx, y, vy]
    Olcum vektoru: [x, y]

    Sabit hiz (constant velocity) modeli kullanir.
    Opsiyonel adaptive Q: innovation-based Mahalanobis testi ile
    manevra aninda surec gurultusunu otomatik arttirir.

    Parameters
    ----------
    dt : float
        Zaman adimi (saniye).
    process_noise : float
        Surecin gurultu ivmesi standart sapmasi (m/s^2).
    measurement_noise : float
        Olcum gurultusu standart sapmasi (m).
    adaptive : bool
        Innovation-based adaptive Q aktif mi.
    chi2_threshold : float
        Mahalanobis karesi esigi. 4.0 ~ 2 boyutlu olcum icin %86 guven.
    adaptive_decay : float
        Fading memory carpani (0-1). Her frame'de q_scale *= decay.
        Manevra sonrasi Q'nun kademeli dusmesini saglar.
    """

    def __init__(
        self,
        dt: float = 0.1,
        process_noise: float = 1.0,
        measurement_noise: float = 0.5,
        adaptive: bool = True,
        chi2_threshold: float = 3.0,
        adaptive_decay: float = 0.8,
    ):
        self.dt = dt
        self.adaptive = adaptive
        self.chi2_threshold = chi2_threshold
        self.adaptive_decay = adaptive_decay

        # Durum vektoru [x, vx, y, vy]
        self.x = np.zeros(4)

        # Durum gecis matrisi (sabit hiz modeli)
        self.F = np.array([
            [1, dt, 0,  0],
            [0,  1, 0,  0],
            [0,  0, 1, dt],
            [0,  0, 0,  1],
        ], dtype=float)

        # Olcum matrisi (yalnizca konum olculur)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
        ], dtype=float)

        # Surecin gurultu kovaryans matrisi (piece-wise constant acceleration)
        q = process_noise ** 2
        self.Q_base = q * np.array([
            [dt**4/4, dt**3/2,       0,       0],
            [dt**3/2, dt**2,         0,       0],
            [0,       0,       dt**4/4, dt**3/2],
            [0,       0,       dt**3/2, dt**2  ],
        ], dtype=float)
        self.Q = self.Q_base.copy()

        # Olcum gurultu kovaryans matrisi
        r = measurement_noise ** 2
        self.R = r * np.eye(2)

        # Hata kovaryans matrisi (baslangic — yuksek belirsizlik)
        self.P = np.eye(4) * 100.0

        # Adaptive diagnostik degiskenleri
        self.q_scale = 1.0
        self.mahalanobis_sq = 0.0

    def init_state(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0):
        """Durumu bilinen degerlerle baslatir.

        Parameters
        ----------
        x, y : float
            Baslangic konumu.
        vx, vy : float
            Baslangic hizi.
        """
        self.x = np.array([x, vx, y, vy], dtype=float)

    def predict(self) -> np.ndarray:
        """Tahmin adimi — durumu bir zaman adimi ileri tasir.

        Returns
        -------
        np.ndarray
            Tahmin edilen durum vektoru [x, vx, y, vy].
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """Guncelleme adimi — olcumle durumu duzeltir.

        Adaptive mod aktifse, innovation Mahalanobis testi yapilir.
        Esik asilirsa sonraki predict icin Q buyutulur.

        Parameters
        ----------
        z : np.ndarray
            Olcum vektoru [x_meas, y_meas].

        Returns
        -------
        np.ndarray
            Guncellenmis durum vektoru [x, vx, y, vy].
        """
        innovation = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R

        # Adaptive Q: Mahalanobis testi + fading memory
        if self.adaptive:
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)
            self.mahalanobis_sq = float(innovation @ S_inv @ innovation)

            # Fading memory: onceki q_scale'i decay ile dusur
            decayed = self.q_scale * self.adaptive_decay

            if self.mahalanobis_sq > self.chi2_threshold:
                ratio = self.mahalanobis_sq / self.chi2_threshold
                new_scale = min(ratio ** 1.5, 100.0)
            else:
                new_scale = 1.0

            # Decay ile yeni hesabin buyugunu al
            self.q_scale = max(new_scale, decayed)
            self.Q = self.Q_base * self.q_scale
        else:
            self.mahalanobis_sq = 0.0
            self.q_scale = 1.0

        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P
        return self.x.copy()

    @property
    def position(self) -> np.ndarray:
        """Tahmini konum [x, y]."""
        return np.array([self.x[0], self.x[2]])

    @property
    def velocity(self) -> np.ndarray:
        """Tahmini hiz [vx, vy]."""
        return np.array([self.x[1], self.x[3]])


class ExtendedKalmanFilter:
    """Extended Kalman Filter — polar olcumlerle kartezyen takip.

    Durum vektoru: [x, vx, y, vy]  (kartezyen)
    Olcum vektoru: [range, azimuth] (polar)

    Dogrusal olmayan olcum modeli icin Jacobian kullanir.
    Opsiyonel adaptive Q: innovation-based Mahalanobis testi.

    Parameters
    ----------
    dt : float
        Zaman adimi (saniye).
    process_noise : float
        Surecin gurultu ivmesi standart sapmasi (m/s^2).
    range_noise : float
        Mesafe olcum gurultusu standart sapmasi (m).
    azimuth_noise : float
        Azimut olcum gurultusu standart sapmasi (rad).
    adaptive : bool
        Innovation-based adaptive Q aktif mi.
    chi2_threshold : float
        Mahalanobis karesi esigi.
    adaptive_decay : float
        Fading memory carpani (0-1).
    """

    def __init__(
        self,
        dt: float = 0.1,
        process_noise: float = 1.0,
        range_noise: float = 1.0,
        azimuth_noise: float = 0.02,
        adaptive: bool = True,
        chi2_threshold: float = 3.0,
        adaptive_decay: float = 0.8,
    ):
        self.dt = dt
        self.adaptive = adaptive
        self.chi2_threshold = chi2_threshold
        self.adaptive_decay = adaptive_decay

        # Durum vektoru [x, vx, y, vy]
        self.x = np.zeros(4)

        # Durum gecis matrisi (ayni — kartezyen dogrusal)
        self.F = np.array([
            [1, dt, 0,  0],
            [0,  1, 0,  0],
            [0,  0, 1, dt],
            [0,  0, 0,  1],
        ], dtype=float)

        # Surec gurultusu
        q = process_noise ** 2
        self.Q_base = q * np.array([
            [dt**4/4, dt**3/2,       0,       0],
            [dt**3/2, dt**2,         0,       0],
            [0,       0,       dt**4/4, dt**3/2],
            [0,       0,       dt**3/2, dt**2  ],
        ], dtype=float)
        self.Q = self.Q_base.copy()

        # Olcum gurultusu [range, azimuth]
        self.R = np.diag([range_noise ** 2, azimuth_noise ** 2])

        # Kovaryans
        self.P = np.eye(4) * 100.0

        # Adaptive diagnostik
        self.q_scale = 1.0
        self.mahalanobis_sq = 0.0

    def init_state(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0):
        """Durumu bilinen degerlerle baslatir."""
        self.x = np.array([x, vx, y, vy], dtype=float)

    def _h(self, state: np.ndarray) -> np.ndarray:
        """Dogrusal olmayan olcum fonksiyonu: kartezyen -> polar.

        h([x, vx, y, vy]) = [sqrt(x^2 + y^2), atan2(y, x)]
        """
        x, _, y, _ = state
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        return np.array([r, theta])

    def _H_jacobian(self, state: np.ndarray) -> np.ndarray:
        """Olcum fonksiyonunun Jacobian matrisi.

        dh/dx hesaplanir — EKF'in dogrusal olmayan kismini
        yerel olarak dogrusallestirir.
        """
        x, _, y, _ = state
        r_sq = x**2 + y**2
        r = np.sqrt(r_sq)
        if r < 1e-6:
            return np.zeros((2, 4))
        return np.array([
            [ x / r, 0,  y / r, 0],
            [-y / r_sq, 0, x / r_sq, 0],
        ])

    def predict(self) -> np.ndarray:
        """Tahmin adimi.

        Returns
        -------
        np.ndarray
            Tahmin edilen durum [x, vx, y, vy].
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """Guncelleme adimi — polar olcumle kartezyen durumu duzeltir.

        Adaptive mod aktifse, innovation Mahalanobis testi yapilir.

        Parameters
        ----------
        z : np.ndarray
            Polar olcum [range, azimuth].

        Returns
        -------
        np.ndarray
            Guncellenmis durum [x, vx, y, vy].
        """
        H = self._H_jacobian(self.x)
        z_pred = self._h(self.x)

        innovation = z - z_pred
        # Azimut farkini [-pi, pi] araligina normalize et
        innovation[1] = (innovation[1] + np.pi) % (2 * np.pi) - np.pi

        S = H @ self.P @ H.T + self.R

        # Adaptive Q: Mahalanobis testi + fading memory
        if self.adaptive:
            try:
                S_inv = np.linalg.inv(S)
            except np.linalg.LinAlgError:
                S_inv = np.linalg.pinv(S)
            self.mahalanobis_sq = float(innovation @ S_inv @ innovation)

            decayed = self.q_scale * self.adaptive_decay

            if self.mahalanobis_sq > self.chi2_threshold:
                ratio = self.mahalanobis_sq / self.chi2_threshold
                new_scale = min(ratio ** 1.5, 100.0)
            else:
                new_scale = 1.0

            self.q_scale = max(new_scale, decayed)
            self.Q = self.Q_base * self.q_scale
        else:
            self.mahalanobis_sq = 0.0
            self.q_scale = 1.0

        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        I = np.eye(len(self.x))
        self.P = (I - K @ H) @ self.P
        return self.x.copy()

    @property
    def position(self) -> np.ndarray:
        """Tahmini konum [x, y]."""
        return np.array([self.x[0], self.x[2]])

    @property
    def velocity(self) -> np.ndarray:
        """Tahmini hiz [vx, vy]."""
        return np.array([self.x[1], self.x[3]])


if __name__ == "__main__":
    # --- KF testi: sabit hizla hareket eden hedef ---
    print("=== Kalman Filter — Sabit Hiz Modeli ===")
    dt = 0.1
    steps = 50
    true_vx, true_vy = 3.0, 2.0
    meas_noise = 0.5

    kf = KalmanFilter(dt=dt, process_noise=0.5, measurement_noise=meas_noise)
    kf.init_state(x=0.0, y=0.0)

    rng = np.random.default_rng(42)
    errors = []

    for i in range(steps):
        true_x = true_vx * (i + 1) * dt
        true_y = true_vy * (i + 1) * dt
        z = np.array([
            true_x + rng.normal(0, meas_noise),
            true_y + rng.normal(0, meas_noise),
        ])
        kf.predict()
        kf.update(z)
        err = np.linalg.norm(kf.position - np.array([true_x, true_y]))
        errors.append(err)

    print(f"Ilk 5 adim ort. hata  : {np.mean(errors[:5]):.4f} m")
    print(f"Son 5 adim ort. hata  : {np.mean(errors[-5:]):.4f} m")
    print(f"Tahmini hiz           : vx={kf.velocity[0]:.2f}, vy={kf.velocity[1]:.2f} m/s")
    print(f"Gercek hiz            : vx={true_vx:.2f}, vy={true_vy:.2f} m/s")

    # --- EKF testi: polar olcumlerle takip ---
    print("\n=== Extended Kalman Filter — Polar Olcum ===")
    ekf = ExtendedKalmanFilter(dt=dt, process_noise=0.5, range_noise=1.0, azimuth_noise=0.02)
    ekf.init_state(x=10.0, y=5.0)

    ekf_errors = []
    for i in range(steps):
        true_x = 10.0 + true_vx * (i + 1) * dt
        true_y = 5.0 + true_vy * (i + 1) * dt
        true_r = np.sqrt(true_x**2 + true_y**2)
        true_az = np.arctan2(true_y, true_x)
        z = np.array([
            true_r + rng.normal(0, 1.0),
            true_az + rng.normal(0, 0.02),
        ])
        ekf.predict()
        ekf.update(z)
        err = np.linalg.norm(ekf.position - np.array([true_x, true_y]))
        ekf_errors.append(err)

    print(f"Ilk 5 adim ort. hata  : {np.mean(ekf_errors[:5]):.4f} m")
    print(f"Son 5 adim ort. hata  : {np.mean(ekf_errors[-5:]):.4f} m")
    print(f"Tahmini hiz           : vx={ekf.velocity[0]:.2f}, vy={ekf.velocity[1]:.2f} m/s")
    print(f"Gercek hiz            : vx={true_vx:.2f}, vy={true_vy:.2f} m/s")
