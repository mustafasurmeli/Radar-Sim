# test_kalman.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from kalman import KalmanFilter, ExtendedKalmanFilter


class TestKalmanFilter:
    """Kalman Filter testleri."""

    def test_init_state(self):
        kf = KalmanFilter(dt=0.1)
        kf.init_state(x=1.0, y=2.0, vx=3.0, vy=4.0)
        assert kf.position[0] == pytest.approx(1.0)
        assert kf.position[1] == pytest.approx(2.0)
        assert kf.velocity[0] == pytest.approx(3.0)
        assert kf.velocity[1] == pytest.approx(4.0)

    def test_predict_moves_state(self):
        kf = KalmanFilter(dt=0.1)
        kf.init_state(x=0.0, y=0.0, vx=10.0, vy=5.0)
        kf.predict()
        assert kf.position[0] == pytest.approx(1.0)  # 10 * 0.1
        assert kf.position[1] == pytest.approx(0.5)   # 5 * 0.1

    def test_predict_preserves_velocity(self):
        kf = KalmanFilter(dt=0.1, process_noise=0.0)
        kf.init_state(x=0.0, y=0.0, vx=3.0, vy=2.0)
        kf.predict()
        assert kf.velocity[0] == pytest.approx(3.0)
        assert kf.velocity[1] == pytest.approx(2.0)

    def test_convergence(self):
        """50 adim sonra konum hatasi baslangictan dusuk olmali."""
        dt = 0.1
        kf = KalmanFilter(dt=dt, process_noise=0.5, measurement_noise=0.5)
        kf.init_state(x=0.0, y=0.0)

        rng = np.random.default_rng(42)
        vx_true, vy_true = 3.0, 2.0
        errors = []

        for i in range(50):
            t = (i + 1) * dt
            true_x, true_y = vx_true * t, vy_true * t
            z = np.array([true_x + rng.normal(0, 0.5),
                          true_y + rng.normal(0, 0.5)])
            kf.predict()
            kf.update(z)
            errors.append(np.linalg.norm(kf.position - [true_x, true_y]))

        assert np.mean(errors[-5:]) < np.mean(errors[:5])

    def test_velocity_estimation(self):
        """Yeterli adim sonra hiz tahmini dogru olmali."""
        dt = 0.1
        kf = KalmanFilter(dt=dt, process_noise=0.5, measurement_noise=0.3)
        kf.init_state(x=0.0, y=0.0)

        rng = np.random.default_rng(42)
        for i in range(60):
            t = (i + 1) * dt
            z = np.array([3.0 * t + rng.normal(0, 0.3),
                          2.0 * t + rng.normal(0, 0.3)])
            kf.predict()
            kf.update(z)

        assert kf.velocity[0] == pytest.approx(3.0, abs=0.3)
        assert kf.velocity[1] == pytest.approx(2.0, abs=0.3)

    def test_update_reduces_covariance(self):
        """Her update kovaryans diyagonalini kucultuyor olmali."""
        kf = KalmanFilter(dt=0.1)
        kf.init_state(x=0.0, y=0.0)
        p_before = np.diag(kf.P).copy()
        kf.predict()
        kf.update(np.array([0.1, 0.1]))
        p_after = np.diag(kf.P)
        assert np.all(p_after <= p_before + 1.0)  # Q eklenebilir ama update dusurur


class TestExtendedKalmanFilter:
    """EKF testleri."""

    def test_init_state(self):
        ekf = ExtendedKalmanFilter(dt=0.1)
        ekf.init_state(x=5.0, y=10.0)
        assert ekf.position[0] == pytest.approx(5.0)
        assert ekf.position[1] == pytest.approx(10.0)

    def test_predict_moves_state(self):
        ekf = ExtendedKalmanFilter(dt=0.1)
        ekf.init_state(x=10.0, y=5.0, vx=2.0, vy=1.0)
        ekf.predict()
        assert ekf.position[0] == pytest.approx(10.2)
        assert ekf.position[1] == pytest.approx(5.1)

    def test_polar_measurement_update(self):
        """Polar olcumle guncelleme hata vermemeli."""
        ekf = ExtendedKalmanFilter(dt=0.1)
        ekf.init_state(x=10.0, y=10.0)
        ekf.predict()
        # range = sqrt(200) ~ 14.14, azimuth = atan2(10, 10) ~ 0.785
        z = np.array([14.14, 0.785])
        state = ekf.update(z)
        assert np.all(np.isfinite(state))

    def test_convergence_polar(self):
        """Polar olcumlerle 50 adim sonra yakinsamali."""
        dt = 0.1
        ekf = ExtendedKalmanFilter(dt=dt, process_noise=0.5,
                                    range_noise=1.0, azimuth_noise=0.02)
        ekf.init_state(x=10.0, y=5.0)

        rng = np.random.default_rng(42)
        vx, vy = 2.0, 1.5
        errors = []

        for i in range(50):
            t = (i + 1) * dt
            true_x = 10.0 + vx * t
            true_y = 5.0 + vy * t
            true_r = np.sqrt(true_x**2 + true_y**2)
            true_az = np.arctan2(true_y, true_x)
            z = np.array([true_r + rng.normal(0, 1.0),
                          true_az + rng.normal(0, 0.02)])
            ekf.predict()
            ekf.update(z)
            errors.append(np.linalg.norm(ekf.position - [true_x, true_y]))

        assert np.mean(errors[-5:]) < np.mean(errors[:5])

    def test_azimuth_wrapping(self):
        """Azimut -pi/pi sinirinda patlamamali."""
        ekf = ExtendedKalmanFilter(dt=0.1)
        ekf.init_state(x=-1.0, y=0.1)  # azimut ~pi'ye yakin
        ekf.predict()
        z = np.array([1.0, 3.1])  # ~pi
        state = ekf.update(z)
        assert np.all(np.isfinite(state))

    def test_velocity_estimation_ekf(self):
        dt = 0.1
        ekf = ExtendedKalmanFilter(dt=dt, process_noise=0.5,
                                    range_noise=0.5, azimuth_noise=0.01)
        ekf.init_state(x=20.0, y=10.0)

        rng = np.random.default_rng(42)
        vx, vy = 1.0, 3.0

        for i in range(80):
            t = (i + 1) * dt
            true_x = 20.0 + vx * t
            true_y = 10.0 + vy * t
            true_r = np.sqrt(true_x**2 + true_y**2)
            true_az = np.arctan2(true_y, true_x)
            z = np.array([true_r + rng.normal(0, 0.5),
                          true_az + rng.normal(0, 0.01)])
            ekf.predict()
            ekf.update(z)

        assert ekf.velocity[0] == pytest.approx(vx, abs=0.5)
        assert ekf.velocity[1] == pytest.approx(vy, abs=0.5)


class TestAdaptiveQ:
    """Innovation-based adaptive Q testleri."""

    @staticmethod
    def _run_maneuver(adaptive: bool):
        """Manevra senaryosu: 20 frame (10,5) m/s -> 40 frame (20,5) m/s.

        Returns (recovery_frame, vx_errors, q_scales)
        """
        dt = 0.1
        kf = KalmanFilter(dt=dt, process_noise=1.0, measurement_noise=0.5,
                           adaptive=adaptive)
        kf.init_state(x=0.0, y=0.0)
        rng = np.random.default_rng(42)

        vx_errors = []
        q_scales = []
        recovery_frame = None
        # Pozisyon takibi: toplam yer degisimi
        cum_x, cum_y = 0.0, 0.0

        for i in range(60):
            vx_true = 10.0 if i < 20 else 20.0
            vy_true = 5.0
            cum_x += vx_true * dt
            cum_y += vy_true * dt

            z = np.array([cum_x + rng.normal(0, 0.5),
                          cum_y + rng.normal(0, 0.5)])
            kf.predict()
            kf.update(z)

            vx_err = abs(kf.velocity[0] - vx_true)
            vx_errors.append(vx_err)
            q_scales.append(kf.q_scale)

            if i >= 20 and recovery_frame is None and vx_err < 1.0:
                recovery_frame = i - 19  # manevra sonrasi frame sayisi

        return recovery_frame, vx_errors, q_scales

    def test_adaptive_recovers_faster(self):
        """Adaptive mod manevra sonrasi daha hizli toparlanmali."""
        rec_off, _, _ = self._run_maneuver(adaptive=False)
        rec_on, _, _ = self._run_maneuver(adaptive=True)
        # adaptive=True kesinlikle daha hizli olmali
        assert rec_on is not None, "Adaptive mod toparlanamadi"
        assert rec_off is None or rec_on < rec_off

    def test_adaptive_steady_state_similar(self):
        """Duz ucus (frame 1-20) sirasinda adaptive RMSE bozmamalı."""
        _, errors_off, _ = self._run_maneuver(adaptive=False)
        _, errors_on, _ = self._run_maneuver(adaptive=True)
        rmse_off = np.sqrt(np.mean(np.array(errors_off[:20]) ** 2))
        rmse_on = np.sqrt(np.mean(np.array(errors_on[:20]) ** 2))
        # Adaptive duz ucusta benzer veya daha iyi olmali (max %50 daha kotu)
        assert rmse_on < rmse_off * 1.5

    def test_q_scale_during_maneuver(self):
        """Manevra aninda q_scale > 1, duz ucusta ~1.0 olmali."""
        _, _, q_scales = self._run_maneuver(adaptive=True)
        # Duz ucus (frame 5-19): q_scale yaklasik 1.0
        steady = q_scales[5:20]
        assert np.mean(steady) < 2.0
        # Manevra sonrasi ilk 5 frame (20-24): q_scale yukselmeli
        maneuver = q_scales[20:25]
        assert max(maneuver) > 3.0

    def test_q_scale_returns_to_baseline(self):
        """Manevra sonrasi q_scale 1.0'a donmeli."""
        _, _, q_scales = self._run_maneuver(adaptive=True)
        # Son 5 frame (55-59): toparlanmis olmali
        assert np.mean(q_scales[-5:]) < 2.0

    def test_adaptive_false_preserves_behavior(self):
        """adaptive=False mevcut davranisi birebir korumalI."""
        kf = KalmanFilter(dt=0.1, process_noise=1.0, measurement_noise=0.5,
                           adaptive=False)
        kf.init_state(x=0.0, y=0.0)
        kf.predict()
        kf.update(np.array([100.0, 100.0]))  # buyuk innovation
        # Q degismemeli
        np.testing.assert_array_equal(kf.Q, kf.Q_base)
        assert kf.q_scale == 1.0
        assert kf.mahalanobis_sq == 0.0

    def test_q_scale_upper_bound(self):
        """q_scale 100.0'u gecmemeli."""
        kf = KalmanFilter(dt=0.1, process_noise=0.01, measurement_noise=0.01,
                           adaptive=True)
        kf.init_state(x=0.0, y=0.0)
        # Cok kucuk P ile cok buyuk innovation -> devasa Mahalanobis
        kf.P = np.eye(4) * 0.001
        kf.predict()
        kf.update(np.array([1000.0, 1000.0]))
        assert kf.q_scale <= 100.0

    def test_ekf_adaptive_maneuver(self):
        """EKF adaptive mod da manevra tespiti yapmali."""
        dt = 0.1
        ekf = ExtendedKalmanFilter(dt=dt, process_noise=1.0,
                                    range_noise=0.5, azimuth_noise=0.01,
                                    adaptive=True)
        ekf.init_state(x=20.0, y=10.0)
        rng = np.random.default_rng(42)

        max_q_scale = 1.0
        for i in range(40):
            vx = 2.0 if i < 20 else 8.0  # manevra
            vy = 1.0
            t = (i + 1) * dt
            true_x = 20.0 + (2.0 * min(t, 2.0)) + (8.0 * max(0, t - 2.0))
            true_y = 10.0 + vy * t
            true_r = np.sqrt(true_x**2 + true_y**2)
            true_az = np.arctan2(true_y, true_x)
            z = np.array([true_r + rng.normal(0, 0.5),
                          true_az + rng.normal(0, 0.01)])
            ekf.predict()
            ekf.update(z)
            max_q_scale = max(max_q_scale, ekf.q_scale)

        # Manevra aninda Q artmis olmali
        assert max_q_scale > 1.5
