# test_cfar.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from signal_generator import F_S, N, generate_signal, generate_multi_target
from fft_processor import apply_window, compute_fft, velocity_from_doppler
from cfar import ca_cfar, os_cfar, go_cfar, cluster_detections


def _make_spectrum(velocity: float, snr_db: float = 30.0):
    """Yardimci: verilen hiz icin guc spektrumu uretir."""
    t, sig = generate_signal(velocity=velocity, duration=N / F_S, snr_db=snr_db)
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    return freqs, mag ** 2


def _make_multi_spectrum(velocities: list, snr_db: float = 30.0):
    t, sig = generate_multi_target(velocities=velocities, duration=N / F_S, snr_db=snr_db)
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    return freqs, mag ** 2


class TestCACFAR:
    """CA-CFAR testleri."""

    def test_detects_known_target(self):
        freqs, power = _make_spectrum(5.0, snr_db=30.0)
        dets, thresh = ca_cfar(power, bias_db=10.0)
        peaks = cluster_detections(dets, power)
        detected_velocities = [velocity_from_doppler(freqs[p]) for p in peaks]
        assert any(abs(v - 5.0) < 0.5 for v in detected_velocities)

    def test_no_detection_in_noise(self):
        """Saf gurultu -> yuksek bias ile tespit olmamali."""
        np.random.seed(123)
        noise = np.random.randn(N // 2 + 1) ** 2 * 1e-6
        dets, _ = ca_cfar(noise, bias_db=20.0, num_ref=32)
        assert len(dets) < 5  # birkaç rastgele tespit kabul edilebilir

    def test_threshold_shape(self):
        _, power = _make_spectrum(5.0)
        _, thresh = ca_cfar(power)
        assert len(thresh) == len(power)

    def test_higher_bias_fewer_detections(self):
        _, power = _make_spectrum(5.0, snr_db=20.0)
        dets_low, _ = ca_cfar(power, bias_db=5.0)
        dets_high, _ = ca_cfar(power, bias_db=20.0)
        assert len(dets_high) <= len(dets_low)


class TestOSCFAR:
    """OS-CFAR testleri."""

    def test_detects_known_target(self):
        freqs, power = _make_spectrum(10.0, snr_db=30.0)
        dets, _ = os_cfar(power, k=24, bias_db=10.0)
        peaks = cluster_detections(dets, power)
        detected_velocities = [velocity_from_doppler(freqs[p]) for p in peaks]
        assert any(abs(v - 10.0) < 0.5 for v in detected_velocities)

    def test_invalid_k_raises(self):
        power = np.ones(100)
        with pytest.raises(ValueError, match="buyuk olamaz"):
            os_cfar(power, num_ref=8, k=20)

    def test_threshold_shape(self):
        _, power = _make_spectrum(5.0)
        _, thresh = os_cfar(power)
        assert len(thresh) == len(power)


class TestGOCFAR:
    """GO-CFAR testleri."""

    def test_detects_known_target(self):
        freqs, power = _make_spectrum(5.0, snr_db=30.0)
        dets, _ = go_cfar(power, bias_db=10.0)
        peaks = cluster_detections(dets, power)
        detected_velocities = [velocity_from_doppler(freqs[p]) for p in peaks]
        assert any(abs(v - 5.0) < 0.5 for v in detected_velocities)

    def test_go_threshold_ge_ca_threshold(self):
        """GO-CFAR esigi >= CA-CFAR esigi olmali (max(left, right) >= mean)."""
        _, power = _make_spectrum(5.0, snr_db=25.0)
        _, thresh_ca = ca_cfar(power, bias_db=10.0)
        _, thresh_go = go_cfar(power, bias_db=10.0)
        # Pencere ici bolgede GO >= CA
        margin = 20
        assert np.all(thresh_go[margin:-margin] >= thresh_ca[margin:-margin] - 1e-15)


class TestClusterDetections:
    """Tespit kumeleme testleri."""

    def test_empty_input(self):
        result = cluster_detections(np.array([]), np.ones(100))
        assert result == []

    def test_single_detection(self):
        signal = np.zeros(100)
        signal[50] = 10.0
        result = cluster_detections(np.array([50]), signal)
        assert result == [50]

    def test_adjacent_detections_merged(self):
        signal = np.array([0, 0, 5, 8, 6, 0, 0, 0, 0, 3])
        dets = np.array([2, 3, 4])
        result = cluster_detections(dets, signal, min_gap=1)
        assert len(result) == 1
        assert result[0] == 3  # en guclu

    def test_separate_clusters(self):
        signal = np.zeros(100)
        signal[10] = 5.0
        signal[11] = 8.0
        signal[50] = 6.0
        signal[51] = 7.0
        dets = np.array([10, 11, 50, 51])
        result = cluster_detections(dets, signal, min_gap=3)
        assert len(result) == 2
        assert result[0] == 11
        assert result[1] == 51


class TestMultiTargetDetection:
    """Coklu hedef tespit entegrasyon testi."""

    def test_two_targets_detected(self):
        """5 ve 10 m/s hedefleri ayri tespit edilmeli."""
        freqs, power = _make_multi_spectrum([5.0, 10.0], snr_db=30.0)
        dets, _ = ca_cfar(power, bias_db=12.0)
        peaks = cluster_detections(dets, power)
        detected = sorted([velocity_from_doppler(freqs[p]) for p in peaks])
        # En az 2 hedef bulunmali ve 5, 10 m/s'e yakin olmali
        assert len(detected) >= 2
        close_to_5 = any(abs(v - 5.0) < 0.5 for v in detected)
        close_to_10 = any(abs(v - 10.0) < 0.5 for v in detected)
        assert close_to_5 and close_to_10
