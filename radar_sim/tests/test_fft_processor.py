# test_fft_processor.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from signal_generator import F_S, N, doppler_frequency, generate_signal
from fft_processor import (
    apply_dc_block, apply_window, compute_fft, compute_power_spectrum,
    detect_peak_frequency, frequency_to_velocity, process_frame,
    velocity_from_doppler,
)


class TestApplyDcBlock:
    """DC bloklama (high-pass filtre) testleri."""

    def test_removes_dc_offset(self):
        """Sabit DC ofset filtrelenmeli."""
        t = np.arange(2048) / F_S
        sig = 5.0 + np.sin(2.0 * np.pi * 200.0 * t)  # DC=5 + 200 Hz sinyal
        filtered = apply_dc_block(sig, cutoff_hz=30.0, fs=F_S)
        assert abs(np.mean(filtered)) < 0.1  # DC neredeyse sifir

    def test_preserves_high_frequency(self):
        """Kesim ustu frekanslar korunmali."""
        t = np.arange(2048) / F_S
        f_target = 300.0
        sig = np.sin(2.0 * np.pi * f_target * t)
        filtered = apply_dc_block(sig, cutoff_hz=30.0, fs=F_S)
        # Sinyal gucunun buyuk kismi korunmali
        assert np.std(filtered) > 0.6 * np.std(sig)

    def test_attenuates_low_frequency(self):
        """Kesim alti frekanslar bastilmali."""
        t = np.arange(4096) / F_S
        sig = np.sin(2.0 * np.pi * 5.0 * t)  # 5 Hz — kesimin cok altinda
        filtered = apply_dc_block(sig, cutoff_hz=30.0, fs=F_S)
        assert np.std(filtered) < 0.1 * np.std(sig)

    def test_output_length_preserved(self):
        sig = np.random.randn(2048)
        filtered = apply_dc_block(sig)
        assert len(filtered) == len(sig)

    def test_custom_parameters(self):
        """Farkli cutoff ve order ile crash olmamali."""
        sig = np.random.randn(2048)
        filtered = apply_dc_block(sig, cutoff_hz=50.0, fs=10000, order=2)
        assert len(filtered) == len(sig)
        assert np.all(np.isfinite(filtered))

    def test_doppler_target_above_cutoff_survives(self):
        """2 m/s hedef (~140 Hz) filtreyi gecmeli (cutoff=30 Hz)."""
        from signal_generator import generate_signal, doppler_frequency
        v = 2.0
        f_d = doppler_frequency(v)  # ~140 Hz
        t, sig = generate_signal(velocity=v, duration=2048 / F_S, snr_db=40.0)
        filtered = apply_dc_block(sig, cutoff_hz=30.0, fs=F_S)
        # FFT'de pik hala ~140 Hz'de olmali
        freqs, mag = compute_fft(filtered)
        peak_idx = np.argmax(mag[1:]) + 1
        assert freqs[peak_idx] == pytest.approx(f_d, abs=15.0)


class TestApplyWindow:
    """Pencere fonksiyonu testleri."""

    def test_rectangular_no_change(self):
        sig = np.ones(100)
        windowed = apply_window(sig, "rectangular")
        np.testing.assert_array_equal(windowed, sig)

    def test_hann_zeros_at_edges(self):
        sig = np.ones(100)
        windowed = apply_window(sig, "hann")
        assert windowed[0] == pytest.approx(0.0, abs=1e-10)
        assert windowed[-1] == pytest.approx(0.0, abs=1e-10)

    def test_hann_reduces_amplitude(self):
        sig = np.ones(100)
        windowed = apply_window(sig, "hann")
        assert np.max(windowed) <= 1.0

    def test_invalid_window_raises(self):
        with pytest.raises(ValueError, match="Bilinmeyen pencere tipi"):
            apply_window(np.ones(10), "kaiser")

    def test_all_window_types(self):
        sig = np.random.randn(256)
        for wtype in ["hann", "hamming", "blackman", "rectangular"]:
            result = apply_window(sig, wtype)
            assert len(result) == len(sig)


class TestComputeFFT:
    """FFT hesaplama testleri."""

    def test_output_lengths(self):
        sig = np.random.randn(1024)
        freqs, mag = compute_fft(sig, fs=F_S)
        expected = 1024 // 2 + 1
        assert len(freqs) == expected
        assert len(mag) == expected

    def test_dc_component(self):
        """Sabit sinyal -> yalnizca DC bileseni."""
        sig = np.ones(256)
        freqs, mag = compute_fft(sig, fs=F_S)
        assert freqs[0] == 0.0
        # DC en buyuk olmali
        assert np.argmax(mag) == 0

    def test_known_frequency(self):
        """Bilinen frekansta sinyal -> tepe dogru yerde olmali."""
        fs = 1000
        n = 1000
        f_target = 50.0
        t = np.arange(n) / fs
        sig = np.sin(2.0 * np.pi * f_target * t)
        freqs, mag = compute_fft(sig, fs=fs)
        peak_idx = np.argmax(mag[1:]) + 1
        assert freqs[peak_idx] == pytest.approx(f_target, abs=fs / n)

    def test_positive_frequencies_only(self):
        freqs, _ = compute_fft(np.random.randn(512), fs=F_S)
        assert np.all(freqs >= 0)


class TestComputePowerSpectrum:
    """Guc spektrumu testleri."""

    def test_output_in_db(self):
        sig = np.random.randn(256)
        freqs, power_db = compute_power_spectrum(sig, fs=F_S)
        # dB degerleri negatif olabilir ama sonsuz olmamali
        assert np.all(np.isfinite(power_db))

    def test_power_matches_magnitude_squared(self):
        sig = np.random.randn(256)
        freqs, mag = compute_fft(sig, fs=F_S)
        _, power_db = compute_power_spectrum(sig, fs=F_S)
        expected_db = 10.0 * np.log10(mag ** 2 + 1e-12)
        np.testing.assert_array_almost_equal(power_db, expected_db, decimal=5)


class TestDetectPeakFrequency:
    """Tepe frekans tespit testleri."""

    def test_skips_dc(self):
        """DC bileseni yuksek olsa bile atlanmali."""
        mag = np.zeros(100)
        mag[0] = 100.0  # DC
        mag[10] = 5.0   # gercek tepe
        freqs = np.linspace(0, 500, 100)
        peak = detect_peak_frequency(freqs, mag)
        assert peak == pytest.approx(freqs[10])

    def test_single_peak(self):
        freqs = np.arange(0, 100, 1.0)
        mag = np.zeros(100)
        mag[25] = 10.0
        peak = detect_peak_frequency(freqs, mag)
        assert peak == pytest.approx(25.0)


class TestProcessFrame:
    """Tam frame isleme testi."""

    def test_returns_all_keys(self):
        sig = np.random.randn(N)
        result = process_frame(sig)
        expected_keys = {"freqs", "magnitude", "power_db", "velocities",
                         "peak_freq", "peak_velocity"}
        assert set(result.keys()) == expected_keys

    def test_velocity_accuracy(self):
        """5 m/s hedef, hiz tahmini yakin olmali."""
        v_true = 5.0
        t, sig = generate_signal(velocity=v_true, duration=N / F_S, snr_db=40.0)
        result = process_frame(sig)
        # FFT cozunurlugu: fs/N ~ 9.8 Hz -> ~0.14 m/s hiz cozunurlugu
        assert result["peak_velocity"] == pytest.approx(v_true, abs=0.2)

    def test_different_windows_same_peak(self):
        """Farkli pencereler ayni tepe frekansini bulmali."""
        t, sig = generate_signal(velocity=10.0, duration=N / F_S, snr_db=40.0)
        peaks = set()
        for wtype in ["hann", "hamming", "blackman"]:
            result = process_frame(sig, window_type=wtype)
            peaks.add(round(result["peak_velocity"], 1))
        # Hepsi ayni hizi (~10.0) bulmali
        assert len(peaks) == 1
