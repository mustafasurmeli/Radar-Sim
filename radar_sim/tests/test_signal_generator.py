# test_signal_generator.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from signal_generator import (
    C, F_0, F_S, N,
    doppler_frequency, velocity_from_doppler,
    generate_signal, generate_multi_target, generate_chirp,
)


class TestDopplerConversion:
    """Doppler donusum fonksiyonlari testleri."""

    def test_zero_velocity(self):
        assert doppler_frequency(0.0) == 0.0

    def test_positive_velocity(self):
        f_d = doppler_frequency(5.0)
        expected = (2.0 * 5.0 * F_0) / C
        assert f_d == pytest.approx(expected)

    def test_negative_velocity(self):
        f_d = doppler_frequency(-5.0)
        assert f_d < 0.0
        assert f_d == pytest.approx(-doppler_frequency(5.0))

    def test_roundtrip(self):
        """v -> f_d -> v dongusu kayipsiz olmali."""
        for v in [0.0, 1.4, 5.0, 10.0, 50.0, -3.0]:
            f_d = doppler_frequency(v)
            v_back = velocity_from_doppler(f_d)
            assert v_back == pytest.approx(v, abs=1e-10)

    def test_known_value(self):
        """1.4 m/s yuruyus hizi ~ 98.3 Hz olmali."""
        f_d = doppler_frequency(1.4)
        assert f_d == pytest.approx(98.3, abs=0.5)


class TestGenerateSignal:
    """Tek hedef sinyal uretimi testleri."""

    def test_output_shape(self):
        t, sig = generate_signal(velocity=5.0, duration=0.1, fs=F_S)
        expected_len = int(0.1 * F_S)
        assert len(t) == expected_len
        assert len(sig) == expected_len

    def test_zero_velocity_dc(self):
        """v=0 -> f_d=0, sinyal tamamen gurultu olmali."""
        t, sig = generate_signal(velocity=0.0, duration=0.1, snr_db=20.0)
        # Saf sinus sin(0*t) = 0, sinyal gürültüden ibaret
        assert np.mean(sig) == pytest.approx(0.0, abs=0.1)

    def test_snr_scaling(self):
        """Yuksek SNR -> dusuk gurultu, sinyal std ~0.707 (sinusin std'si)."""
        t, sig = generate_signal(velocity=5.0, duration=0.5, snr_db=60.0)
        # sin dalganin teorik std = 1/sqrt(2) ~ 0.707
        assert np.std(sig) == pytest.approx(1.0 / np.sqrt(2), abs=0.05)

    def test_different_fs(self):
        t, sig = generate_signal(velocity=5.0, duration=0.1, fs=10000)
        assert len(t) == 1000


class TestGenerateMultiTarget:
    """Coklu hedef sinyal uretimi testleri."""

    def test_output_length(self):
        t, sig = generate_multi_target(velocities=[1.0, 5.0], duration=0.1)
        assert len(t) == int(0.1 * F_S)
        assert len(sig) == len(t)

    def test_single_equals_generate_signal(self):
        """Tek hedefli multi_target, generate_signal ile ayni uzunlukta olmali."""
        t1, _ = generate_signal(velocity=5.0, duration=0.1)
        t2, _ = generate_multi_target(velocities=[5.0], duration=0.1)
        assert len(t1) == len(t2)

    def test_amplitude_increases_with_targets(self):
        """Daha fazla hedef -> daha yuksek sinyal std."""
        np.random.seed(42)
        _, sig1 = generate_multi_target(velocities=[5.0], duration=0.5, snr_db=60.0)
        np.random.seed(42)
        _, sig3 = generate_multi_target(velocities=[3.0, 5.0, 10.0], duration=0.5, snr_db=60.0)
        assert np.std(sig3) > np.std(sig1)


class TestGenerateChirp:
    """Chirp sinyal uretimi testleri."""

    def test_output_length(self):
        t, sig = generate_chirp(v_start=2.0, v_end=8.0, duration=0.1)
        assert len(t) == int(0.1 * F_S)

    def test_constant_chirp(self):
        """v_start == v_end -> sabit frekanslı sinyal, generate_signal'a benzer."""
        t, sig = generate_chirp(v_start=5.0, v_end=5.0, duration=0.1, snr_db=60.0)
        assert np.std(sig) == pytest.approx(1.0 / np.sqrt(2), abs=0.05)

    def test_chirp_not_constant(self):
        """Farkli baslangic/bitis -> sinyal sabit frekansli olmamali."""
        t, sig = generate_chirp(v_start=2.0, v_end=10.0, duration=0.5, snr_db=60.0)
        # Ilk ve son ceyregin FFT tepe frekanslari farkli olmali
        quarter = len(sig) // 4
        fft1 = np.abs(np.fft.rfft(sig[:quarter]))
        fft2 = np.abs(np.fft.rfft(sig[-quarter:]))
        peak1 = np.argmax(fft1[1:]) + 1
        peak2 = np.argmax(fft2[1:]) + 1
        assert peak1 != peak2
