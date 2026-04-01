# data_logger.py — Ham + islanmis radar verisi kayit ve playback

import os
import time
import json
import numpy as np
import h5py


class RadarLogger:
    """Radar verilerini HDF5 formatinda kaydeder.

    Oturum bazli dosya yapisinda ham sinyal, spektrum ve
    track verilerini saklar.

    Dosya yapisi:
        /metadata          — JSON attrs (parametreler, baslangic zamani)
        /frames/frame_XXXX/
            raw_signal     — ham zaman domeni sinyali
            freqs          — frekans ekseni
            magnitude      — FFT buyukluk spektrumu
            power_db       — guc spektrumu (dB)
            detections     — CFAR tespit indeksleri
            threshold      — CFAR esik degerleri
        /tracks/frame_XXXX/
            track_XXXX     — JSON encoded track bilgisi

    Parameters
    ----------
    output_dir : str
        Kayit dizini.
    session_name : str
        Oturum adi. None ise zaman damgasi kullanilir.
    """

    def __init__(self, output_dir: str = "logs", session_name: str = None):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        if session_name is None:
            session_name = time.strftime("session_%Y%m%d_%H%M%S")
        self.session_name = session_name
        self.filepath = os.path.join(output_dir, f"{session_name}.h5")
        self.frame_count = 0
        self.start_time = time.time()

        self.h5 = h5py.File(self.filepath, "w")
        self.h5.attrs["session_name"] = session_name
        self.h5.attrs["start_time"] = self.start_time
        self.h5.attrs["start_time_str"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.h5.create_group("frames")
        self.h5.create_group("tracks")

    def set_metadata(self, **kwargs):
        """Oturum metadata'sina parametre ekler.

        Parameters
        ----------
        **kwargs
            Anahtar-deger ciftleri (fs, n_fft, snr_db, vb.)
        """
        for key, value in kwargs.items():
            self.h5.attrs[key] = value

    def log_frame(
        self,
        raw_signal: np.ndarray,
        freqs: np.ndarray,
        magnitude: np.ndarray,
        power_db: np.ndarray,
        detections: np.ndarray = None,
        threshold: np.ndarray = None,
        tracks: list[dict] = None,
    ):
        """Tek bir frame verisini kaydeder.

        Parameters
        ----------
        raw_signal : np.ndarray
            Ham zaman domeni sinyali.
        freqs : np.ndarray
            Frekans ekseni.
        magnitude : np.ndarray
            FFT buyukluk spektrumu.
        power_db : np.ndarray
            Guc spektrumu (dB).
        detections : np.ndarray
            CFAR tespit indeksleri.
        threshold : np.ndarray
            CFAR esik degerleri.
        tracks : list[dict]
            Aktif track bilgileri.
        """
        frame_key = f"frame_{self.frame_count:04d}"

        # Sinyal ve spektrum
        grp = self.h5["frames"].create_group(frame_key)
        grp.create_dataset("raw_signal", data=raw_signal)
        grp.create_dataset("freqs", data=freqs)
        grp.create_dataset("magnitude", data=magnitude)
        grp.create_dataset("power_db", data=power_db)
        grp.attrs["timestamp"] = time.time()

        if detections is not None:
            grp.create_dataset("detections", data=detections)
        if threshold is not None:
            grp.create_dataset("threshold", data=threshold)

        # Track bilgisi
        if tracks:
            tgrp = self.h5["tracks"].create_group(frame_key)
            for tr in tracks:
                tgrp.attrs[f"track_{tr['track_id']}"] = json.dumps(tr)

        self.frame_count += 1

    def close(self):
        """Dosyayi kapatir, son metadata'yi yazar."""
        self.h5.attrs["end_time"] = time.time()
        self.h5.attrs["total_frames"] = self.frame_count
        self.h5.attrs["duration_sec"] = time.time() - self.start_time
        self.h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class RadarPlayer:
    """Kaydedilmis HDF5 verisini geri okur.

    Parameters
    ----------
    filepath : str
        HDF5 dosya yolu.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.h5 = h5py.File(filepath, "r")

    @property
    def metadata(self) -> dict:
        """Oturum metadata'si."""
        return dict(self.h5.attrs)

    @property
    def total_frames(self) -> int:
        """Toplam frame sayisi."""
        return len(self.h5["frames"])

    def get_frame(self, frame_idx: int) -> dict:
        """Belirli bir frame'in tum verisini okur.

        Parameters
        ----------
        frame_idx : int
            Frame indeksi.

        Returns
        -------
        dict
            raw_signal, freqs, magnitude, power_db,
            detections, threshold, timestamp
        """
        frame_key = f"frame_{frame_idx:04d}"
        grp = self.h5["frames"][frame_key]

        result = {
            "raw_signal": grp["raw_signal"][:],
            "freqs": grp["freqs"][:],
            "magnitude": grp["magnitude"][:],
            "power_db": grp["power_db"][:],
            "timestamp": grp.attrs.get("timestamp", 0.0),
        }

        if "detections" in grp:
            result["detections"] = grp["detections"][:]
        if "threshold" in grp:
            result["threshold"] = grp["threshold"][:]

        return result

    def get_tracks(self, frame_idx: int) -> list[dict]:
        """Belirli bir frame'in track bilgilerini okur.

        Parameters
        ----------
        frame_idx : int
            Frame indeksi.

        Returns
        -------
        list[dict]
            Track kayitlari.
        """
        frame_key = f"frame_{frame_idx:04d}"
        if frame_key not in self.h5["tracks"]:
            return []

        tgrp = self.h5["tracks"][frame_key]
        tracks = []
        for key, val in tgrp.attrs.items():
            tracks.append(json.loads(val))
        return tracks

    def iter_frames(self):
        """Tum frame'leri sirayla okur.

        Yields
        ------
        int
            Frame indeksi.
        dict
            Frame verisi.
        """
        for i in range(self.total_frames):
            yield i, self.get_frame(i)

    def close(self):
        self.h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == "__main__":
    from signal_generator import generate_multi_target, F_S, N
    from fft_processor import apply_window, compute_fft
    from cfar import ca_cfar, cluster_detections
    from tracker import Tracker, Track

    velocities = [2.0, 5.0, 10.0]
    dt = N / F_S
    frames = 15
    Track._next_id = 1

    tracker = Tracker(dt=dt, gate_distance=5.0, confirm_hits=3, delete_misses=5)

    # --- Kayit ---
    print("=== Kayit Basladi ===")
    with RadarLogger(output_dir="logs", session_name="test_session") as logger:
        logger.set_metadata(fs=F_S, n_fft=N, snr_db=30.0, num_targets=len(velocities))

        for f in range(frames):
            t, sig = generate_multi_target(velocities=velocities, duration=dt, snr_db=30.0)
            windowed = apply_window(sig)
            freqs, mag = compute_fft(windowed)
            power = mag ** 2
            power_db = 10.0 * np.log10(power + 1e-12)
            dets, thresh = ca_cfar(power, bias_db=12.0)
            peaks = cluster_detections(dets, power)

            from fft_processor import velocity_from_doppler
            measurements = [np.array([0.0, velocity_from_doppler(freqs[p])]) for p in peaks]
            alive = tracker.step(measurements)

            track_dicts = [
                {"track_id": tr.track_id, "range": round(float(np.linalg.norm(tr.position)), 2),
                 "velocity": round(float(np.linalg.norm(tr.velocity)), 2)}
                for tr in tracker.confirmed_tracks
            ]

            logger.log_frame(
                raw_signal=sig, freqs=freqs, magnitude=mag,
                power_db=power_db, detections=dets, threshold=thresh,
                tracks=track_dicts,
            )

        filepath = logger.filepath

    print(f"Kaydedildi: {filepath}")
    filesize = os.path.getsize(filepath)
    print(f"Dosya boyutu: {filesize / 1024:.1f} KB")

    # --- Playback ---
    print(f"\n=== Playback ({filepath}) ===")
    with RadarPlayer(filepath) as player:
        meta = player.metadata
        print(f"Oturum: {meta['session_name']}")
        print(f"Baslangic: {meta['start_time_str']}")
        print(f"Toplam frame: {player.total_frames}")
        print(f"Parametreler: fs={int(meta['fs'])}, n_fft={int(meta['n_fft'])}, snr={meta['snr_db']} dB")

        print("\nFrame detaylari:")
        for i, frame in player.iter_frames():
            n_dets = len(frame.get("detections", []))
            tracks = player.get_tracks(i)
            if i < 5 or i >= frames - 3:
                print(f"  Frame {i:>2}: signal={len(frame['raw_signal'])} sample, "
                      f"dets={n_dets}, tracks={len(tracks)}")

    # Temizlik
    os.remove(filepath)
    print(f"\nTest dosyasi silindi: {filepath}")
