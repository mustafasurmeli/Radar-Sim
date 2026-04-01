# main.py — Radar Sim pipeline'ini birlestiren ana modul

import argparse
import time
import numpy as np

from config import load_config, get
from signal_generator import F_S, N, generate_multi_target, doppler_frequency
from fft_processor import apply_dc_block, apply_window, compute_fft, velocity_from_doppler
from cfar import ca_cfar, os_cfar, go_cfar, cluster_detections
from tracker import Tracker, Track
from classifier import DopplerClassifier, build_dataset, extract_features_around_peak
from data_logger import RadarLogger, RadarPlayer


# --------------- Varsayilan Parametreler ---------------
DEFAULT_VELOCITIES = [1.4, 5.0, 10.0]
DEFAULT_SNR_DB = 25.0
DEFAULT_FRAMES = 30


def run_simulation(
    velocities: list[float],
    snr_db: float,
    num_frames: int,
    log: bool = True,
    visualize: bool = False,
    classify: bool = True,
):
    """Tam simulasyon dongusu.

    signal -> FFT -> CFAR -> tracker -> classifier -> logger -> visualizer

    Parameters
    ----------
    velocities : list[float]
        Hedef hizlari (m/s).
    snr_db : float
        Sinyal-gurultu orani (dB).
    num_frames : int
        Islenecek frame sayisi.
    log : bool
        HDF5 kayit aktif mi.
    visualize : bool
        Son frame'de dashboard cizilsin mi.
    classify : bool
        Siniflandirma aktif mi.
    """
    cfg = load_config()
    dt = N / F_S
    Track._next_id = 1

    tcfg = cfg["tracker"]
    tracker = Tracker(
        dt=dt,
        gate_distance=tcfg["gate_distance"],
        confirm_hits=tcfg["confirm_hits"],
        delete_misses=tcfg["delete_misses"],
        coast_misses=tcfg["coast_misses"],
        coast_gate_factor=tcfg["coast_gate_factor"],
    )

    # Siniflandirici egit
    clf = None
    if classify:
        print("[*] Siniflandirici egitiliyor...")
        ccfg = cfg["classifier"]
        X, y, _ = build_dataset(samples_per_class=150, seed=42)
        clf = DopplerClassifier(n_estimators=ccfg["n_estimators"], seed=42)
        clf.train(X, y)
        print("[+] Siniflandirici hazir.\n")

    # Logger
    logger = None
    if log:
        logger = RadarLogger(session_name=None)
        logger.set_metadata(
            fs=F_S, n_fft=N, snr_db=snr_db,
            num_targets=len(velocities),
            velocities=str(velocities),
        )

    history = {}
    last_frame_data = None

    scfg = cfg["signal"]
    cfar_cfg = cfg["cfar"]
    cfar_fns = {"ca": ca_cfar, "os": os_cfar, "go": go_cfar}
    cfar_fn = cfar_fns.get(cfar_cfg["type"], ca_cfar)

    print(f"[*] Simulasyon: {len(velocities)} hedef, {num_frames} frame, SNR={snr_db} dB")
    print(f"    Hizlar: {velocities} m/s")
    print("-" * 60)

    t_start = time.time()

    for frame in range(num_frames):
        # 1. Sinyal uret
        t, sig = generate_multi_target(
            velocities=velocities, duration=dt, snr_db=snr_db,
        )

        # 2. DC bloklama + FFT
        if scfg["dc_block_enabled"]:
            sig = apply_dc_block(sig, cutoff_hz=scfg["dc_block_cutoff_hz"],
                                 order=scfg["dc_block_order"])
        windowed = apply_window(sig, window_type=scfg["window"])
        freqs, mag = compute_fft(windowed)
        power = mag ** 2
        power_db = 10.0 * np.log10(power + 1e-12)

        # 3. CFAR
        cfar_kw = dict(num_guard=cfar_cfg["num_guard"],
                       num_ref=cfar_cfg["num_ref"],
                       bias_db=cfar_cfg["bias_db"])
        if cfar_cfg["type"] == "os":
            cfar_kw["k"] = cfar_cfg["os_k"]
        dets, thresh = cfar_fn(power, **cfar_kw)
        peaks = cluster_detections(dets, power)

        # 4. Tespit bazli siniflandirma (track'e atamadan once)
        detection_classes = {}  # meas_idx -> (cls_name, confidence)
        measurements = []
        for meas_idx, p in enumerate(peaks):
            v = velocity_from_doppler(freqs[p])
            measurements.append(np.array([0.0, v]))

            if clf is not None:
                features = extract_features_around_peak(mag, freqs, p)
                cls_name, confidence = clf.predict(features)
                detection_classes[meas_idx] = (cls_name, confidence)

        # 5. Tracker
        alive = tracker.step(measurements)

        # 6. Siniflandirma sonuclarini track'lere ata
        # Tracker._associate greedy NN kullanir; her confirmed track'in
        # en yakin olcumunu bul ve o olcumun sinifini track'e ata.
        track_results = []
        for tr in tracker.confirmed_tracks:
            pos = tr.position
            vel = tr.velocity
            speed = float(np.linalg.norm(vel))
            r = float(np.linalg.norm(pos))

            cls_name, confidence = "", 0.0
            if clf is not None and measurements:
                # Track konumuna en yakin olcumu bul
                dists = [np.linalg.norm(tr.position - m) for m in measurements]
                best_meas = int(np.argmin(dists))
                if best_meas in detection_classes:
                    cls_name, confidence = detection_classes[best_meas]

            track_results.append({
                "track_id": tr.track_id,
                "range": round(r, 2),
                "velocity": round(speed, 2),
                "azimuth": round(float(np.degrees(np.arctan2(pos[0], pos[1]))) % 360, 1),
                "classification": cls_name,
                "confidence": round(float(confidence), 2),
                "timestamp": round(time.time(), 3),
            })

            # Track gecmisi
            if tr.track_id not in history:
                history[tr.track_id] = []
            history[tr.track_id].append(tr.position.copy())

        # 6. Logger
        if logger:
            logger.log_frame(
                raw_signal=sig, freqs=freqs, magnitude=mag,
                power_db=power_db, detections=dets, threshold=thresh,
                tracks=track_results,
            )

        last_frame_data = {
            "freqs": freqs, "power_db": power_db,
            "thresh": thresh, "dets": dets,
            "track_results": track_results,
        }

        # Ilerleme
        if frame < 5 or frame >= num_frames - 3 or (frame + 1) % 10 == 0:
            n_conf = len(tracker.confirmed_tracks)
            print(f"  Frame {frame+1:>3}/{num_frames}: "
                  f"{len(peaks)} tespit, {n_conf} track")
            for r in track_results:
                print(f"    T{r['track_id']}: v={r['velocity']:.2f} m/s, "
                      f"r={r['range']:.2f} m, cls={r['classification']} "
                      f"({r['confidence']:.0%})")

    elapsed = time.time() - t_start
    print("-" * 60)
    print(f"[+] Tamamlandi: {num_frames} frame, {elapsed:.2f} s "
          f"({num_frames/elapsed:.0f} fps)")

    if logger:
        filepath = logger.filepath
        logger.close()
        import os
        size_kb = os.path.getsize(filepath) / 1024
        print(f"[+] Log kaydedildi: {filepath} ({size_kb:.0f} KB)")

    # 7. Visualizer
    if visualize and last_frame_data:
        print("[*] Dashboard olusturuluyor...")
        from visualizer import dashboard
        import matplotlib.pyplot as plt

        track_dicts = [
            {"track_id": r["track_id"], "x": 0.0, "y": r["range"],
             "classification": r["classification"]}
            for r in last_frame_data["track_results"]
        ]

        fig = dashboard(
            freqs=last_frame_data["freqs"],
            power_db=last_frame_data["power_db"],
            threshold=last_frame_data["thresh"],
            detections=last_frame_data["dets"],
            tracks=track_dicts,
            history=history,
        )
        out = "radar_dashboard.png"
        fig.savefig(out, dpi=120, facecolor="black")
        plt.close(fig)
        print(f"[+] Dashboard: {out}")


def run_playback(filepath: str, visualize: bool = False):
    """Kaydedilmis HDF5 verisini geri oynatir.

    Parameters
    ----------
    filepath : str
        HDF5 dosya yolu.
    visualize : bool
        Son frame dashboard'u cizilsin mi.
    """
    print(f"[*] Playback: {filepath}")

    with RadarPlayer(filepath) as player:
        meta = player.metadata
        print(f"    Oturum    : {meta.get('session_name', '?')}")
        print(f"    Baslangic : {meta.get('start_time_str', '?')}")
        print(f"    Toplam    : {player.total_frames} frame")
        print(f"    SNR       : {meta.get('snr_db', '?')} dB")
        print("-" * 60)

        for i, frame in player.iter_frames():
            tracks = player.get_tracks(i)
            n_dets = len(frame.get("detections", []))

            if i < 3 or i >= player.total_frames - 3:
                print(f"  Frame {i:>3}: {n_dets} tespit, {len(tracks)} track")
                for tr in tracks:
                    print(f"    T{tr['track_id']}: v={tr.get('velocity', 0):.2f} m/s, "
                          f"r={tr.get('range', 0):.2f} m")

    print("-" * 60)
    print("[+] Playback tamamlandi.")


def run_serve():
    """WebSocket sunucusunu baslatir."""
    print("[*] WebSocket sunucusu baslatiliyor...")
    print("    http://localhost:8000")
    print("    ws://localhost:8000/ws/radar")
    import uvicorn
    from websocket_server import app
    uvicorn.run(app, host="0.0.0.0", port=8000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Radar Sim — Doppler radar hedef tespit ve takip simulasyonu",
    )
    sub = parser.add_subparsers(dest="mode", help="Calisma modu")

    # sim
    sim = sub.add_parser("sim", help="Simulasyon modu")
    sim.add_argument("--targets", type=float, nargs="+", default=DEFAULT_VELOCITIES,
                     help="Hedef hizlari (m/s)")
    sim.add_argument("--snr", type=float, default=DEFAULT_SNR_DB,
                     help="SNR (dB)")
    sim.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                     help="Frame sayisi")
    sim.add_argument("--no-log", action="store_true",
                     help="HDF5 kayit devre disi")
    sim.add_argument("--no-classify", action="store_true",
                     help="Siniflandirma devre disi")
    sim.add_argument("--visualize", action="store_true",
                     help="Dashboard PNG olustur")

    # playback
    pb = sub.add_parser("playback", help="Kayit oynatma modu")
    pb.add_argument("file", help="HDF5 dosya yolu")
    pb.add_argument("--visualize", action="store_true")

    # serve
    sub.add_parser("serve", help="WebSocket sunucusu")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "sim":
        run_simulation(
            velocities=args.targets,
            snr_db=args.snr,
            num_frames=args.frames,
            log=not args.no_log,
            visualize=args.visualize,
            classify=not args.no_classify,
        )
    elif args.mode == "playback":
        run_playback(args.file, visualize=args.visualize)
    elif args.mode == "serve":
        run_serve()
    else:
        print("Radar Sim — Kullanim:")
        print("  python main.py sim --targets 1.4 5.0 10.0 --snr 25 --frames 30")
        print("  python main.py playback logs/session_xxx.h5")
        print("  python main.py serve")
        print("\nDetay icin: python main.py --help")
