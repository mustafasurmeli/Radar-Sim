# visualizer.py — Radar goruntuleme: PPI, B-Scope, spektrum, track gecmisi

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection


def plot_ppi(
    tracks: list[dict],
    max_range: float = 50.0,
    title: str = "PPI Radar Ekrani",
    ax: plt.Axes = None,
) -> plt.Axes:
    """Plan Position Indicator — kutupsal radar ekrani.

    Parameters
    ----------
    tracks : list[dict]
        Her track icin {"x", "y", "track_id", "classification"(opsiyonel)}.
    max_range : float
        Maksimum gosterim mesafesi (m).
    title : str
        Grafik basligi.
    ax : plt.Axes
        Mevcut polar axes (None ise yeni olusturur).

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(8, 8))

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, max_range)
    ax.set_title(title, pad=20, fontsize=14)

    # Menzil halkalari
    for r in np.linspace(max_range / 4, max_range, 4):
        ax.plot(np.linspace(0, 2 * np.pi, 100), [r] * 100,
                color="green", alpha=0.2, linewidth=0.5)

    # Hedefler
    colors = {"insan": "cyan", "drone": "red", "kus": "yellow", "arac": "magenta"}
    for tr in tracks:
        x, y = tr["x"], tr["y"]
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(x, y)  # N=0, saat yonu
        if r > max_range:
            continue
        cls = tr.get("classification", "")
        color = colors.get(cls, "lime")
        ax.plot(theta, r, "o", color=color, markersize=8)
        label = f"T{tr['track_id']}"
        if cls:
            label += f" ({cls})"
        ax.annotate(label, (theta, r), textcoords="offset points",
                    xytext=(8, 8), color=color, fontsize=8)

    return ax


def plot_bscope(
    tracks: list[dict],
    x_range: tuple[float, float] = (-50.0, 50.0),
    y_range: tuple[float, float] = (0.0, 50.0),
    title: str = "B-Scope Radar Ekrani",
    ax: plt.Axes = None,
) -> plt.Axes:
    """B-Scope — kartezyen radar ekrani (x: cross-range, y: range).

    Parameters
    ----------
    tracks : list[dict]
        Her track icin {"x", "y", "track_id", "classification"(opsiyonel)}.
    x_range : tuple
        X ekseni sinirlari (m).
    y_range : tuple
        Y ekseni sinirlari (m).
    title : str
        Grafik basligi.
    ax : plt.Axes
        Mevcut axes.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    ax.set_facecolor("black")
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_xlabel("Cross-Range (m)", color="green")
    ax.set_ylabel("Range (m)", color="green")
    ax.set_title(title, color="green", fontsize=14)
    ax.tick_params(colors="green")
    ax.grid(True, color="green", alpha=0.2)

    colors = {"insan": "cyan", "drone": "red", "kus": "yellow", "arac": "magenta"}
    for tr in tracks:
        cls = tr.get("classification", "")
        color = colors.get(cls, "lime")
        ax.plot(tr["x"], tr["y"], "o", color=color, markersize=10)
        label = f"T{tr['track_id']}"
        if cls:
            label += f" ({cls})"
        ax.annotate(label, (tr["x"], tr["y"]), textcoords="offset points",
                    xytext=(8, 8), color=color, fontsize=9)

    return ax


def plot_spectrum(
    freqs: np.ndarray,
    power_db: np.ndarray,
    threshold: np.ndarray = None,
    detections: np.ndarray = None,
    title: str = "Guc Spektrumu + CFAR Esigi",
    ax: plt.Axes = None,
) -> plt.Axes:
    """Guc spektrumu + CFAR esigi overlay.

    Parameters
    ----------
    freqs : np.ndarray
        Frekans ekseni (Hz).
    power_db : np.ndarray
        Guc spektrumu (dB).
    threshold : np.ndarray
        CFAR esik degerleri (lineer). None ise gosterilmez.
    detections : np.ndarray
        Tespit edilen indeksler. None ise isaretlenmez.
    title : str
        Grafik basligi.
    ax : plt.Axes
        Mevcut axes.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(freqs, power_db, color="cyan", linewidth=0.8, label="Spektrum")

    if threshold is not None:
        thresh_db = 10.0 * np.log10(threshold + 1e-12)
        ax.plot(freqs, thresh_db, color="red", linewidth=1.0,
                linestyle="--", label="CFAR Esigi")

    if detections is not None and len(detections) > 0:
        ax.plot(freqs[detections], power_db[detections], "^",
                color="yellow", markersize=6, label="Tespit")

    ax.set_facecolor("black")
    ax.set_xlabel("Frekans (Hz)", color="green")
    ax.set_ylabel("Guc (dB)", color="green")
    ax.set_title(title, color="green", fontsize=13)
    ax.tick_params(colors="green")
    ax.legend(facecolor="black", edgecolor="green", labelcolor="green")
    ax.grid(True, color="green", alpha=0.15)

    return ax


def plot_tracks_history(
    history: dict[int, list[np.ndarray]],
    title: str = "Track Gecmisi",
    ax: plt.Axes = None,
) -> plt.Axes:
    """Track gecmisi — her hedefin iz haritasi.

    Parameters
    ----------
    history : dict[int, list[np.ndarray]]
        {track_id: [pos_0, pos_1, ...]} — her pos [x, y].
    title : str
        Grafik basligi.
    ax : plt.Axes
        Mevcut axes.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    ax.set_facecolor("black")
    ax.set_title(title, color="green", fontsize=14)
    ax.set_xlabel("X (m)", color="green")
    ax.set_ylabel("Y (m)", color="green")
    ax.tick_params(colors="green")
    ax.grid(True, color="green", alpha=0.15)

    palette = ["cyan", "red", "yellow", "magenta", "lime", "orange"]

    for idx, (track_id, positions) in enumerate(history.items()):
        if len(positions) < 2:
            continue
        pts = np.array(positions)
        color = palette[idx % len(palette)]

        # Soluklasen iz (eski = seffaf, yeni = parlak)
        segments = []
        for i in range(len(pts) - 1):
            segments.append([pts[i], pts[i + 1]])
        alphas = np.linspace(0.15, 1.0, len(segments))
        colors_rgba = []
        base = plt.cm.colors.to_rgba(color)
        for a in alphas:
            colors_rgba.append((*base[:3], a))

        lc = LineCollection(segments, colors=colors_rgba, linewidths=2)
        ax.add_collection(lc)

        # Son konum
        ax.plot(pts[-1, 0], pts[-1, 1], "o", color=color, markersize=10)
        ax.annotate(f"T{track_id}", (pts[-1, 0], pts[-1, 1]),
                    textcoords="offset points", xytext=(8, 8),
                    color=color, fontsize=10, fontweight="bold")

    ax.autoscale()
    return ax


def dashboard(
    freqs: np.ndarray,
    power_db: np.ndarray,
    threshold: np.ndarray,
    detections: np.ndarray,
    tracks: list[dict],
    history: dict[int, list[np.ndarray]],
    max_range: float = 50.0,
) -> plt.Figure:
    """4-panel radar dashboard: spektrum + PPI + B-Scope + track gecmisi.

    Parameters
    ----------
    freqs : np.ndarray
        Frekans ekseni.
    power_db : np.ndarray
        Guc spektrumu (dB).
    threshold : np.ndarray
        CFAR esigi (lineer).
    detections : np.ndarray
        CFAR tespit indeksleri.
    tracks : list[dict]
        Aktif track'ler.
    history : dict
        Track gecmisi.
    max_range : float
        PPI menzil siniri.

    Returns
    -------
    plt.Figure
    """
    fig = plt.figure(figsize=(18, 12), facecolor="black")
    fig.suptitle("RADAR SIM — Canli Dashboard", color="green",
                 fontsize=16, fontweight="bold")

    # Sol ust: Spektrum
    ax1 = fig.add_subplot(2, 2, 1)
    plot_spectrum(freqs, power_db, threshold, detections, ax=ax1)

    # Sag ust: PPI
    ax2 = fig.add_subplot(2, 2, 2, projection="polar")
    plot_ppi(tracks, max_range=max_range, ax=ax2)

    # Sol alt: B-Scope
    ax3 = fig.add_subplot(2, 2, 3)
    plot_bscope(tracks, ax=ax3)

    # Sag alt: Track gecmisi
    ax4 = fig.add_subplot(2, 2, 4)
    plot_tracks_history(history, ax=ax4)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


if __name__ == "__main__":
    from signal_generator import generate_multi_target, F_S, N
    from fft_processor import apply_window, compute_fft
    from cfar import ca_cfar, cluster_detections
    from tracker import Tracker, Track

    # --- Senaryo: 3 hedef, 30 adim ---
    targets = [
        {"x0": 5.0, "y0": 10.0, "vx": 2.0, "vy": 1.0, "cls": "insan"},
        {"x0": -10.0, "y0": 20.0, "vx": -3.0, "vy": 5.0, "cls": "drone"},
        {"x0": 15.0, "y0": 30.0, "vx": 1.0, "vy": -2.0, "cls": "arac"},
    ]

    dt = 0.1
    steps = 30
    Track._next_id = 1
    rng = np.random.default_rng(42)

    tracker = Tracker(dt=dt, gate_distance=4.0, confirm_hits=3, delete_misses=5)
    history = {}

    for step in range(steps):
        t_now = (step + 1) * dt
        measurements = []
        for tgt in targets:
            mx = tgt["x0"] + tgt["vx"] * t_now + rng.normal(0, 0.3)
            my = tgt["y0"] + tgt["vy"] * t_now + rng.normal(0, 0.3)
            measurements.append(np.array([mx, my]))

        alive = tracker.step(measurements)
        for tr in alive:
            if tr.track_id not in history:
                history[tr.track_id] = []
            history[tr.track_id].append(tr.position.copy())

    # Son frame icin spektrum
    velocities = [2.24, 5.83, 2.24]  # yaklasik hizlar
    t, sig = generate_multi_target(velocities=velocities, duration=N / F_S, snr_db=25.0)
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    power = mag ** 2
    power_db = 10.0 * np.log10(power + 1e-12)
    dets, thresh = ca_cfar(power, bias_db=12.0)

    # Track bilgisini dict'e cevir
    track_dicts = []
    cls_map = {1: "insan", 2: "drone", 3: "arac"}
    for tr in tracker.confirmed_tracks:
        track_dicts.append({
            "track_id": tr.track_id,
            "x": tr.position[0],
            "y": tr.position[1],
            "classification": cls_map.get(tr.track_id, ""),
        })

    # Dashboard ciz
    fig = dashboard(
        freqs=freqs, power_db=power_db,
        threshold=thresh, detections=dets,
        tracks=track_dicts, history=history,
    )

    plt.savefig("radar_dashboard.png", dpi=120, facecolor="black")
    print("Dashboard kaydedildi: radar_dashboard.png")
    print(f"Aktif track sayisi: {len(tracker.confirmed_tracks)}")
    for tr in tracker.confirmed_tracks:
        cls = cls_map.get(tr.track_id, "?")
        print(f"  T{tr.track_id} ({cls}): pos=[{tr.position[0]:.1f}, {tr.position[1]:.1f}]")
