# live_dashboard.py — Gercek zamanli animasyonlu radar dashboard

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

from signal_generator import F_S, N, generate_multi_target, doppler_frequency
from fft_processor import apply_window, compute_fft, velocity_from_doppler
from cfar import ca_cfar, cluster_detections
from tracker import Tracker, Track


# --------------- Senaryo Tanimlari ---------------

SCENARIOS = {
    "basit": {
        "targets": [
            {"x0": 5.0, "y0": 10.0, "vx": 2.0, "vy": 1.5},
            {"x0": -10.0, "y0": 20.0, "vx": -1.5, "vy": 3.0},
            {"x0": 15.0, "y0": 30.0, "vx": 0.5, "vy": -1.0},
        ],
        "snr_db": 25.0,
        "description": "3 sabit hizli hedef",
    },
    "yogun": {
        "targets": [
            {"x0": 0.0, "y0": 5.0, "vx": 3.0, "vy": 1.0},
            {"x0": -5.0, "y0": 15.0, "vx": -2.0, "vy": 4.0},
            {"x0": 10.0, "y0": 25.0, "vx": 1.0, "vy": -2.0},
            {"x0": -15.0, "y0": 10.0, "vx": 2.5, "vy": 2.5},
            {"x0": 20.0, "y0": 35.0, "vx": -1.0, "vy": -1.5},
        ],
        "snr_db": 20.0,
        "description": "5 hedef, dusuk SNR",
    },
    "hizli": {
        "targets": [
            {"x0": 0.0, "y0": 5.0, "vx": 8.0, "vy": 3.0},
            {"x0": 10.0, "y0": 10.0, "vx": -5.0, "vy": 6.0},
        ],
        "snr_db": 30.0,
        "description": "2 hizli hedef",
    },
}


class LiveDashboard:
    """Gercek zamanli 4-panel radar dashboard.

    Paneller:
        Sol ust  : Guc spektrumu + CFAR esigi
        Sag ust  : PPI (kutupsal) radar ekrani
        Sol alt  : B-Scope (kartezyen) radar ekrani
        Sag alt  : Track gecmisi (izler)

    Parameters
    ----------
    scenario : str
        Senaryo adi ("basit", "yogun", "hizli").
    max_range : float
        PPI ve B-Scope menzil siniri (m).
    interval_ms : int
        Frame arasi sure (ms). Dusuk = hizli animasyon.
    trail_length : int
        Track izinin maksimum uzunlugu (adim).
    """

    def __init__(
        self,
        scenario: str = "basit",
        max_range: float = 60.0,
        interval_ms: int = 100,
        trail_length: int = 50,
    ):
        sc = SCENARIOS[scenario]
        self.targets = sc["targets"]
        self.snr_db = sc["snr_db"]
        self.max_range = max_range
        self.interval_ms = interval_ms
        self.trail_length = trail_length
        self.dt = N / F_S
        self.step = 0

        self.rng = np.random.default_rng(42)
        Track._next_id = 1
        self.tracker = Tracker(
            dt=self.dt, gate_distance=4.0,
            confirm_hits=3, delete_misses=5,
        )
        self.history: dict[int, list[np.ndarray]] = {}

        self._setup_figure()
        print(f"[*] Senaryo: {sc['description']}")
        print(f"    {len(self.targets)} hedef, SNR={self.snr_db} dB")
        print(f"    Kapatmak icin pencereyi kapat veya Ctrl+C")

    def _setup_figure(self):
        """Figure ve axes olusturur."""
        self.fig = plt.figure(figsize=(16, 10), facecolor="black")
        self.fig.suptitle("RADAR SIM — Canli Dashboard",
                          color="lime", fontsize=15, fontweight="bold")

        # Sol ust: Spektrum
        self.ax_spec = self.fig.add_subplot(2, 2, 1)
        self._style_cartesian(self.ax_spec, "Guc Spektrumu + CFAR", "Frekans (Hz)", "Guc (dB)")

        # Sag ust: PPI
        self.ax_ppi = self.fig.add_subplot(2, 2, 2, projection="polar")
        self._style_ppi(self.ax_ppi)

        # Sol alt: B-Scope
        self.ax_bscope = self.fig.add_subplot(2, 2, 3)
        self._style_cartesian(self.ax_bscope, "B-Scope", "Cross-Range (m)", "Range (m)")

        # Sag alt: Track gecmisi
        self.ax_trail = self.fig.add_subplot(2, 2, 4)
        self._style_cartesian(self.ax_trail, "Track Gecmisi", "X (m)", "Y (m)")

        # Durum metni
        self.status_text = self.fig.text(
            0.02, 0.01, "", color="lime", fontsize=9,
            family="monospace",
        )

        self.fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    def _style_cartesian(self, ax, title, xlabel, ylabel):
        ax.set_facecolor("black")
        ax.set_title(title, color="lime", fontsize=11)
        ax.set_xlabel(xlabel, color="green", fontsize=9)
        ax.set_ylabel(ylabel, color="green", fontsize=9)
        ax.tick_params(colors="green", labelsize=8)
        ax.grid(True, color="green", alpha=0.15)

    def _style_ppi(self, ax):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlim(0, self.max_range)
        ax.set_title("PPI Radar", pad=15, color="lime", fontsize=11)
        ax.tick_params(colors="green", labelsize=7)
        ax.set_facecolor("black")

    def _simulate_step(self):
        """Bir adim simulasyon: olcum uret, pipeline isle."""
        self.step += 1
        t_now = self.step * self.dt

        # Hedef konumlari + olcum gurultusu
        measurements = []
        true_positions = []
        velocities_for_signal = []

        for tgt in self.targets:
            tx = tgt["x0"] + tgt["vx"] * t_now
            ty = tgt["y0"] + tgt["vy"] * t_now
            true_positions.append((tx, ty))
            speed = np.sqrt(tgt["vx"]**2 + tgt["vy"]**2)
            velocities_for_signal.append(speed)

            mx = tx + self.rng.normal(0, 0.3)
            my = ty + self.rng.normal(0, 0.3)
            measurements.append(np.array([mx, my]))

        # Tracker
        alive = self.tracker.step(measurements)
        for tr in alive:
            if tr.track_id not in self.history:
                self.history[tr.track_id] = []
            self.history[tr.track_id].append(tr.position.copy())
            if len(self.history[tr.track_id]) > self.trail_length:
                self.history[tr.track_id] = self.history[tr.track_id][-self.trail_length:]

        # Spektrum (hedef hizlarindan)
        t, sig = generate_multi_target(
            velocities=velocities_for_signal, duration=self.dt, snr_db=self.snr_db,
        )
        windowed = apply_window(sig)
        freqs, mag = compute_fft(windowed)
        power = mag ** 2
        power_db = 10.0 * np.log10(power + 1e-12)
        dets, thresh = ca_cfar(power, bias_db=12.0)
        thresh_db = 10.0 * np.log10(thresh + 1e-12)

        return {
            "freqs": freqs, "power_db": power_db,
            "thresh_db": thresh_db, "dets": dets,
            "alive": alive,
        }

    def _update(self, frame_num):
        """Animasyon frame guncelleme."""
        data = self._simulate_step()
        freqs = data["freqs"]
        power_db = data["power_db"]
        thresh_db = data["thresh_db"]
        dets = data["dets"]
        alive = data["alive"]
        confirmed = self.tracker.confirmed_tracks
        palette = ["cyan", "red", "yellow", "magenta", "lime", "orange", "white"]

        # --- Spektrum ---
        self.ax_spec.clear()
        self._style_cartesian(self.ax_spec, "Guc Spektrumu + CFAR", "Frekans (Hz)", "Guc (dB)")
        self.ax_spec.plot(freqs, power_db, color="cyan", linewidth=0.7)
        self.ax_spec.plot(freqs, thresh_db, color="red", linewidth=0.8, linestyle="--")
        if len(dets) > 0:
            self.ax_spec.plot(freqs[dets], power_db[dets], "^",
                              color="yellow", markersize=4)
        self.ax_spec.set_xlim(0, freqs[-1])
        ymin = max(np.min(power_db), -80)
        self.ax_spec.set_ylim(ymin, np.max(power_db) + 5)

        # --- PPI ---
        self.ax_ppi.clear()
        self._style_ppi(self.ax_ppi)
        for i, tr in enumerate(confirmed):
            x, y = tr.position
            r = np.sqrt(x**2 + y**2)
            theta = np.arctan2(x, y)
            color = palette[i % len(palette)]
            self.ax_ppi.plot(theta, r, "o", color=color, markersize=8)
            self.ax_ppi.annotate(f"T{tr.track_id}",
                                 (theta, r), textcoords="offset points",
                                 xytext=(6, 6), color=color, fontsize=8)

        # --- B-Scope ---
        self.ax_bscope.clear()
        self._style_cartesian(self.ax_bscope, "B-Scope", "Cross-Range (m)", "Range (m)")
        for i, tr in enumerate(confirmed):
            x, y = tr.position
            color = palette[i % len(palette)]
            self.ax_bscope.plot(x, y, "o", color=color, markersize=9)
            self.ax_bscope.annotate(f"T{tr.track_id}",
                                    (x, y), textcoords="offset points",
                                    xytext=(6, 6), color=color, fontsize=9)
        mr = self.max_range
        self.ax_bscope.set_xlim(-mr, mr)
        self.ax_bscope.set_ylim(-mr / 4, mr)

        # --- Track gecmisi ---
        self.ax_trail.clear()
        self._style_cartesian(self.ax_trail, "Track Gecmisi", "X (m)", "Y (m)")
        for i, (tid, positions) in enumerate(self.history.items()):
            if len(positions) < 2:
                continue
            pts = np.array(positions)
            color = palette[i % len(palette)]
            base_rgba = plt.cm.colors.to_rgba(color)

            segments = [[pts[j], pts[j + 1]] for j in range(len(pts) - 1)]
            alphas = np.linspace(0.1, 1.0, len(segments))
            colors_rgba = [(*base_rgba[:3], a) for a in alphas]

            lc = LineCollection(segments, colors=colors_rgba, linewidths=2)
            self.ax_trail.add_collection(lc)
            self.ax_trail.plot(pts[-1, 0], pts[-1, 1], "o", color=color, markersize=8)
            self.ax_trail.annotate(f"T{tid}", (pts[-1, 0], pts[-1, 1]),
                                   textcoords="offset points", xytext=(6, 6),
                                   color=color, fontsize=9, fontweight="bold")
        self.ax_trail.autoscale()
        self.ax_trail.relim()

        # --- Durum metni ---
        n_alive = len(alive)
        n_conf = len(confirmed)
        self.status_text.set_text(
            f"Frame: {self.step:<5}  "
            f"Alive: {n_alive}  Confirmed: {n_conf}  "
            f"CFAR dets: {len(dets)}"
        )

    def run(self):
        """Animasyonu baslatir."""
        self.anim = FuncAnimation(
            self.fig, self._update,
            interval=self.interval_ms,
            cache_frame_data=False,
        )
        plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Canli Radar Dashboard")
    parser.add_argument("--senaryo", choices=list(SCENARIOS.keys()),
                        default="basit", help="Senaryo secimi")
    parser.add_argument("--hiz", type=int, default=100,
                        help="Frame arasi sure (ms). Dusuk = hizli")
    parser.add_argument("--menzil", type=float, default=60.0,
                        help="Maksimum gosterim menzili (m)")
    args = parser.parse_args()

    dashboard = LiveDashboard(
        scenario=args.senaryo,
        interval_ms=args.hiz,
        max_range=args.menzil,
    )
    dashboard.run()
