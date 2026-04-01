# tracker.py — Coklu hedef yonetimi (track sistemi)

import numpy as np
from kalman import KalmanFilter


# --------------- Track Durumlari ---------------
STATE_TENTATIVE = "tentative"
STATE_CONFIRMED = "confirmed"
STATE_COASTING = "coasting"
STATE_DELETED = "deleted"


class Track:
    """Tek bir hedefin takip kaydi.

    Her track kendi Kalman Filter instance'ina sahiptir.
    Yasam dongusu: tentative -> confirmed -> coasting -> deleted
                                   ^            |
                                   +------------+  (tekrar tespit)

    Parameters
    ----------
    track_id : int
        Benzersiz track numarasi.
    initial_measurement : np.ndarray
        Ilk olcum [x, y].
    dt : float
        Zaman adimi (saniye).
    confirm_hits : int
        Confirmed durumuna gecis icin gereken ardisik tespit sayisi.
    delete_misses : int
        Tentative track silme icin gereken ardisik kayip sayisi.
    coast_misses : int
        Coasting track silme icin gereken ardisik kayip sayisi.
    process_noise : float
        Kalman Filter surec gurultusu.
    measurement_noise : float
        Kalman Filter olcum gurultusu.
    """

    _next_id = 1

    def __init__(
        self,
        track_id: int | None = None,
        initial_measurement: np.ndarray = None,
        dt: float = 0.1,
        confirm_hits: int = 3,
        delete_misses: int = 5,
        coast_misses: int = 15,
        process_noise: float = 1.0,
        measurement_noise: float = 0.5,
    ):
        if track_id is None:
            self.track_id = Track._next_id
            Track._next_id += 1
        else:
            self.track_id = track_id

        self.state = STATE_TENTATIVE
        self.hits = 1
        self.misses = 0
        self.age = 0
        self.confirm_hits = confirm_hits
        self.delete_misses = delete_misses
        self.coast_misses = coast_misses

        # Durum gecis gecmisi (debug/loglama icin)
        self.state_history: list[tuple[int, str, str]] = []

        self.kf = KalmanFilter(
            dt=dt,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        if initial_measurement is not None:
            self.kf.init_state(x=initial_measurement[0], y=initial_measurement[1])

    def _transition(self, new_state: str):
        """Durum gecisini kaydeder ve uygular."""
        if new_state != self.state:
            self.state_history.append((self.age, self.state, new_state))
            self.state = new_state

    def predict(self) -> np.ndarray:
        """Kalman tahmin adimi.

        Returns
        -------
        np.ndarray
            Tahmin edilen konum [x, y].
        """
        self.kf.predict()
        self.age += 1
        return self.kf.position

    def update(self, measurement: np.ndarray) -> np.ndarray:
        """Olcumle guncelle, hit sayacini artir.

        Parameters
        ----------
        measurement : np.ndarray
            Olcum [x, y].

        Returns
        -------
        np.ndarray
            Guncellenmis konum [x, y].
        """
        self.kf.update(measurement)
        self.hits += 1
        self.misses = 0
        self._update_state_on_hit()
        return self.kf.position

    def mark_missed(self):
        """Olcum atanamadi — kayip sayacini artir."""
        self.misses += 1
        self._update_state_on_miss()

    def _update_state_on_hit(self):
        """Hit sonrasi durum gecislerini kontrol eder."""
        if self.state == STATE_TENTATIVE and self.hits >= self.confirm_hits:
            self._transition(STATE_CONFIRMED)
        elif self.state == STATE_COASTING:
            # Coasting -> confirmed: tek hit yeterli (zaten onaylanmis hedef)
            self._transition(STATE_CONFIRMED)

    def _update_state_on_miss(self):
        """Miss sonrasi durum gecislerini kontrol eder."""
        if self.state == STATE_TENTATIVE:
            if self.misses >= self.delete_misses:
                self._transition(STATE_DELETED)
        elif self.state == STATE_CONFIRMED:
            # Confirmed -> coasting: ilk miss'te hemen
            self._transition(STATE_COASTING)
        elif self.state == STATE_COASTING:
            if self.misses >= self.coast_misses:
                self._transition(STATE_DELETED)

    @property
    def position(self) -> np.ndarray:
        return self.kf.position

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.velocity

    @property
    def is_alive(self) -> bool:
        return self.state != STATE_DELETED

    def __repr__(self) -> str:
        pos = self.position
        return (f"Track(id={self.track_id}, state={self.state}, "
                f"pos=[{pos[0]:.1f}, {pos[1]:.1f}], "
                f"hits={self.hits}, misses={self.misses})")


class Tracker:
    """Coklu hedef takip yoneticisi.

    Nearest Neighbor data association ile olcumleri mevcut
    track'lere atar. Atanamayan olcumlerden yeni track acar.
    Coasting track'ler icin genisletilmis gate mesafesi kullanir.

    Parameters
    ----------
    dt : float
        Zaman adimi (saniye).
    gate_distance : float
        Atama esik mesafesi. Bundan uzak olcumler eslestirilmez.
    confirm_hits : int
        Track onaylama icin ardisik tespit sayisi.
    delete_misses : int
        Tentative track silme icin ardisik kayip sayisi.
    coast_misses : int
        Coasting track silme icin ardisik kayip sayisi.
    coast_gate_factor : float
        Coasting track'ler icin gate carpani.
    process_noise : float
        Kalman Filter surec gurultusu.
    measurement_noise : float
        Kalman Filter olcum gurultusu.
    """

    def __init__(
        self,
        dt: float = 0.1,
        gate_distance: float = 5.0,
        confirm_hits: int = 3,
        delete_misses: int = 5,
        coast_misses: int = 15,
        coast_gate_factor: float = 2.0,
        process_noise: float = 1.0,
        measurement_noise: float = 0.5,
    ):
        self.dt = dt
        self.gate_distance = gate_distance
        self.confirm_hits = confirm_hits
        self.delete_misses = delete_misses
        self.coast_misses = coast_misses
        self.coast_gate_factor = coast_gate_factor
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.tracks: list[Track] = []

    def step(self, measurements: list[np.ndarray]) -> list[Track]:
        """Bir zaman adimi isler: predict -> associate -> update.

        Parameters
        ----------
        measurements : list[np.ndarray]
            Bu adimda alinan olcumler, her biri [x, y].

        Returns
        -------
        list[Track]
            Yasayan track'lerin listesi.
        """
        # 1. Tahmin (coasting dahil tum track'ler)
        for track in self.tracks:
            track.predict()

        # 2. Data association (Nearest Neighbor)
        assigned_tracks, assigned_meas, unassigned_meas = self._associate(measurements)

        # 3. Eslesen track'leri guncelle
        for track_idx, meas_idx in zip(assigned_tracks, assigned_meas):
            self.tracks[track_idx].update(measurements[meas_idx])

        # 4. Eslesmeyen track'leri kayip isle
        matched_track_set = set(assigned_tracks)
        for i, track in enumerate(self.tracks):
            if i not in matched_track_set:
                track.mark_missed()

        # 5. Eslesmeyen olcumlerden yeni track ac
        for meas_idx in unassigned_meas:
            self._create_track(measurements[meas_idx])

        # 6. Silinen track'leri kaldir
        self.tracks = [t for t in self.tracks if t.is_alive]

        return self.tracks

    def _associate(
        self, measurements: list[np.ndarray]
    ) -> tuple[list[int], list[int], list[int]]:
        """Nearest Neighbor data association.

        Her olcum icin en yakin track'i bulur (gate icindeyse).
        Coasting track'ler icin genisletilmis gate kullanilir.
        Greedy atama: en kisa mesafeden baslar.

        Returns
        -------
        assigned_tracks : list[int]
            Eslesen track indeksleri.
        assigned_meas : list[int]
            Eslesen olcum indeksleri.
        unassigned_meas : list[int]
            Eslesmeyen olcum indeksleri.
        """
        n_tracks = len(self.tracks)
        n_meas = len(measurements)

        if n_tracks == 0 or n_meas == 0:
            return [], [], list(range(n_meas))

        # Mesafe matrisi — coasting track'ler icin genis gate
        cost = np.full((n_tracks, n_meas), np.inf)
        for i, track in enumerate(self.tracks):
            if track.state == STATE_COASTING:
                gate = self.gate_distance * self.coast_gate_factor
            else:
                gate = self.gate_distance
            for j, meas in enumerate(measurements):
                dist = np.linalg.norm(track.position - meas)
                if dist <= gate:
                    cost[i, j] = dist

        assigned_tracks = []
        assigned_meas = []
        used_tracks = set()
        used_meas = set()

        # Greedy: en kucuk mesafeden basla
        while True:
            valid = cost.copy()
            for i in used_tracks:
                valid[i, :] = np.inf
            for j in used_meas:
                valid[:, j] = np.inf

            min_val = valid.min()
            if np.isinf(min_val):
                break

            i, j = np.unravel_index(valid.argmin(), valid.shape)
            assigned_tracks.append(i)
            assigned_meas.append(j)
            used_tracks.add(i)
            used_meas.add(j)

        unassigned_meas = [j for j in range(n_meas) if j not in used_meas]
        return assigned_tracks, assigned_meas, unassigned_meas

    def _create_track(self, measurement: np.ndarray):
        """Yeni track olusturur."""
        track = Track(
            initial_measurement=measurement,
            dt=self.dt,
            confirm_hits=self.confirm_hits,
            delete_misses=self.delete_misses,
            coast_misses=self.coast_misses,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
        )
        self.tracks.append(track)

    @property
    def confirmed_tracks(self) -> list[Track]:
        """Onaylanmis ve coasting track'ler (aktif hedefler)."""
        return [t for t in self.tracks
                if t.state in (STATE_CONFIRMED, STATE_COASTING)]

    def __repr__(self) -> str:
        alive = len(self.tracks)
        confirmed = len(self.confirmed_tracks)
        return f"Tracker(alive={alive}, confirmed={confirmed})"


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    meas_noise = 0.3

    targets = [
        {"x0": 0.0, "y0": 0.0, "vx": 3.0, "vy": 0.5},
        {"x0": 10.0, "y0": 10.0, "vx": -1.0, "vy": 2.0},
    ]

    dt = 0.1
    steps = 40
    Track._next_id = 1

    tracker = Tracker(
        dt=dt,
        gate_distance=3.0,
        confirm_hits=3,
        delete_misses=5,
        process_noise=0.5,
        measurement_noise=meas_noise,
    )

    print("=== Coklu Hedef Takibi (2 hedef, 40 adim) ===\n")

    for step in range(steps):
        measurements = []
        for tgt in targets:
            t = (step + 1) * dt
            true_x = tgt["x0"] + tgt["vx"] * t
            true_y = tgt["y0"] + tgt["vy"] * t
            mx = true_x + rng.normal(0, meas_noise)
            my = true_y + rng.normal(0, meas_noise)
            measurements.append(np.array([mx, my]))

        alive = tracker.step(measurements)

        if step < 5 or step >= steps - 3:
            print(f"Adim {step+1:>2}: {tracker}")
            for tr in alive:
                print(f"  {tr}")

    print(f"\nSon durum: {tracker}")
    for tr in tracker.confirmed_tracks:
        print(f"  Track {tr.track_id}: "
              f"pos=[{tr.position[0]:.1f}, {tr.position[1]:.1f}], "
              f"vel=[{tr.velocity[0]:.2f}, {tr.velocity[1]:.2f}] m/s")

    print("\nGercek hizlar:")
    for i, tgt in enumerate(targets):
        print(f"  Hedef {i+1}: vx={tgt['vx']:.2f}, vy={tgt['vy']:.2f} m/s")
