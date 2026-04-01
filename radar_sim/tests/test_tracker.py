# test_tracker.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from tracker import (
    Track, Tracker,
    STATE_TENTATIVE, STATE_CONFIRMED, STATE_COASTING, STATE_DELETED,
)


class TestTrackLifecycle:
    """Track durum gecis testleri."""

    def test_initial_state_tentative(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]))
        assert tr.state == STATE_TENTATIVE

    def test_tentative_to_confirmed(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]), confirm_hits=3)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # hit 2
        assert tr.state == STATE_TENTATIVE
        tr.predict(); tr.update(np.array([0.2, 0.2]))  # hit 3
        assert tr.state == STATE_CONFIRMED

    def test_confirmed_to_coasting_on_first_miss(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]), confirm_hits=2)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # hit 2 -> confirmed
        assert tr.state == STATE_CONFIRMED
        tr.predict(); tr.mark_missed()
        assert tr.state == STATE_COASTING

    def test_coasting_to_confirmed_on_single_hit(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]), confirm_hits=2)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # confirmed
        tr.predict(); tr.mark_missed()                  # coasting
        assert tr.state == STATE_COASTING
        tr.predict(); tr.update(np.array([0.3, 0.3]))  # tek hit -> confirmed
        assert tr.state == STATE_CONFIRMED

    def test_coasting_to_deleted(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]),
                   confirm_hits=2, coast_misses=5)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # confirmed
        for _ in range(5):
            tr.predict(); tr.mark_missed()
        assert tr.state == STATE_DELETED

    def test_confirmed_never_directly_deleted(self):
        """Confirmed -> deleted OLMAZ, her zaman coasting'den gecer."""
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]),
                   confirm_hits=2, delete_misses=2, coast_misses=3)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # confirmed
        tr.predict(); tr.mark_missed()  # 1 miss
        assert tr.state == STATE_COASTING  # coasting, deleted degil!
        tr.predict(); tr.mark_missed()  # 2 miss
        assert tr.state == STATE_COASTING  # hala coasting (coast_misses=3)
        tr.predict(); tr.mark_missed()  # 3 miss
        assert tr.state == STATE_DELETED

    def test_tentative_to_deleted(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]),
                   confirm_hits=3, delete_misses=2)
        tr.predict(); tr.mark_missed()
        assert tr.state == STATE_TENTATIVE
        tr.predict(); tr.mark_missed()
        assert tr.state == STATE_DELETED

    def test_state_history_recorded(self):
        Track._next_id = 1
        tr = Track(initial_measurement=np.array([0.0, 0.0]), confirm_hits=2)
        tr.predict(); tr.update(np.array([0.1, 0.1]))  # confirmed
        tr.predict(); tr.mark_missed()                  # coasting
        tr.predict(); tr.update(np.array([0.3, 0.3]))  # confirmed
        assert len(tr.state_history) == 3
        assert tr.state_history[0][2] == STATE_CONFIRMED
        assert tr.state_history[1][2] == STATE_COASTING
        assert tr.state_history[2][2] == STATE_CONFIRMED


class TestCoastingBasic:
    """Test A — Temel coasting: kaybolma ve geri gelme."""

    def test_track_id_preserved_through_coasting(self):
        """1 hedef: 30 frame gorunur, 10 frame kaybolur, 20 frame geri gelir.
        Track ID tum sure boyunca AYNI kalmali."""
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=3.0, confirm_hits=3,
                          delete_misses=5, coast_misses=15)
        rng = np.random.default_rng(42)
        vx, vy = 2.0, 1.0

        track_id_at_frame_3 = None
        track_id_at_frame_41 = None

        for i in range(60):
            t = (i + 1) * 0.1
            if i < 30 or i >= 40:
                mx = vx * t + rng.normal(0, 0.2)
                my = vy * t + rng.normal(0, 0.2)
                meas = [np.array([mx, my])]
            else:
                meas = []

            alive = tracker.step(meas)

            if i == 2:  # frame 3
                confirmed = [tr for tr in alive if tr.state == STATE_CONFIRMED]
                if confirmed:
                    track_id_at_frame_3 = confirmed[0].track_id
            if i == 40:  # frame 41
                confirmed = tracker.confirmed_tracks
                if confirmed:
                    track_id_at_frame_41 = confirmed[0].track_id

        assert track_id_at_frame_3 is not None, "Frame 3: confirmed track yok"
        assert track_id_at_frame_41 is not None, "Frame 41: confirmed track yok"
        assert track_id_at_frame_3 == track_id_at_frame_41, \
            f"ID degisti: {track_id_at_frame_3} -> {track_id_at_frame_41}"

    def test_state_transitions_correct(self):
        """Frame 3: confirmed, Frame 31: coasting, Frame 41: confirmed."""
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=3.0, confirm_hits=3,
                          delete_misses=5, coast_misses=15)
        rng = np.random.default_rng(42)

        states_at = {}
        for i in range(60):
            t = (i + 1) * 0.1
            if i < 30 or i >= 40:
                meas = [np.array([2.0 * t + rng.normal(0, 0.2),
                                  1.0 * t + rng.normal(0, 0.2)])]
            else:
                meas = []

            tracker.step(meas)

            if i in [2, 30, 40]:
                for tr in tracker.tracks:
                    if tr.track_id == 1:
                        states_at[i] = tr.state

        assert states_at.get(2) == STATE_CONFIRMED
        assert states_at.get(30) == STATE_COASTING
        assert states_at.get(40) == STATE_CONFIRMED


class TestCoastingTimeout:
    """Test B — Coasting timeout: coast_misses asilirsa silinir."""

    def test_coasting_deleted_after_timeout(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=3.0, confirm_hits=3,
                          delete_misses=5, coast_misses=15)
        rng = np.random.default_rng(42)

        deleted_frame = None
        for i in range(50):
            t = (i + 1) * 0.1
            if i < 20:
                meas = [np.array([2.0 * t + rng.normal(0, 0.2),
                                  1.0 * t + rng.normal(0, 0.2)])]
            else:
                meas = []

            alive = tracker.step(meas)

            if i >= 20 and len(alive) == 0 and deleted_frame is None:
                deleted_frame = i + 1

        # coast_misses=15, coasting frame 21'de baslar (miss=1), frame 35'te silinir (miss=15)
        assert deleted_frame is not None
        assert deleted_frame == 35


class TestCoastingPredict:
    """Test C — Coasting sirasinda predict devam ediyor."""

    def test_position_advances_during_coasting(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=5.0, confirm_hits=3,
                          delete_misses=5, coast_misses=15)
        rng = np.random.default_rng(42)

        vx, vy = 10.0, 5.0
        pos_at_coast_start = None
        pos_at_coast_end = None

        for i in range(35):
            t = (i + 1) * 0.1
            if i < 20:
                meas = [np.array([vx * t + rng.normal(0, 0.2),
                                  vy * t + rng.normal(0, 0.2)])]
            else:
                meas = []

            tracker.step(meas)

            if i == 20:  # coasting basladiktan 1 frame sonra
                for tr in tracker.tracks:
                    if tr.track_id == 1:
                        pos_at_coast_start = tr.position.copy()
            if i == 30:  # 10 frame coasting sonrasi
                for tr in tracker.tracks:
                    if tr.track_id == 1:
                        pos_at_coast_end = tr.position.copy()

        assert pos_at_coast_start is not None
        assert pos_at_coast_end is not None
        # x yonunde ~10*0.1*10 = 10 m ilerleme bekleniyor
        dx = pos_at_coast_end[0] - pos_at_coast_start[0]
        assert dx > 5.0, f"Coasting sirasinda x ilerlemesi cok az: {dx:.2f}"


class TestCoastingTwoTargets:
    """Test D — Iki track, biri coasting."""

    def test_two_tracks_one_coasting(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=5.0, confirm_hits=3,
                          delete_misses=5, coast_misses=15)
        rng = np.random.default_rng(42)

        for i in range(45):
            t = (i + 1) * 0.1
            meas = []
            # T1: surekli gorunur
            meas.append(np.array([3.0 * t + rng.normal(0, 0.2),
                                  1.0 * t + rng.normal(0, 0.2)]))
            # T2: frame 20'de kaybolur, frame 30'da geri gelir
            if i < 20 or i >= 30:
                meas.append(np.array([10.0 - 1.0 * t + rng.normal(0, 0.2),
                                      20.0 + 2.0 * t + rng.normal(0, 0.2)]))

            tracker.step(meas)

        # Iki track hayatta ve confirmed olmali
        confirmed = tracker.confirmed_tracks
        ids = sorted([tr.track_id for tr in confirmed])
        assert len(confirmed) == 2, f"Beklenen 2, bulunan {len(confirmed)}"
        assert ids == [1, 2], f"ID'ler korunmadi: {ids}"


class TestTrackerBasic:
    """Mevcut temel tracker testleri."""

    def test_empty_measurements(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1)
        result = tracker.step([])
        assert len(result) == 0

    def test_single_target_confirmation(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=5.0, confirm_hits=3)
        for _ in range(3):
            tracker.step([np.array([1.0, 1.0])])
        assert len(tracker.confirmed_tracks) == 1

    def test_track_id_not_reused(self):
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=3.0, confirm_hits=1,
                          delete_misses=2, coast_misses=2)
        tracker.step([np.array([1.0, 1.0])])
        # Kaybet
        for _ in range(4):
            tracker.step([])
        # Yeni track
        tracker.step([np.array([100.0, 100.0])])
        ids = [t.track_id for t in tracker.tracks]
        assert 1 not in ids  # ID 1 tekrar kullanilmamali

    def test_crossing_no_swap(self):
        """Iki hedef caprazlastiginda ID swap olmamali."""
        Track._next_id = 1
        tracker = Tracker(dt=0.1, gate_distance=3.0, confirm_hits=3)
        rng = np.random.default_rng(42)

        for i in range(40):
            t = (i + 1) * 0.1
            ax = -5.0 + 5.0 * t + rng.normal(0, 0.1)
            ay = 10.0 + rng.normal(0, 0.1)
            bx = 5.0 - 5.0 * t + rng.normal(0, 0.1)
            by = 10.0 + rng.normal(0, 0.1)
            tracker.step([np.array([ax, ay]), np.array([bx, by])])

        confirmed = tracker.confirmed_tracks
        assert len(confirmed) == 2
