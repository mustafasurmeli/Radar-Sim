# websocket_server.py — FastAPI WebSocket gercek zamanli radar veri akisi

import asyncio
import time
import os
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from fastapi.middleware.cors import CORSMiddleware

from config import load_config
from signal_generator import F_S, N, generate_multi_target
from fft_processor import apply_window, compute_fft, velocity_from_doppler
from cfar import ca_cfar, cluster_detections
from tracker import Tracker, Track

# --------------- Yapilandirma ---------------
_cfg = load_config()
FRAME_INTERVAL = N / F_S       # bir frame suresi (saniye)
DEFAULT_SNR_DB = 25.0
CFAR_BIAS_DB = _cfg["cfar"]["bias_db"]
CFAR_NUM_GUARD = _cfg["cfar"]["num_guard"]
CFAR_NUM_REF = _cfg["cfar"]["num_ref"]

app = FastAPI(title="Radar Sim WebSocket Server")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cfg["server"]["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static dosyalar
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Ana sayfa — radar dashboard."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, encoding="utf-8") as f:
        return f.read()


# Global durum
tracker = Tracker(
    dt=FRAME_INTERVAL,
    gate_distance=5.0,
    confirm_hits=3,
    delete_misses=5,
)
active_connections: list[WebSocket] = []


def process_pipeline(
    velocities: list[float],
    snr_db: float = DEFAULT_SNR_DB,
) -> list[dict]:
    """Tek bir frame icin tam pipeline calistirir.

    signal -> FFT -> CFAR -> tracker -> JSON ciktisi

    Parameters
    ----------
    velocities : list[float]
        Hedef hizlari (m/s). Gercek senaryoda bu sinyal kaynagindan gelir.
    snr_db : float
        Sinyal-gurultu orani.

    Returns
    -------
    list[dict]
        CONTEXT.md protokolune uygun track kayitlari.
    """
    # 1. Sinyal uret
    t, sig = generate_multi_target(
        velocities=velocities, duration=FRAME_INTERVAL, snr_db=snr_db,
    )

    # 2. FFT
    windowed = apply_window(sig)
    freqs, mag = compute_fft(windowed)
    power = mag ** 2

    # 3. CFAR
    dets, thresh = ca_cfar(
        power, num_guard=CFAR_NUM_GUARD, num_ref=CFAR_NUM_REF, bias_db=CFAR_BIAS_DB,
    )
    peaks = cluster_detections(dets, power)

    # 4. Tespit edilen hizlari olcume donustur
    # Simdilik 1D radar — x = 0, y = velocity (range proxy)
    measurements = []
    for p in peaks:
        v = velocity_from_doppler(freqs[p])
        measurements.append(np.array([0.0, v]))

    # 5. Tracker guncelle
    alive = tracker.step(measurements)

    # 6. JSON ciktisi — CONTEXT.md protokolu
    now = time.time()
    results = []
    for tr in tracker.confirmed_tracks:
        pos = tr.position
        vel = tr.velocity
        r = np.sqrt(pos[0]**2 + pos[1]**2)
        az = np.degrees(np.arctan2(pos[0], pos[1])) % 360
        speed = np.sqrt(vel[0]**2 + vel[1]**2)

        results.append({
            "track_id": tr.track_id,
            "azimuth": round(az, 1),
            "range": round(r, 2),
            "velocity": round(speed, 2),
            "classification": "",
            "confidence": 0.0,
            "timestamp": round(now, 3),
        })

    return results


# --------------- REST Endpoint ---------------

@app.get("/status")
async def status():
    """Aktif track ozeti."""
    confirmed = tracker.confirmed_tracks
    return JSONResponse({
        "active_tracks": len(confirmed),
        "tracks": [
            {
                "track_id": tr.track_id,
                "state": tr.state,
                "position": [round(tr.position[0], 2), round(tr.position[1], 2)],
                "velocity": [round(tr.velocity[0], 2), round(tr.velocity[1], 2)],
                "hits": tr.hits,
                "age": tr.age,
            }
            for tr in confirmed
        ],
    })


@app.get("/health")
async def health():
    """Sunucu saglik kontrolu."""
    return {"status": "ok"}


# --------------- WebSocket Endpoint ---------------

@app.websocket("/ws/radar")
async def radar_stream(websocket: WebSocket):
    """Gercek zamanli radar verisi akisi.

    Baglanti acildiginda surekli frame islenir ve JSON gonderilir.
    Client mesaj gonderirse hedef hizlarini guncelleyebilir:
        {"velocities": [2.0, 5.0, 10.0], "snr_db": 25.0}
    """
    await websocket.accept()
    active_connections.append(websocket)

    # Varsayilan hedefler
    velocities = [2.0, 5.0, 10.0]
    snr_db = DEFAULT_SNR_DB

    try:
        while True:
            # Client'tan konfigurasyon mesaji varsa oku (non-blocking)
            try:
                data = await asyncio.wait_for(
                    websocket.receive_json(), timeout=FRAME_INTERVAL,
                )
                if "velocities" in data:
                    velocities = data["velocities"]
                if "snr_db" in data:
                    snr_db = data["snr_db"]
            except asyncio.TimeoutError:
                pass

            # Pipeline calistir
            results = process_pipeline(velocities, snr_db)

            # JSON gonder
            await websocket.send_json({
                "frame_time": round(time.time(), 3),
                "num_tracks": len(results),
                "tracks": results,
            })

    except WebSocketDisconnect:
        active_connections.remove(websocket)


# --------------- Standalone Test ---------------

def run_offline_test():
    """WebSocket olmadan pipeline'i test eder."""
    global tracker
    Track._next_id = 1
    tracker = Tracker(
        dt=FRAME_INTERVAL, gate_distance=5.0,
        confirm_hits=3, delete_misses=5,
    )

    velocities = [2.0, 5.0, 10.0]
    print(f"=== Pipeline Testi ({len(velocities)} hedef, 20 frame) ===\n")

    for frame in range(20):
        results = process_pipeline(velocities, snr_db=30.0)
        if frame < 5 or frame >= 17:
            print(f"Frame {frame+1:>2}: {len(results)} confirmed track")
            for r in results:
                print(f"  T{r['track_id']}: range={r['range']:.2f} m, "
                      f"vel={r['velocity']:.2f} m/s, az={r['azimuth']}")

    print(f"\nSon durum: {len(tracker.confirmed_tracks)} aktif track")
    print("\nOrnek JSON ciktisi:")
    if results:
        import json
        print(json.dumps(results[0], indent=2))


if __name__ == "__main__":
    import sys

    if "--serve" in sys.argv:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        run_offline_test()
