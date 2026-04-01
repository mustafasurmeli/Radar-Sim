# config.py — Merkezi konfigürasyon yükleyici

import os
from typing import Any

# Varsayilan degerler — config.yaml bulunamazsa kullanilir
_DEFAULTS = {
    "radar": {
        "carrier_freq_hz": 10.525e9,
        "speed_of_light": 299792458.0,
    },
    "signal": {
        "sample_rate": 20000,
        "n_fft": 2048,
        "dc_block_enabled": True,
        "dc_block_cutoff_hz": 30.0,
        "dc_block_order": 4,
        "window": "hann",
    },
    "cfar": {
        "type": "ca",
        "num_guard": 4,
        "num_ref": 16,
        "bias_db": 12.0,
        "os_k": 12,
        "edge_bias_db": 6.0,
    },
    "kalman": {
        "process_noise_std": 1.0,
        "measurement_noise_std": 0.5,
        "adaptive": True,
        "chi2_threshold": 3.0,
        "adaptive_decay": 0.8,
        "model": "cv",
    },
    "tracker": {
        "confirm_hits": 3,
        "delete_misses": 5,
        "coast_misses": 15,
        "gate_distance": 5.0,
        "coast_gate_factor": 2.0,
    },
    "classifier": {
        "model_type": "random_forest",
        "n_estimators": 100,
        "feature_half_width": 40,
        "classes": ["insan", "drone", "kus", "arac"],
    },
    "logger": {
        "format": "hdf5",
        "output_dir": "logs/",
    },
    "server": {
        "host": "0.0.0.0",
        "port": 8000,
        "cors_origins": ["*"],
    },
}

_config: dict | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    """base uzerine override'i derinlemesine birlestirir."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | None = None) -> dict:
    """Konfigurasyonu yukler.

    YAML dosyasi varsa okur ve varsayilanlarla birlestirir.
    Dosya yoksa veya okunamazsa varsayilanlari dondurur.

    Parameters
    ----------
    path : str or None
        YAML dosya yolu. None ise config.yaml aranir
        (once cwd, sonra bu dosyanin dizini).

    Returns
    -------
    dict
        Konfigürasyon sozlugu.
    """
    global _config

    if path is None:
        candidates = [
            os.path.join(os.getcwd(), "config.yaml"),
            os.path.join(os.path.dirname(__file__), "config.yaml"),
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                path = candidate
                break

    if path and os.path.isfile(path):
        try:
            import yaml
            with open(path, encoding="utf-8") as f:
                user_config = yaml.safe_load(f) or {}
            _config = _deep_merge(_DEFAULTS, user_config)
        except ImportError:
            _config = _DEFAULTS.copy()
        except Exception:
            _config = _DEFAULTS.copy()
    else:
        _config = _DEFAULTS.copy()

    return _config


def get_config() -> dict:
    """Mevcut konfigurasyonu dondurur. Yuklenmemisse yukler.

    Returns
    -------
    dict
        Konfigürasyon sozlugu.
    """
    if _config is None:
        return load_config()
    return _config


def get(section: str, key: str | None = None, default: Any = None) -> Any:
    """Konfigurasyondan deger okur.

    Parameters
    ----------
    section : str
        Bolum adi (orn. "cfar", "tracker").
    key : str or None
        Anahtar adi. None ise tum bolumu dondurur.
    default : Any
        Bulunamazsa dondurulecek deger.

    Returns
    -------
    Any
        Konfigürasyon degeri.
    """
    cfg = get_config()
    sect = cfg.get(section, {})
    if key is None:
        return sect
    return sect.get(key, default)
