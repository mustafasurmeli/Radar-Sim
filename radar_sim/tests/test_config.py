# test_config.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from config import load_config, get, _DEFAULTS


class TestConfig:
    """Konfigürasyon yükleme testleri."""

    def test_load_defaults_when_no_file(self):
        cfg = load_config(path="/nonexistent/path.yaml")
        assert cfg["radar"]["carrier_freq_hz"] == 10.525e9

    def test_load_yaml_file(self):
        yaml_path = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
        cfg = load_config(path=yaml_path)
        assert cfg["signal"]["sample_rate"] == 20000
        assert cfg["cfar"]["type"] == "ca"
        assert cfg["tracker"]["coast_misses"] == 15

    def test_get_section(self):
        load_config(path="/nonexistent/path.yaml")
        cfar = get("cfar")
        assert cfar["num_guard"] == 4
        assert cfar["bias_db"] == 12.0

    def test_get_key(self):
        load_config(path="/nonexistent/path.yaml")
        assert get("tracker", "confirm_hits") == 3

    def test_get_default(self):
        load_config(path="/nonexistent/path.yaml")
        assert get("nonexistent", "key", default=42) == 42

    def test_all_sections_present(self):
        cfg = load_config(path="/nonexistent/path.yaml")
        expected = {"radar", "signal", "cfar", "kalman", "tracker",
                    "classifier", "logger", "server"}
        assert expected.issubset(set(cfg.keys()))

    def test_yaml_overrides_defaults(self, tmp_path):
        yaml_content = "cfar:\n  bias_db: 99.0\n"
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)
        cfg = load_config(path=str(yaml_file))
        assert cfg["cfar"]["bias_db"] == 99.0
        # Diger degerler varsayilandan gelmeli
        assert cfg["cfar"]["num_guard"] == 4
