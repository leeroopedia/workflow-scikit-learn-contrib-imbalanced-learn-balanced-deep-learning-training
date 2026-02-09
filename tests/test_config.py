"""Tests for configuration loading."""

import os
import tempfile

import yaml

from src.utils.config import DEFAULT_CONFIG, load_config


def test_load_default_when_missing():
    """Config loader returns defaults for a non-existent file."""
    cfg = load_config("/nonexistent/path/config.yaml")
    assert cfg == DEFAULT_CONFIG


def test_load_config_override():
    """Config loader merges user values over defaults."""
    override = {"training": {"epochs": 99, "batch_size": 512}}
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False
    ) as f:
        yaml.dump(override, f)
        tmp_path = f.name

    try:
        cfg = load_config(tmp_path)
        assert cfg["training"]["epochs"] == 99
        assert cfg["training"]["batch_size"] == 512
        # Defaults preserved for unspecified keys
        assert cfg["training"]["optimizer"] == "adam"
        assert cfg["data"]["n_samples"] == 10000
    finally:
        os.unlink(tmp_path)
