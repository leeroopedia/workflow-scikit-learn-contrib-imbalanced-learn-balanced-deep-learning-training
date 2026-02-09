"""Configuration loading and validation.

Reads YAML config files and provides default values for all
workflow parameters.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "data": {
        "n_samples": 10000,
        "n_features": 20,
        "n_informative": 10,
        "majority_fraction": 0.9,
        "random_state": 42,
        "test_size": 0.2,
    },
    "model": {
        "hidden_layers": [128, 64, 32],
        "dropout_rate": 0.3,
        "use_batch_norm": True,
        "activation": "relu",
        "kernel_initializer": "glorot_normal",
    },
    "training": {
        "epochs": 10,
        "batch_size": 256,
        "optimizer": "adam",
        "loss": "binary_crossentropy",
        "learning_rate": None,
        "random_state": 42,
        "verbose": 1,
    },
    "evaluation": {
        "metrics": ["roc_auc", "accuracy"],
        "predict_batch_size": 1000,
    },
}


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML config file and merge with defaults.

    Missing keys are filled from DEFAULT_CONFIG so the workflow
    always has valid parameters.

    Args:
        config_path: Path to a YAML configuration file.

    Returns:
        Merged configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file not found: %s. Using defaults.", config_path)
        return DEFAULT_CONFIG.copy()

    logger.info("Loading config from %s", config_path)
    with open(path, "r") as f:
        user_config = yaml.safe_load(f) or {}

    # Deep merge: user values override defaults
    merged = {}
    for section, defaults in DEFAULT_CONFIG.items():
        user_section = user_config.get(section, {})
        if isinstance(defaults, dict):
            merged[section] = {**defaults, **user_section}
        else:
            merged[section] = user_section if user_section else defaults

    return merged
