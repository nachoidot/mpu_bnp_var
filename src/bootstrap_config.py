from __future__ import annotations

from pathlib import Path
import importlib.util
import sys


def load_config():
    """Load 00_config.py with importlib (file name starts with digit)."""
    cfg_path = Path(__file__).resolve().with_name("00_config.py")
    spec = importlib.util.spec_from_file_location("legacy_config", cfg_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load 00_config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
