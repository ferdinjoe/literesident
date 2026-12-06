from pathlib import Path

import pytest

<<<<<<< HEAD
from literesident.config import load_settings
=======
from qwencpu.config import load_settings
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    return load_settings(ROOT / "config" / "settings.yaml", environ={})
