# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

from pathlib import Path

import pytest

from literesident.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    return load_settings(ROOT / "config" / "settings.yaml", environ={})
