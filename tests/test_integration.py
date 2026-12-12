# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import os
from pathlib import Path

import pytest

from literesident.config import load_settings
from literesident.models import ResidentModel
from literesident.models.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("LITERESIDENT_RUN_INTEGRATION") != "1",
    reason="set LITERESIDENT_RUN_INTEGRATION=1 to use the live local backend",
)
def test_live_resident_generation():
    environ = dict(os.environ)
    environ["LITERESIDENT__RESIDENT_MODEL__MODEL_NAME"] = "qwen38-27b-cpu"
    environ["LITERESIDENT__RESIDENT_MODEL__FALLBACK_BACKEND"] = "none"
    settings = load_settings(ROOT / "config" / "settings.yaml", environ=environ)
    registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
    resident = ResidentModel(settings, registry)

    async def run():
        try:
            return await resident.generate(
                "Answer in one short sentence: what is evaporation?",
                max_tokens=48,
                temperature=0.2,
            )
        finally:
            await resident.close()

    result = asyncio.run(run())
    assert result.text.strip()
    assert result.stats.model == "qwen38-27b-cpu"
    assert result.stats.backend == "llama_cpp_sharded"
    assert result.stats.completion_tokens is not None and result.stats.completion_tokens > 0
    assert result.stats.total_latency_s > 0
