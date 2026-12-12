# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from literesident.api import create_app
from literesident.config import BYTES_PER_GB, ConfigError, load_settings
from literesident.models.base import LoadedModel
from literesident.models.sharding import ModelShardManager, ShardCatalog
from tests.fakes import FakeResident

ROOT = Path(__file__).resolve().parents[1]


class StatusStorage:
    mode = "bytes"

    async def load(self, shard):
        raise AssertionError("status endpoint must not load shards")


def test_simulation_manager_is_disabled_in_default_settings(settings):
    assert settings.sharding.enabled is False
    assert settings.resident_model.backend == "llama_cpp_sharded"
    assert settings.resident_model.fallback_backend is None
    assert settings.sharding.max_p95_latency_s == 30.0
    assert settings.sharding.simulation_model == "qwen3.5:4b"


def test_sharding_budget_cannot_exceed_hardware_budget(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "settings.yaml"
    path.write_text(
        "hardware:\n"
        "  total_ram_gb: 16\n"
        "  reserved_system_ram_gb: 8\n"
        "  max_model_ram_gb: 7\n"
        "sharding:\n"
        "  ram_budget_gb: 9\n"
        "resident_model:\n"
        "  model_name: test\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="sharding.ram_budget_gb"):
        load_settings(path, environ={})


def test_native_shard_status_is_read_only_without_simulation_manager(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    app = create_app(settings, resident=FakeResident())
    with TestClient(app) as client:
        response = client.get("/v1/shards/status")
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["runtime_attached"] is False
    assert body["executor"]["runtime_attached"] is False
    assert "telemetry" not in body
    assert "Native llama.cpp layer shards" in body["note"]


def test_shard_status_reports_inventory_and_external_ram_without_loading(settings, tmp_path):
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    catalog = ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")
    manager = ModelShardManager(
        catalog,
        StatusStorage(),
        ram_budget_bytes=20 * BYTES_PER_GB,
        memory_available_bytes=lambda: 32 * BYTES_PER_GB,
    )
    resident = FakeResident()
    resident.loaded = [LoadedModel(name="other", size_gb=1.5)]
    app = create_app(settings, resident=resident, shard_manager=manager)
    with TestClient(app) as client:
        response = client.get("/v1/shards/status")
    body = response.json()
    assert response.status_code == 200
    assert body["enabled"] is True
    assert body["runtime_attached"] is False
    assert body["manifest_count"] == 19
    assert len(body["installed_names"]) == 20
    assert body["shard_count"] == 1229
    assert body["measured_moe_expert_shards"] == 191
    assert body["external_loaded_model_bytes"] == round(1.5 * BYTES_PER_GB)
    assert body["telemetry"]["loads"] == 0
