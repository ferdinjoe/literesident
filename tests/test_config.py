# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

from pathlib import Path

import pytest
from pydantic import ValidationError

from literesident.config import BackendEndpointSettings, ConfigError, load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_default_settings_load_and_resolve_paths():
    settings = load_settings(ROOT / "config" / "settings.yaml", environ={})
    assert settings.hardware.total_ram_gb == 32
    assert settings.hardware.model_budget_gb == 20
    assert settings.hardware.cpu_threads == 16
    assert settings.resident_model.model_name == "qwen38-27b-cpu"
    assert settings.resident_model.backend == "llama_cpp_sharded"
    assert settings.resident_model.fallback_backend is None
    assert settings.resident_model.context_tokens == 4096
    assert settings.resident_model.num_gpu == 0
    assert settings.backends.ollama.timeout_seconds == 300
    assert settings.backends.ollama.first_token_timeout_seconds == 900
    assert settings.backends.llama_cpp_sharded.shard_window_mib == 11264
    assert settings.backends.llama_cpp_sharded.artifacts_root == Path("data/runtime_shards")
    assert settings.deep_model.enabled is False
    assert settings.deep_model.backend == "llama_cpp_sharded"
    assert settings.deep_model.model_name == "qwen38-27b-cpu"
    assert settings.deep_model.quantization == "UD-Q2_K_XL"
    assert settings.deep_model.num_gpu == 0
    assert settings.project_paths.root == ROOT
    assert settings.project_paths.logs_dir.is_absolute()


def test_first_token_timeout_cannot_be_shorter_than_stream_idle_timeout():
    with pytest.raises(ValidationError, match="first_token_timeout_seconds"):
        BackendEndpointSettings(
            base_url="http://ollama.test",
            timeout_seconds=300,
            first_token_timeout_seconds=299,
        )


def test_environment_override_changes_scalar():
    settings = load_settings(
        ROOT / "config" / "settings.yaml",
        environ={"LITERESIDENT__RESIDENT_MODEL__MODEL_NAME": "local-test"},
    )
    assert settings.resident_model.model_name == "local-test"


def test_none_override_keeps_fallback_disabled():
    settings = load_settings(
        ROOT / "config" / "settings.yaml",
        environ={"LITERESIDENT__RESIDENT_MODEL__FALLBACK_BACKEND": "none"},
    )
    assert settings.resident_model.fallback_backend is None


@pytest.mark.parametrize("backend", ["ollama", "llama_cpp"])
def test_whole_model_resident_backend_override_is_rejected(backend):
    with pytest.raises(ConfigError, match="resident_model.backend"):
        load_settings(
            ROOT / "config" / "settings.yaml",
            environ={"LITERESIDENT__RESIDENT_MODEL__BACKEND": backend},
        )


def test_whole_model_fallback_override_is_rejected():
    with pytest.raises(ConfigError, match="resident_model.fallback_backend"):
        load_settings(
            ROOT / "config" / "settings.yaml",
            environ={"LITERESIDENT__RESIDENT_MODEL__FALLBACK_BACKEND": "llama_cpp"},
        )


def test_whole_model_deep_backend_override_is_rejected():
    with pytest.raises(ConfigError, match="deep_model.backend"):
        load_settings(
            ROOT / "config" / "settings.yaml",
            environ={"LITERESIDENT__DEEP_MODEL__BACKEND": "ollama"},
        )


def test_missing_explicit_settings_file_fails():
    with pytest.raises(ConfigError, match="settings file not found"):
        load_settings(ROOT / "does-not-exist.yaml", environ={})


def test_ram_budget_above_usable_memory_is_rejected(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "settings.yaml"
    path.write_text(
        "hardware:\n"
        "  total_ram_gb: 16\n"
        "  reserved_system_ram_gb: 8\n"
        "  max_model_ram_gb: 12\n"
        "resident_model:\n"
        "  model_name: test\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="exceeds"):
        load_settings(path, environ={})


def test_unknown_setting_key_fails_instead_of_disabling_guard(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    path = config_dir / "settings.yaml"
    path.write_text(
        "hardware:\n"
        "  max_model_ram_gb: 20\n"
        "  typo_guardrail: 99\n"
        "resident_model:\n"
        "  model_name: test\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="typo_guardrail"):
        load_settings(path, environ={})
