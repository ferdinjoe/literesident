from pathlib import Path

import pytest

from literesident.models.registry import (
    EstimateSource,
    ModelRegistry,
    ModelSpec,
    RegistryError,
    normalize_model_name,
    same_model_name,
)


def test_model_name_normalisation_matches_ollama_tags():
    assert normalize_model_name("qwen3.5:4b") == "qwen3.5:4b"
    assert normalize_model_name("phi4-mini") == "phi4-mini:latest"
    assert same_model_name("phi4-mini", "phi4-mini:latest")
    assert not same_model_name("phi4-mini", "qwen3.5:4b")


def test_registry_loads_measured_estimate(tmp_path: Path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n"
        "  tiny:\n"
        "    role: resident\n"
        "    estimated_ram_gb: 1.25\n"
        "    estimate_source: measured\n",
        encoding="utf-8",
    )
    registry = ModelRegistry.load(path)
    spec = registry.get("tiny:latest")
    assert spec is not None
    assert spec.estimated_ram_gb == 1.25
    assert spec.estimate_source == EstimateSource.MEASURED


def test_registry_rejects_non_mapping_entry(tmp_path: Path):
    path = tmp_path / "models.yaml"
    path.write_text("models:\n  tiny: 4\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="must be a mapping"):
        ModelRegistry.load(path)


def test_registry_rejects_unknown_estimate_source(tmp_path: Path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  tiny:\n    estimated_ram_gb: 1.0\n    estimate_source: guessed\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match="invalid model entry"):
        ModelRegistry.load(path)


def test_qwen38_profile_uses_verified_artifact_and_measured_projection():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    spec = ModelRegistry.load(path).get("qwen38-27b-cpu")
    assert spec is not None
    assert spec.role.value == "resident"
    assert spec.source == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    assert spec.quantization == "UD-Q2_K_XL"
    assert spec.context_tokens == 4096
    assert spec.estimated_ram_gb == 11.5
    assert spec.estimate_source == EstimateSource.MEASURED


def test_empty_registry_is_safe_for_optional_components():
    registry = ModelRegistry.empty()
    assert registry.names() == []
    assert registry.get("missing") is None
    assert ModelSpec(name="tiny").role.value == "general"
