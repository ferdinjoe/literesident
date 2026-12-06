from pathlib import Path

import pytest

<<<<<<< HEAD
from literesident.models.registry import (
=======
from qwencpu.models.registry import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    EstimateSource,
    ModelRegistry,
    ModelSpec,
    RegistryError,
    normalize_model_name,
    same_model_name,
)


def test_model_name_normalisation_matches_ollama_tags():
    assert normalize_model_name("qwen3.5:4b") == "qwen3.5:4b"
<<<<<<< HEAD
    assert normalize_model_name("phi4-mini") == "phi4-mini:latest"
    assert same_model_name("phi4-mini", "phi4-mini:latest")
    assert not same_model_name("phi4-mini", "qwen3.5:4b")
=======
    assert normalize_model_name("qwen4-35b-a3b-cpu") == "qwen4-35b-a3b-cpu:latest"
    assert same_model_name("qwen4-35b-a3b-cpu", "qwen4-35b-a3b-cpu:latest")
    assert not same_model_name("qwen4-35b-a3b-cpu", "qwen3.5:4b")
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)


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


<<<<<<< HEAD
<<<<<<< HEAD
=======
@pytest.mark.parametrize("backend", ["ollama", "llama_cpp"])
def test_registry_allows_an_explicit_whole_model_profile(tmp_path: Path, backend: str):
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models:\n  tiny:\n    backend: {backend}\n    estimated_ram_gb: 2.0\n",
        encoding="utf-8",
    )
    registry = ModelRegistry.load(path)
    assert registry.get("tiny").backend == backend


def test_registry_rejects_an_unknown_backend(tmp_path: Path):
    path = tmp_path / "models.yaml"
    path.write_text("models:\n  tiny:\n    backend: not-a-backend\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="invalid model entry"):
        ModelRegistry.load(path)


>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
@pytest.mark.parametrize("backend", ["ollama", "llama_cpp"])
def test_registry_rejects_whole_model_backends(tmp_path: Path, backend: str):
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models:\n  tiny:\n    backend: {backend}\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match="must use backend 'llama_cpp_sharded'"):
        ModelRegistry.load(path)


>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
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


<<<<<<< HEAD
<<<<<<< HEAD
=======
def test_registry_exposes_only_the_qwen_profiles():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    expected = {
=======
def test_registry_exposes_audited_text_and_tool_profiles():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    expected = {
        "gemma4:e4b": 13.0,
        "llama3.1:8b-instruct-q6": 6.5,
        "mashriram/sarvam-1:latest": 3.0,
        "mistral:7b": 6.0,
        "phi4-mini:latest": 4.0,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        "qwen2.5-coder:14b": 12.0,
        "qwen2.5-coder:7b": 6.0,
        "qwen2.5:14b": 12.0,
        "qwen3:14b": 12.0,
        "qwen3.5:4b": 3.8,
        "qwen38-27b-cpu": 11.5,
        "qwen4-35b-a3b-cpu": 11.0,
    }
    assert set(registry.names()) == set(expected)
    for name, ram_gb in expected.items():
        spec = registry.get(name)
        assert spec is not None
        assert spec.role.value == "resident"
        assert spec.backend == "llama_cpp_sharded"
        expected_context = 32768 if name == "qwen4-35b-a3b-cpu" else 4096
        assert spec.context_tokens == expected_context
        assert spec.estimated_ram_gb == ram_gb
        assert spec.thinking is False
<<<<<<< HEAD
    measured = {"qwen3.5:4b", "qwen38-27b-cpu", "qwen4-35b-a3b-cpu"}
=======
    measured = {"qwen3.5:4b", "qwen38-27b-cpu", "llama3.1:8b-instruct-q6", "qwen4-35b-a3b-cpu"}
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    for name in measured:
        assert registry.get(name).estimate_source == EstimateSource.MEASURED
    for name in set(expected) - measured:
        assert registry.get(name).estimate_source == EstimateSource.CONFIGURED


def test_registry_records_the_qwen4_thread_and_window_choice():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    qwen4 = registry.get("qwen4-35b-a3b-cpu")
    assert qwen4 is not None
    assert qwen4.cpu_threads == 10
    # Decode here is memory-bandwidth bound, so only Qwen4 pins a thread count.
    for name in set(registry.names()) - {"qwen4-35b-a3b-cpu"}:
        assert registry.get(name).cpu_threads is None


def test_qwen4_profile_widens_context_for_large_client_prompts():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    qwen4 = registry.get("qwen4-35b-a3b-cpu")
    assert qwen4 is not None
    # A 4,588-token client prompt was refused by the 4,096 window; 32,768 tokens costs
    # 2.24 GiB of KV at 83,968 bytes/token and still fits the 20 GiB budget.
    assert qwen4.context_tokens == 32768
    assert qwen4.estimated_ram_gb == 11.0
    # Every other profile keeps the project-wide 4,096-token window.
    for name in set(registry.names()) - {"qwen4-35b-a3b-cpu"}:
        assert registry.get(name).context_tokens == 4096


def test_registry_rejects_a_non_positive_cpu_threads_override(tmp_path: Path):
    payload = tmp_path / "models.yaml"
    payload.write_text(
        "models:\n  tiny:\n    cpu_threads: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError):
        ModelRegistry.load(payload)


<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def test_empty_registry_is_safe_for_optional_components():
    registry = ModelRegistry.empty()
    assert registry.names() == []
    assert registry.get("missing") is None
    assert ModelSpec(name="tiny").role.value == "general"
