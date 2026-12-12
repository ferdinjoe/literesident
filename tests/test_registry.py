# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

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


@pytest.mark.parametrize("backend", ["ollama", "llama_cpp"])
def test_registry_rejects_whole_model_backends(tmp_path: Path, backend: str):
    path = tmp_path / "models.yaml"
    path.write_text(
        f"models:\n  tiny:\n    backend: {backend}\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError, match="must use backend 'llama_cpp_sharded'"):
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


def test_registry_exposes_audited_text_and_tool_profiles():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    expected = {
        "deepseek-r1:14b": 12.1,
        "gemma4:e4b": 13.0,
        "gpt-oss:20b": 12.1,
        "llama3.1:8b-instruct-q6": 6.5,
        "mashriram/sarvam-1:latest": 3.0,
        "mistral:7b": 6.0,
        "nemotron-mini:4b": 2.8,
        "param2-17b-a2-4b-cpu": 15.1,
        "phi4-mini:latest": 4.0,
        "qwen2.5-coder:14b": 12.0,
        "qwen2.5-coder:7b": 6.0,
        "qwen2.5:14b": 12.0,
        "qwen3:14b": 12.0,
        "qwen3.5:4b": 3.8,
        "qwen38-27b-cpu": 11.5,
        "qwen4-35b-a3b-cpu": 11.0,
        "twil-8b-cpu": 7.3,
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
        # DeepSeek-R1-Distill and Param2 open every answer with a reasoning block that the
        # template cannot be talked out of, so both profiles are marked as thinking models.
        assert spec.thinking is (name in {"deepseek-r1:14b", "param2-17b-a2-4b-cpu"}), name
    measured = {
        "qwen3.5:4b",
        "qwen38-27b-cpu",
        "llama3.1:8b-instruct-q6",
        "qwen4-35b-a3b-cpu",
        "nemotron-mini:4b",
        "deepseek-r1:14b",
        "gpt-oss:20b",
        # Three measurement passes on 2026-12-09 each reported 15.082 GiB of peak backend RSS.
        "param2-17b-a2-4b-cpu",
        # The 2026-12-12 live run reported 7.2197 GiB of peak backend RSS on every request.
        "twil-8b-cpu",
    }
    for name in measured:
        assert registry.get(name).estimate_source == EstimateSource.MEASURED
    for name in set(expected) - measured:
        assert registry.get(name).estimate_source == EstimateSource.CONFIGURED


def test_profiles_that_cannot_be_talked_out_of_thinking_are_locked():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    locked = {name for name in registry.names() if registry.get(name).thinking_locked}
    # Both templates open a reasoning block that no request flag closes, and both were measured:
    # asking them to answer without thinking yields a stub instead of a reply.
    assert locked == {"deepseek-r1:14b", "param2-17b-a2-4b-cpu"}
    for name in locked:
        assert registry.get(name).thinking is True, name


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


def test_registry_records_the_twil_profile_as_a_switchable_thinking_model():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    twil = registry.get("twil-8b-cpu")
    assert twil is not None
    assert twil.source == "hf.co/webAI-Official/TwIL-8B:Q4_K_M-balanced"
    assert twil.quantization == "Q4_K_M"
    # Its template honours the enable_thinking switch, so unlike the two locked reasoning
    # profiles this one answers without a reasoning block and is not pinned as thinking-only.
    assert twil.thinking is False
    assert twil.thinking_locked is False
    assert "17bda82d2608ca61b6aca48394f212349ef1515d0d9a2e6edee06619152faa0e" in twil.notes
    assert "Non-Commercial" in twil.notes
    # The 2026-12-12 run mapped all 40 sidecars with zero evictions and zero failures, so the
    # whole stream stays resident once and warm decode is not a page-in problem.
    assert "0 evictions and 0 failures" in twil.notes
    assert twil.estimate_source == EstimateSource.MEASURED
    # No thread count is pinned: 44.0% mean CPU with a 100% shard hit rate is not evidence of
    # a knob to turn, and the warm decode rate already matches the other 8B dense profile.
    assert twil.cpu_threads is None


def test_registry_rejects_a_non_positive_cpu_threads_override(tmp_path: Path):
    payload = tmp_path / "models.yaml"
    payload.write_text(
        "models:\n  tiny:\n    cpu_threads: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryError):
        ModelRegistry.load(payload)


def write_profile(tmp_path: Path, body: str) -> ModelRegistry:
    payload = tmp_path / "models.yaml"
    payload.write_text(f"models:\n  tiny:\n{body}", encoding="utf-8")
    return ModelRegistry.load(payload)


def test_registry_accepts_the_native_cpu_tuning_knobs(tmp_path: Path):
    registry = write_profile(
        tmp_path,
        "    backend: llama_cpp_sharded\n"
        "    batch_size: 4096\n"
        "    ubatch_size: 1024\n"
        "    batch_threads: 4\n"
        "    flash_attn: 'on'\n",
    )
    spec = registry.get("tiny")
    assert (spec.batch_size, spec.ubatch_size, spec.batch_threads, spec.flash_attn) == (
        4096,
        1024,
        4,
        "on",
    )


def test_a_profile_that_names_no_tuning_keeps_llama_cpp_defaults(tmp_path: Path):
    spec = write_profile(tmp_path, "    backend: llama_cpp_sharded\n").get("tiny")
    assert (spec.batch_size, spec.ubatch_size, spec.batch_threads, spec.flash_attn) == (
        None,
        None,
        None,
        None,
    )


def test_registry_rejects_an_ubatch_larger_than_its_logical_batch(tmp_path: Path):
    with pytest.raises(RegistryError, match="exceeds batch_size"):
        write_profile(tmp_path, "    batch_size: 512\n    ubatch_size: 1024\n")


@pytest.mark.parametrize("mode", ["always", "Auto"])
def test_registry_rejects_an_unknown_flash_attn_mode(tmp_path: Path, mode: str):
    with pytest.raises(RegistryError):
        write_profile(tmp_path, f"    flash_attn: {mode}\n")


@pytest.mark.parametrize("field", ["batch_size", "ubatch_size", "batch_threads"])
def test_registry_rejects_a_non_positive_batch_setting(tmp_path: Path, field: str):
    with pytest.raises(RegistryError):
        write_profile(tmp_path, f"    {field}: 0\n")


def test_an_unquoted_flash_attn_mode_is_rejected_because_yaml_reads_on_as_a_boolean(tmp_path: Path):
    # ``flash_attn: on`` becomes Python True, so the shipped profiles quote the mode.
    with pytest.raises(RegistryError, match="flash_attn"):
        write_profile(tmp_path, "    flash_attn: on\n")


def test_shipped_profiles_only_name_tuning_the_native_runtime_accepts():
    registry = ModelRegistry.load(Path(__file__).resolve().parents[1] / "config" / "models.yaml")
    for name in registry.names():
        spec = registry.get(name)
        if spec.runs_remotely:
            continue
        if spec.flash_attn is not None:
            assert spec.flash_attn in {"auto", "on", "off"}, f"{name}: {spec.flash_attn}"
        if spec.batch_size is not None and spec.ubatch_size is not None:
            assert spec.ubatch_size <= spec.batch_size, name


def test_empty_registry_is_safe_for_optional_components():
    registry = ModelRegistry.empty()
    assert registry.names() == []
    assert registry.get("missing") is None
    assert ModelSpec(name="tiny").role.value == "general"


def test_only_the_gpt_oss_profile_asks_for_chatml_marker_scrubbing():
    path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(path)
    # gpt-oss leaks ChatML channel tokens into delta.content; no other profile emits them.
    assert registry.get("gpt-oss:20b").scrub_chatml_markers is True
    for name in set(registry.names()) - {"gpt-oss:20b"}:
        assert registry.get(name).scrub_chatml_markers is False, name


def _paired_registry() -> ModelRegistry:
    original = ModelSpec(name="qwen3.8-27b", backend="llama_cpp_sharded", cpu_threads=4)
    return ModelRegistry({"qwen3.8-27b:latest": original})


def test_set_spec_replaces_and_restores_one_profile_in_memory():
    registry = _paired_registry()
    original = registry.get("qwen3.8-27b")
    tuned = original.model_copy(update={"cpu_threads": 10})
    assert registry.set_spec("qwen3.8-27b", tuned) is original
    assert registry.get("qwen3.8-27b").cpu_threads == 10
    # The bare name and the tag address the same entry, and no alias key is added, so an
    # A/B round cannot leave a shadow profile behind.
    assert registry.get("qwen3.8-27b:latest").cpu_threads == 10
    assert len(registry._specs) == 1
    assert registry.names() == ["qwen3.8-27b"]
    assert registry.set_spec("qwen3.8-27b:latest", original) is not None
    assert registry.get("qwen3.8-27b") is original


def test_set_spec_can_remove_an_entry_and_ignores_unknown_names():
    registry = _paired_registry()
    assert registry.set_spec("no-such-model", None) is None
    assert len(registry._specs) == 1
    assert registry.set_spec("qwen3.8-27b", None) is not None
    assert registry.names() == []
    assert registry.get("qwen3.8-27b") is None
