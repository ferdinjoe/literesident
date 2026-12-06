import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

<<<<<<< HEAD
from literesident.config import BYTES_PER_GB
from literesident.models import BackendError, ModelMemoryGuard, RamBudgetError
from literesident.models.registry import EstimateSource, ModelRegistry, ModelSpec
=======
from qwencpu.config import BYTES_PER_GB
from qwencpu.models import BackendError, ModelMemoryGuard, RamBudgetError
from qwencpu.models.registry import EstimateSource, ModelRegistry, ModelSpec
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
from tests.fakes import FakeBackend


def configured_registry(ram_gb: float) -> ModelRegistry:
    return ModelRegistry(
        {
            "test-model": ModelSpec(
                name="test-model",
                estimated_ram_gb=ram_gb,
                estimate_source=EstimateSource.CONFIGURED,
            )
        }
    )


def test_configured_projection_above_budget_is_refused(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake")
    guard = ModelMemoryGuard(settings, configured_registry(21))
    with pytest.raises(RamBudgetError, match="exceeds"):
        asyncio.run(guard.ensure_allowed(backend, "test-model"))
    assert backend.requests == []


def test_disk_size_is_multiplied_by_overhead(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake")
    from literesident.models.base import RemoteModel
=======
        "qwencpu.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake")
    from qwencpu.models.base import RemoteModel
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)

    backend.models = [RemoteModel(name="test-model", size_gb=2.0)]
    decision = asyncio.run(
        ModelMemoryGuard(settings, ModelRegistry.empty()).check(backend, "test-model")
    )
    assert decision.allowed
    assert decision.projected_ram_gb == pytest.approx(2.6)
    assert decision.estimate_source == EstimateSource.DISK_SIZE


def test_unknown_projection_fails_closed(settings, monkeypatch):
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake")
    decision = asyncio.run(
        ModelMemoryGuard(settings, ModelRegistry.empty()).check(backend, "mystery")
    )
    assert not decision.allowed
    assert decision.projected_ram_gb is None
    assert "cannot be established" in decision.reason


<<<<<<< HEAD
<<<<<<< HEAD
=======
def test_loaded_model_inventory_failure_fails_closed(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )

    class UnreadableInventoryBackend(FakeBackend):
        async def loaded_models(self):
            raise BackendError("inventory unavailable")

    backend = UnreadableInventoryBackend("ollama")
    guard = ModelMemoryGuard(settings, configured_registry(2.0))
    with pytest.raises(RamBudgetError, match="another loaded model"):
        asyncio.run(guard.ensure_allowed(backend, "test-model"))
    assert backend.requests == []


def test_backend_without_inventory_support_remains_usable(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )

    class NoInventoryBackend(FakeBackend):
        async def loaded_models(self):
            return None

    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(2.0)).check(
            NoInventoryBackend("llama_cpp"), "test-model"
        )
    )
    assert decision.allowed
    assert decision.other_loaded_ram_gb == 0


>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
def test_free_memory_reserve_is_enforced(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 2
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
=======
def test_loaded_model_inventory_failure_fails_closed(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
        "qwencpu.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )

    class UnreadableInventoryBackend(FakeBackend):
        async def loaded_models(self):
            raise BackendError("inventory unavailable")

    backend = UnreadableInventoryBackend("ollama")
    guard = ModelMemoryGuard(settings, configured_registry(2.0))
    with pytest.raises(RamBudgetError, match="another loaded model"):
        asyncio.run(guard.ensure_allowed(backend, "test-model"))
    assert backend.requests == []


def test_backend_without_inventory_support_remains_usable(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
        "qwencpu.models.guard.psutil.virtual_memory",
        lambda: SimpleNamespace(available=16 * BYTES_PER_GB),
    )

    class NoInventoryBackend(FakeBackend):
        async def loaded_models(self):
            return None

    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(2.0)).check(
            NoInventoryBackend("llama_cpp"), "test-model"
        )
    )
    assert decision.allowed
    assert decision.other_loaded_ram_gb == 0


def test_free_memory_reserve_is_enforced(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 2
    monkeypatch.setattr(
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=3 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake")
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(2.0)).check(backend, "test-model")
    )
    assert not decision.allowed
    assert "free-memory reserve" in decision.reason


def test_already_loaded_model_does_not_require_second_weight_allocation(settings, monkeypatch):
<<<<<<< HEAD
    from literesident.models.base import LoadedModel

    settings.hardware.min_free_after_load_gb = 0.5
    monkeypatch.setattr(
        "literesident.models.guard.psutil.virtual_memory",
=======
    from qwencpu.models.base import LoadedModel

    settings.hardware.min_free_after_load_gb = 0.5
    monkeypatch.setattr(
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=1 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake", loaded=[LoadedModel(name="test-model")])
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(5.0)).check(backend, "test-model")
    )
    assert decision.allowed
    assert decision.already_loaded


def test_confirmed_loaded_model_survives_an_empty_loaded_report(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0.5
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=1 * BYTES_PER_GB),
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(5.0)).check(
            FakeBackend("fake"),
            "test-model",
            confirmed_loaded=True,
        )
    )
    assert decision.allowed
    assert decision.already_loaded


def test_confirmed_loaded_model_still_preserves_free_reserve(settings, monkeypatch):
    settings.hardware.min_free_after_load_gb = 0.5
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=0.25 * BYTES_PER_GB),
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(5.0)).check(
            FakeBackend("fake"),
            "test-model",
            confirmed_loaded=True,
        )
    )
    assert not decision.allowed
    assert "free-memory reserve" in decision.reason


def test_confirmed_loaded_model_still_counts_other_loaded_models(settings, monkeypatch):
<<<<<<< HEAD
    from literesident.models.base import LoadedModel
=======
    from qwencpu.models.base import LoadedModel
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)

    settings.hardware.max_model_ram_gb = 5
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=10 * BYTES_PER_GB),
    )
    backend = FakeBackend("fake", loaded=[LoadedModel(name="other", size_gb=1.0)])
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(5.0)).check(
            backend,
            "test-model",
            confirmed_loaded=True,
        )
    )
    assert not decision.allowed
    assert decision.other_loaded_ram_gb == pytest.approx(1.3)
    assert "total projected RAM" in decision.reason


def test_deep_role_uses_its_stricter_guardrail(settings, monkeypatch):
    settings.deep_model.ram_guardrail_gb = 16
    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=30 * BYTES_PER_GB),
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(17.0)).check(
            FakeBackend("fake"), "test-model", role="deep"
        )
    )
    assert not decision.allowed
    assert decision.budget_gb == 16
    assert "deep budget" in decision.reason


def test_qwen38_projection_requires_weights_plus_free_reserve(settings, monkeypatch):
    registry_path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(registry_path)
    guard = ModelMemoryGuard(settings, registry)
    backend = FakeBackend("fake")
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=25 * BYTES_PER_GB),
    )
    allowed = asyncio.run(guard.check(backend, "qwen38-27b-cpu", role="deep"))
    assert allowed.allowed
    assert allowed.projected_ram_gb == 11.5
    assert allowed.budget_gb == 20

    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=13.0 * BYTES_PER_GB),
    )
    refused = asyncio.run(guard.check(backend, "qwen38-27b-cpu", role="deep"))
    assert not refused.allowed
    assert "free-memory reserve" in refused.reason
    assert backend.requests == []


def test_qwen38_refuses_to_stack_on_top_of_loaded_resident(settings, monkeypatch):
<<<<<<< HEAD
    from literesident.models.base import LoadedModel
=======
    from qwencpu.models.base import LoadedModel
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)

    registry_path = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    registry = ModelRegistry.load(registry_path)
    backend = FakeBackend("fake", loaded=[LoadedModel(name="qwen3.5:4b", size_gb=3.4)])
    settings.hardware.max_model_ram_gb = 15
    monkeypatch.setattr(
<<<<<<< HEAD
        "literesident.models.guard.psutil.virtual_memory",
=======
        "qwencpu.models.guard.psutil.virtual_memory",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        lambda: SimpleNamespace(available=30 * BYTES_PER_GB),
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, registry).check(backend, "qwen38-27b-cpu", role="deep")
    )
    assert not decision.allowed
    assert decision.other_loaded_ram_gb == 3.8
    assert decision.total_projected_ram_gb == pytest.approx(15.3)
    assert "total projected RAM" in decision.reason
<<<<<<< HEAD
<<<<<<< HEAD
=======


def test_exclusive_backend_reclaims_private_ram_before_model_switch(settings, monkeypatch):
    from qwencpu.models.base import LoadedModel
=======


def test_exclusive_backend_reclaims_private_ram_before_model_switch(settings, monkeypatch):
    from literesident.models.base import LoadedModel
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

    class ExclusiveBackend(FakeBackend):
        exclusive_model_residency = True

    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "qwencpu.models.guard.psutil.virtual_memory",
=======
        "literesident.models.guard.psutil.virtual_memory",
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        lambda: SimpleNamespace(available=10 * BYTES_PER_GB),
    )
    backend = ExclusiveBackend(
        "llama_cpp_sharded",
        loaded=[
            LoadedModel(
                name="old-model",
                size_gb=8.0,
                private_size_gb=4.0,
            )
        ],
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(6.0)).check(backend, "test-model")
    )
    assert decision.allowed
    assert decision.available_gb == pytest.approx(14.0)
    assert decision.other_loaded_ram_gb == 0
    assert decision.total_projected_ram_gb == pytest.approx(6.0)


def test_exclusive_backend_refuses_unknown_reclaimable_ram(settings, monkeypatch):
<<<<<<< HEAD
    from qwencpu.models.base import LoadedModel
=======
    from literesident.models.base import LoadedModel
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

    class ExclusiveBackend(FakeBackend):
        exclusive_model_residency = True

    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "qwencpu.models.guard.psutil.virtual_memory",
=======
        "literesident.models.guard.psutil.virtual_memory",
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        lambda: SimpleNamespace(available=30 * BYTES_PER_GB),
    )
    backend = ExclusiveBackend(
        "llama_cpp_sharded", loaded=[LoadedModel(name="old-model")]
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(6.0)).check(backend, "test-model")
    )
    assert not decision.allowed
    assert "reclaimable RAM" in decision.reason


def test_exclusive_backend_refuses_unreadable_active_model_inventory(settings, monkeypatch):
    class ExclusiveBackend(FakeBackend):
        exclusive_model_residency = True

        async def loaded_models(self):
            return None

    settings.hardware.min_free_after_load_gb = 0
    monkeypatch.setattr(
<<<<<<< HEAD
        "qwencpu.models.guard.psutil.virtual_memory",
=======
        "literesident.models.guard.psutil.virtual_memory",
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        lambda: SimpleNamespace(available=30 * BYTES_PER_GB),
    )
    decision = asyncio.run(
        ModelMemoryGuard(settings, configured_registry(6.0)).check(
            ExclusiveBackend("llama_cpp_sharded"), "test-model"
        )
    )
    assert not decision.allowed
    assert "cannot be established" in decision.reason
<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
