# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Conservative RAM checks performed before a backend is allowed to load a model."""

from dataclasses import dataclass

import psutil
from pydantic import BaseModel

from literesident.config import BYTES_PER_GB, Settings
from literesident.models.base import BackendError, InferenceBackend, LoadedModel
from literesident.models.registry import EstimateSource, ModelRegistry, same_model_name


class RamBudgetError(Exception):
    """Loading the requested model would violate a configured memory limit."""

    def __init__(self, decision: "RamDecision") -> None:
        self.decision = decision
        super().__init__(decision.reason)


class RamDecision(BaseModel):
    model: str
    allowed: bool
    projected_ram_gb: float | None
    estimate_source: EstimateSource
    budget_gb: float
    available_gb: float
    minimum_free_after_load_gb: float
    already_loaded: bool
    other_loaded_ram_gb: float = 0
    total_projected_ram_gb: float | None = None
    reason: str


@dataclass(frozen=True)
class _Projection:
    ram_gb: float
    source: EstimateSource


class ModelMemoryGuard:
    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self._settings = settings
        self._registry = registry

    async def check(
        self,
        backend: InferenceBackend,
        model_name: str,
        *,
        role: str = "resident",
        confirmed_loaded: bool = False,
    ) -> RamDecision:
        available_gb = psutil.virtual_memory().available / BYTES_PER_GB
        budget_gb = self._settings.hardware.model_budget_gb
        if role == "deep":
            budget_gb = min(budget_gb, self._settings.deep_model.ram_guardrail_gb)
        minimum_free = self._settings.hardware.min_free_after_load_gb
        if getattr(backend, "runs_remotely", False):
            # A provider runs the weights, so this machine reserves nothing and no local
            # RAM check can meaningfully allow or refuse the request. Listing the provider's
            # catalogue on every turn would only cost a request.
            return self._decision(
                model_name,
                True,
                0.0,
                EstimateSource.REMOTE,
                budget_gb,
                available_gb,
                minimum_free,
                False,
                "the provider runs this model on its own servers; no local RAM is reserved",
                other_loaded_ram=0.0,
                total_projected=0.0,
            )
        projection = await self._project(backend, model_name)
        loaded_models, inventory_failed = await self._loaded_models(backend)
        exclusive = bool(getattr(backend, "exclusive_model_residency", False))
        # A completed turn proves the model is active even if /api/ps briefly omits it.
        already_loaded = confirmed_loaded or (
            loaded_models is not None
            and any(same_model_name(model.name, model_name) for model in loaded_models)
        )
        if exclusive and not already_loaded and loaded_models is None:
            return self._decision(
                model_name,
                False,
                projection.ram_gb if projection else None,
                projection.source if projection else EstimateSource.UNKNOWN,
                budget_gb,
                available_gb,
                minimum_free,
                False,
                "RAM use of the replaceable sharded model cannot be established",
            )
        other_loaded_ram = (
            None if inventory_failed else self._other_loaded_ram(loaded_models, model_name)
        )
        if exclusive and not already_loaded and loaded_models:
            reclaimable = self._exclusive_reclaimable_ram(loaded_models, model_name)
            if reclaimable is None:
                return self._decision(
                    model_name,
                    False,
                    projection.ram_gb if projection else None,
                    projection.source if projection else EstimateSource.UNKNOWN,
                    budget_gb,
                    available_gb,
                    minimum_free,
                    False,
                    "reclaimable RAM for the active sharded model cannot be established",
                )
            available_gb += reclaimable
            other_loaded_ram = 0.0

        if projection is None:
            return self._decision(
                model_name,
                False,
                None,
                EstimateSource.UNKNOWN,
                budget_gb,
                available_gb,
                minimum_free,
                already_loaded,
                "RAM use cannot be established; add estimated_ram_gb to config/models.yaml "
                "or use a backend that reports the installed model size",
            )
        if other_loaded_ram is None:
            return self._decision(
                model_name,
                False,
                projection.ram_gb,
                projection.source,
                budget_gb,
                available_gb,
                minimum_free,
                already_loaded,
                "RAM use of another loaded model cannot be established; unload it before "
                "continuing",
                total_projected=None,
            )
        total_projected = projection.ram_gb + other_loaded_ram
        if total_projected > budget_gb:
            return self._decision(
                model_name,
                False,
                projection.ram_gb,
                projection.source,
                budget_gb,
                available_gb,
                minimum_free,
                already_loaded,
                f"total projected RAM {total_projected:.2f} GB exceeds the {budget_gb:.2f} GB "
                f"{role} budget",
                other_loaded_ram=other_loaded_ram,
                total_projected=total_projected,
            )
        required_available = minimum_free if already_loaded else projection.ram_gb + minimum_free
        if available_gb < required_available:
            return self._decision(
                model_name,
                False,
                projection.ram_gb,
                projection.source,
                budget_gb,
                available_gb,
                minimum_free,
                already_loaded,
                f"only {available_gb:.2f} GB is available; {required_available:.2f} GB is "
                "required to preserve the configured free-memory reserve",
                other_loaded_ram=other_loaded_ram,
                total_projected=total_projected,
            )
        return self._decision(
            model_name,
            True,
            projection.ram_gb,
            projection.source,
            budget_gb,
            available_gb,
            minimum_free,
            already_loaded,
            "projected RAM fits the configured budget and free-memory reserve",
            other_loaded_ram=other_loaded_ram,
            total_projected=total_projected,
        )

    async def ensure_allowed(
        self,
        backend: InferenceBackend,
        model_name: str,
        *,
        role: str = "resident",
        confirmed_loaded: bool = False,
    ) -> RamDecision:
        decision = await self.check(
            backend,
            model_name,
            role=role,
            confirmed_loaded=confirmed_loaded,
        )
        if not decision.allowed:
            raise RamBudgetError(decision)
        return decision

    async def _project(self, backend: InferenceBackend, model_name: str) -> _Projection | None:
        spec = self._registry.get(model_name)
        if spec is not None and spec.estimated_ram_gb is not None:
            source = (
                spec.estimate_source
                if spec.estimate_source != EstimateSource.UNKNOWN
                else EstimateSource.CONFIGURED
            )
            return _Projection(spec.estimated_ram_gb, source)
        try:
            remote_models = await backend.list_models()
        except BackendError:
            return None
        remote = next(
            (model for model in remote_models if same_model_name(model.name, model_name)), None
        )
        if remote is None or remote.size_gb is None:
            return None
        return _Projection(
            remote.size_gb * self._settings.hardware.ram_estimate_overhead,
            EstimateSource.DISK_SIZE,
        )

    async def _loaded_models(
        self, backend: InferenceBackend
    ) -> tuple[list[LoadedModel] | None, bool]:
        try:
            return await backend.loaded_models(), False
        except BackendError:
            return None, True

    def _exclusive_reclaimable_ram(self, loaded_models, model_name: str) -> float | None:
        total = 0.0
        for loaded in loaded_models:
            if same_model_name(loaded.name, model_name):
                continue
            if loaded.private_size_gb is not None:
                total += loaded.private_size_gb
            elif loaded.size_gb is not None:
                total += loaded.size_gb
            else:
                return None
        return total

    def _other_loaded_ram(self, loaded_models, model_name: str) -> float | None:
        if loaded_models is None:
            return 0.0
        total = 0.0
        for loaded in loaded_models:
            if same_model_name(loaded.name, model_name):
                continue
            spec = self._registry.get(loaded.name)
            if spec is not None and spec.estimated_ram_gb is not None:
                total += spec.estimated_ram_gb
            elif loaded.size_gb is not None:
                total += loaded.size_gb * self._settings.hardware.ram_estimate_overhead
            else:
                return None
        return total

    @staticmethod
    def _decision(
        model: str,
        allowed: bool,
        projected: float | None,
        source: EstimateSource,
        budget: float,
        available: float,
        minimum_free: float,
        already_loaded: bool,
        reason: str,
        *,
        other_loaded_ram: float = 0,
        total_projected: float | None = None,
    ) -> RamDecision:
        return RamDecision(
            model=model,
            allowed=allowed,
            projected_ram_gb=projected,
            estimate_source=source,
            budget_gb=budget,
            available_gb=available,
            minimum_free_after_load_gb=minimum_free,
            already_loaded=already_loaded,
            other_loaded_ram_gb=other_loaded_ram,
            total_projected_ram_gb=total_projected,
            reason=reason,
        )
