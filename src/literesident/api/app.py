"""FastAPI application factory for LiteResident."""

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from literesident.api.schemas import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    DeltaMessage,
    ErrorResponse,
    LoadModelRequest,
    ModelEntry,
    ModelList,
    UIBootstrap,
    UIModelEntry,
    UnloadModelsRequest,
    usage_from_stats,
)
from literesident.config import BYTES_PER_GB, ConfigError, Settings, load_settings
from literesident.models import (
    BackendError,
    ChatMessage,
    ContextOverflowError,
    GenerationStats,
    RamBudgetError,
    ResidentModel,
)
from literesident.models.registry import ModelRegistry, RegistryError, same_model_name
from literesident.models.sharding import (
    ByteShardStorage,
    MmapShardStorage,
    ModelShardManager,
    ShardCatalog,
)
from literesident.telemetry import TelemetryService, configure_logging, ram_snapshot


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _metadata(stats: GenerationStats | None, backend: str | None) -> dict[str, Any]:
    return {
        "backend": backend or (stats.backend if stats else None),
        "cache_hit": False,
        "verification": "not_run",
        "stats": stats.model_dump(mode="json", exclude_none=True) if stats else None,
    }


def _request_parts(
    request: ChatCompletionRequest,
) -> tuple[str, str | None, tuple[ChatMessage, ...]]:
    system_parts = [message.content for message in request.messages if message.role == "system"]
    context = tuple(message for message in request.messages[:-1] if message.role != "system")
    return (
        request.messages[-1].content,
        "\n\n".join(system_parts) if system_parts else None,
        context,
    )


def create_app(
    settings: Settings | None = None,
    *,
    resident: ResidentModel | None = None,
    telemetry: TelemetryService | None = None,
    registry_path: Path | None = None,
    shard_manager: ModelShardManager | None = None,
    shard_catalog: ShardCatalog | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    paths = settings.project_paths
    paths.ensure_writable_dirs()
    configure_logging(settings, paths.logs_dir)
    registry_path = registry_path or paths.config_dir / "models.yaml"
    try:
        registry = ModelRegistry.load(registry_path)
    except RegistryError:
        if resident is None:
            raise
        registry = ModelRegistry.empty()
    resident = resident or ResidentModel(settings, registry)
    telemetry = telemetry or TelemetryService(settings)
    if shard_manager is None and settings.sharding.enabled:
        manifest_path = settings.sharding.manifest_path
        manifest_file = manifest_path if manifest_path.is_absolute() else paths.root / manifest_path
        shard_catalog = ShardCatalog.load(manifest_file)
        models_root = settings.sharding.ollama_models_root or os.environ.get("OLLAMA_MODELS", "")
        if not models_root:
            raise ConfigError("sharding is enabled but OLLAMA_MODELS is not configured")
        storage_type = (
            MmapShardStorage if settings.sharding.storage_mode == "mmap" else ByteShardStorage
        )
        storage = storage_type(models_root)
        budget_gb = min(
            settings.sharding.ram_budget_gb or settings.hardware.model_budget_gb,
            settings.hardware.model_budget_gb,
        )
        shard_manager = ModelShardManager(
            shard_catalog,
            storage,
            ram_budget_bytes=round(budget_gb * BYTES_PER_GB),
            min_free_bytes=round(settings.hardware.min_free_after_load_gb * BYTES_PER_GB),
            max_concurrent_loads=settings.sharding.max_concurrent_loads,
            scratch_overhead_bytes=round(
                settings.sharding.scratch_overhead_mib * 1024 * 1024
            ),
            pressure_threshold=settings.sharding.pressure_threshold,
            affinity_slots=settings.sharding.affinity_slots,
            prefetch_max_bytes=round(settings.sharding.prefetch_max_mib * 1024 * 1024),
            prefetch_deadline_s=settings.sharding.prefetch_deadline_s,
        )
    if shard_catalog is None and shard_manager is not None:
        shard_catalog = shard_manager.catalog

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.paths = paths
        app.state.registry = registry
        app.state.resident = resident
        app.state.telemetry = telemetry
        app.state.shard_manager = shard_manager
        app.state.shard_catalog = shard_catalog
        yield
        await resident.close()
        if shard_manager is not None:
            await shard_manager.close()

    app = FastAPI(
        title="LiteResident",
        version="0.1.0",
        description="Local-first, CPU-only resident inference with RAM guardrails.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.paths = paths
    app.state.registry = registry
    app.state.resident = resident
    app.state.telemetry = telemetry
    app.state.shard_manager = shard_manager
    app.state.shard_catalog = shard_catalog

    @app.exception_handler(BackendError)
    async def backend_error_handler(request: Request, exc: BackendError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error={"message": str(exc), "type": "backend_error", "code": "backend_unavailable"}
            ).model_dump(mode="json"),
        )

    @app.exception_handler(RamBudgetError)
    async def ram_error_handler(request: Request, exc: RamBudgetError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error={
                    "message": str(exc),
                    "type": "memory_error",
                    "code": "ram_budget_exceeded",
                    "details": {"decision": exc.decision.model_dump(mode="json")},
                }
            ).model_dump(mode="json"),
        )

    @app.exception_handler(ContextOverflowError)
    async def context_error_handler(request: Request, exc: ContextOverflowError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error={
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "context_overflow",
                }
            ).model_dump(mode="json"),
        )

    @app.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        return FileResponse(Path(__file__).resolve().parents[1] / "ui" / "index.html")

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        resident_health = await request.app.state.resident.health()
        return {
            "status": resident_health.status,
            "active_backend": resident_health.active_backend,
            "configured_model": resident_health.configured_model,
            "ram": ram_snapshot().model_dump(mode="json"),
            "model_budget_gb": resident_health.model_budget_gb,
            "backends": {
                name: status.model_dump(mode="json")
                for name, status in resident_health.backends.items()
            },
        }

    @app.get("/v1/status")
    async def status(request: Request) -> dict[str, Any]:
        return {
            "health": await health(request),
            "last_request": (
                request.app.state.telemetry.last_record.model_dump(mode="json", exclude_none=True)
                if request.app.state.telemetry.last_record
                else None
            ),
        }

    @app.get("/v1/shards/status")
    async def shard_status(request: Request) -> dict[str, Any]:
        manager: ModelShardManager | None = request.app.state.shard_manager
        catalog: ShardCatalog | None = request.app.state.shard_catalog
        if manager is None:
            return {
                "enabled": False,
                "runtime_attached": False,
                "manifest_path": str(settings.sharding.manifest_path),
                "note": "Sharding is disabled; normal whole-model inference is unchanged.",
            }
        try:
            loaded = await request.app.state.resident.loaded_models()
        except BackendError:
            loaded = None
        external_bytes = (
            None
            if loaded is None or any(model.size_gb is None for model in loaded)
            else round(sum(model.size_gb or 0.0 for model in loaded) * BYTES_PER_GB)
        )
        manager.set_external_model_bytes(external_bytes)
        installed_names = sorted(
            name
            for manifest in catalog.manifests
            for name in manifest.metadata.get("installed_names", ())
        ) if catalog is not None else []
        return {
            "enabled": True,
            "runtime_attached": False,
            "storage_mode": manager.storage.mode,
            "manifest_count": len(catalog.manifests) if catalog is not None else 0,
            "installed_names": installed_names,
            "shard_count": (
                sum(len(manifest.shards) for manifest in catalog.manifests)
                if catalog is not None
                else 0
            ),
            "measured_moe_expert_shards": (
                sum(
                    shard.kind == "moe_expert" and shard.provenance == "measured"
                    for manifest in catalog.manifests
                    for shard in manifest.shards
                )
                if catalog is not None
                else 0
            ),
            "external_loaded_model_bytes": external_bytes,
            "telemetry": manager.snapshot().model_dump(mode="json"),
            "note": (
                "Ollama executes whole models; no transformer-layer or expert executor "
                "is attached to the chat path."
            ),
        }

    @app.get("/v1/models", response_model=ModelList)
    async def models(request: Request) -> ModelList:
        remote_models = await request.app.state.resident.list_models()
        return ModelList(
            data=[ModelEntry(id=model.name, owned_by="local") for model in remote_models]
        )

    @app.get("/v1/ui/bootstrap", response_model=UIBootstrap)
    async def ui_bootstrap(request: Request) -> UIBootstrap:
        resident: ResidentModel = request.app.state.resident
        health_data = await health(request)
        try:
            installed = [model.name for model in await resident.list_models()]
        except BackendError:
            installed = []
        try:
            loaded = await resident.loaded_models()
        except BackendError:
            loaded = None
        loaded_names = [model.name for model in loaded] if loaded is not None else []
        entries: list[UIModelEntry] = []
        names = sorted(
            registry.names(),
            key=lambda name: (registry.get(name).role.value != "resident", name),
        )
        for name in names:
            spec = registry.get(name)
            if spec is None:
                continue
            is_installed = any(
                same_model_name(name, installed_name) for installed_name in installed
            )
            label = "Qwen3.8 27B CPU" if name == settings.deep_model.model_name else name
            entries.append(
                UIModelEntry(
                    id=name,
                    label=label,
                    role=spec.role.value,
                    backend=spec.backend or settings.resident_model.backend,
                    context_tokens=spec.context_tokens,
                    estimated_ram_gb=spec.estimated_ram_gb,
                    quantization=spec.quantization,
                    installed=is_installed,
                    available=is_installed,
                    loaded=any(
                        same_model_name(name, loaded_name) for loaded_name in loaded_names
                    ),
                )
            )
        return UIBootstrap(
            health=health_data,
            configured_model=resident.configured_model,
            models=entries,
            deep_model=settings.deep_model.model_dump(mode="json"),
        )

    @app.post("/v1/models/load")
    async def load_model(payload: LoadModelRequest, request: Request) -> dict[str, Any]:
        resident: ResidentModel = request.app.state.resident
        if (
            payload.model
            and not same_model_name(payload.model, resident.configured_model)
            and registry.get(payload.model) is None
        ):
            raise HTTPException(
                status_code=404,
                detail=f"model {payload.model!r} is not registered",
            )
        return await resident.preload(payload.model)

    @app.post("/v1/models/unload")
    async def unload_models(payload: UnloadModelsRequest, request: Request) -> dict[str, Any]:
        unloaded = await request.app.state.resident.unload_models(payload.model)
        return {"unloaded": unloaded}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        payload: ChatCompletionRequest, request: Request
    ) -> ChatCompletionResponse | StreamingResponse:
        resident: ResidentModel = request.app.state.resident
        if (
            payload.model
            and not same_model_name(payload.model, resident.configured_model)
            and registry.get(payload.model) is None
        ):
            raise HTTPException(
                status_code=404,
                detail=f"model {payload.model!r} is not registered; choose an installed "
                "registry model or the configured resident model",
            )
        prompt, system_prompt, context = _request_parts(payload)
        request_id = uuid4().hex
        created = int(time.time())
        completion_id = f"chatcmpl-{request_id}"
        model_name = payload.model or resident.configured_model
        options = {
            "system_prompt": system_prompt,
            "context": context,
            "max_tokens": payload.max_tokens,
            "temperature": payload.temperature,
            "stop": payload.stop or (),
            "top_p": payload.top_p,
            "top_k": payload.top_k,
            "thinking": payload.thinking,
            "model": payload.model,
        }

        if payload.stream:

            async def event_stream() -> AsyncIterator[str]:
                nonlocal model_name
                stats: GenerationStats | None = None
                backend = resident.active_backend
                finish_reason = "stop"
                try:
                    async for event in resident.stream(prompt, **options):
                        backend = event.stats.backend if event.stats else backend
                        if event.text:
                            chunk = ChatCompletionChunk(
                                id=completion_id,
                                created=created,
                                model=event.stats.model if event.stats else model_name,
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=DeltaMessage(content=event.text)
                                    )
                                ],
                            )
                            yield _sse(chunk.model_dump(mode="json", exclude_none=True))
                        if event.stats is not None:
                            stats = event.stats
                            model_name = stats.model
                            backend = stats.backend
                        if event.finish_reason is not None:
                            finish_reason = event.finish_reason.value
                    if stats is None:
                        raise RuntimeError("generation ended without statistics")
                    final_chunk = ChatCompletionChunk(
                        id=completion_id,
                        created=created,
                        model=model_name,
                        choices=[
                            ChatCompletionChunkChoice(
                                delta=DeltaMessage(), finish_reason=finish_reason
                            )
                        ],
                        usage=usage_from_stats(stats),
                        literesident=_metadata(stats, backend),
                    )
                    request.app.state.telemetry.record_generation(
                        request_id=request_id,
                        model=model_name,
                        backend=backend or stats.backend,
                        prompt=prompt,
                        stats=stats,
                    )
                    yield _sse(final_chunk.model_dump(mode="json", exclude_none=True))
                except Exception as exc:
                    request.app.state.telemetry.record_generation(
                        request_id=request_id,
                        model=model_name,
                        backend=backend or "unknown",
                        prompt=prompt,
                        error=str(exc),
                    )
                    yield _sse(
                        ErrorResponse(
                            error={"message": str(exc), "type": "generation_error"}
                        ).model_dump(mode="json")
                    )
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            result = await resident.generate(prompt, **options)
        except Exception as exc:
            request.app.state.telemetry.record_generation(
                request_id=request_id,
                model=model_name,
                backend=resident.active_backend or "unknown",
                prompt=prompt,
                error=str(exc),
            )
            raise
        request.app.state.telemetry.record_generation(
            request_id=request_id,
            model=result.stats.model,
            backend=result.stats.backend,
            prompt=prompt,
            stats=result.stats,
        )
        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=result.stats.model,
            choices=[
                ChatCompletionChoice(
                    message={"role": "assistant", "content": result.text},
                    finish_reason=result.finish_reason.value,
                )
            ],
            usage=usage_from_stats(result.stats),
            literesident=_metadata(result.stats, result.stats.backend),
        )

    return app
