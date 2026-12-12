# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""FastAPI application factory for LiteResident."""

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from literesident.api.hardening import HardeningMiddleware
from literesident.api.schemas import (
    AddLinkRequest,
    AttachmentList,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CloudModelEntry,
    ConnectedProviderResponse,
    ConnectProviderRequest,
    CreateKnowledgeBaseRequest,
    DeltaMessage,
    ErrorResponse,
    KnowledgeBaseDetail,
    KnowledgeBaseEntry,
    KnowledgeBaseList,
    LoadModelRequest,
    ModelEntry,
    ModelList,
    ProviderEntry,
    ProviderList,
    ProviderModelList,
    SourceEntry,
    UIBootstrap,
    UIModelEntry,
    UnloadModelsRequest,
    UsageResponse,
    token_usage,
    usage_from_stats,
)
from literesident.config import (
    BYTES_PER_GB,
    ConfigError,
    Settings,
    external_engine_key,
    is_external_backend,
    load_settings,
)
from literesident.models import (
    BackendError,
    ChatMessage,
    ContextOverflowError,
    GenerationStats,
    RamBudgetError,
    ResidentModel,
    external_providers,
)
from literesident.models.cloud import cloud_ref, parse_cloud_ref
from literesident.models.context import estimate_tokens
from literesident.models.external_engine import EXTERNAL_RUNTIME_NOTE
from literesident.models.registry import ModelRegistry, RegistryError, same_model_name
from literesident.models.sharding import (
    ByteShardStorage,
    MmapShardStorage,
    ModelShardManager,
    ShardCatalog,
)
from literesident.retrieval import (
    SUPPORTED_FORMATS,
    DocumentError,
    DocumentTooLargeError,
    KnowledgeError,
    KnowledgeStore,
    SourceNotFoundError,
    build_evidence,
    fetch_link,
)
from literesident.telemetry import (
    TelemetryService,
    UsageLedger,
    configure_logging,
    ram_snapshot,
)

_PROVIDER_CATALOGUE_TTL_S = 300.0


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _metadata(
    stats: GenerationStats | None,
    backend: str | None,
    sources: list[dict[str, Any]] | None = None,
    trimmed: int = 0,
) -> dict[str, Any]:
    active = backend or (stats.backend if stats else None)
    metadata: dict[str, Any] = {
        "backend": active,
        "cache_hit": False,
        "verification": "not_run",
        "tokens": token_usage(stats).model_dump(mode="json") if stats else None,
        "stats": stats.model_dump(mode="json", exclude_none=True) if stats else None,
        "sources": sources or [],
    }
    if active is not None and is_external_backend(active):
        metadata["runtime_note"] = EXTERNAL_RUNTIME_NOTE
    if trimmed:
        metadata["context_trimmed"] = trimmed
    return metadata


async def _upload_bytes(file: UploadFile, max_bytes: int) -> bytes:
    data = bytearray()
    try:
        while True:
            part = await file.read(64 * 1024)
            if not part:
                break
            data.extend(part)
            if len(data) > max_bytes:
                raise DocumentTooLargeError(
                    f"file exceeds the {max_bytes:,}-byte upload limit"
                )
    finally:
        await file.close()
    return bytes(data)


def _retrieval_query(payload: ChatCompletionRequest) -> str:
    for message in reversed(payload.messages):
        if message.role != "user":
            continue
        if message.content.startswith("Continue the previous assistant answer"):
            continue
        return message.content
    return payload.messages[-1].content


def _selectable_model(
    name: str, resident: ResidentModel, registry: ModelRegistry, settings: Settings
) -> bool:
    """A chat request may name a registry entry, the resident model, or a cloud reference."""
    return (
        same_model_name(name, resident.configured_model)
        or registry.get(name) is not None
        or parse_cloud_ref(name, settings.providers) is not None
    )


def _remote_model(name: str, registry: ModelRegistry, settings: Settings) -> bool:
    """True when a provider, not this machine, would run the model."""
    if parse_cloud_ref(name, settings.providers) is not None:
        return True
    spec = registry.get(name)
    return spec is not None and spec.runs_remotely


async def _ui_model_entries(
    resident: ResidentModel,
    registry: ModelRegistry,
    settings: Settings,
) -> list[UIModelEntry]:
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
    providers = settings.provider_status()
    names = sorted(
        registry.names(),
        key=lambda name: (registry.get(name).role.value != "resident", name),
    )
    for name in names:
        spec = registry.get(name)
        if spec is None:
            continue
        provider = providers.get(spec.backend) if spec.runs_remotely else None
        if provider is not None:
            # A cloud model is reachable exactly when its key is, with no local install
            # and no RAM cost to check.
            entries.append(
                UIModelEntry(
                    id=name,
                    label=name,
                    role=spec.role.value,
                    backend=spec.backend or "",
                    context_tokens=spec.context_tokens,
                    estimated_ram_gb=None,
                    quantization=spec.quantization,
                    installed=provider["configured"],
                    available=provider["configured"],
                    loaded=False,
                    remote=True,
                    provider=provider["display_name"],
                    api_key_env=provider["api_key_env"],
                    reason=(
                        None
                        if provider["configured"]
                        else "add {} to .env to use {}".format(
                            provider["api_key_env"], provider["display_name"]
                        )
                    ),
                )
            )
            continue
        is_installed = any(same_model_name(name, installed_name) for installed_name in installed)
        label = "Qwen3.8 27B CPU" if name == settings.deep_model.model_name else name
        backend_name = spec.backend or settings.resident_model.backend
        engine_key = external_engine_key(backend_name)
        engine = settings.external_engine(backend_name) if engine_key else None
        entries.append(
            UIModelEntry(
                id=name,
                label=label,
                role=spec.role.value,
                backend=backend_name,
                context_tokens=spec.context_tokens,
                estimated_ram_gb=spec.estimated_ram_gb,
                quantization=spec.quantization,
                installed=is_installed,
                available=is_installed,
                loaded=any(same_model_name(name, loaded_name) for loaded_name in loaded_names),
                thinking_locked=bool(spec.thinking_locked),
                external_engine=(engine.display_name or engine_key) if engine else None,
                runtime_note=EXTERNAL_RUNTIME_NOTE if engine is not None else None,
            )
        )
    entries.extend(_external_model_entries(settings, providers))
    return entries


def _external_model_entries(
    settings: Settings, providers: dict[str, dict[str, Any]]
) -> list[UIModelEntry]:
    """Models the user connected from the Connect panel, so the picker lists them by name.

    ``context_tokens`` stays 0 because an arbitrary vendor's window is not known until it answers;
    the UI drops the claim rather than inventing one.
    """
    entries: list[UIModelEntry] = []
    for name, provider in sorted(settings.providers.external.items()):
        status = providers.get(name) or {}
        reachable = bool(status.get("configured"))
        for model_id in provider.model_ids:
            entries.append(
                UIModelEntry(
                    id=cloud_ref(name, model_id),
                    label=f"{model_id} · {provider.display_name}",
                    role="general",
                    backend=name,
                    context_tokens=0,
                    estimated_ram_gb=None,
                    quantization=None,
                    installed=reachable,
                    available=reachable,
                    loaded=False,
                    remote=True,
                    provider=provider.display_name,
                    api_key_env=provider.api_key_env,
                    reason=(
                        None
                        if reachable
                        else "paste the key under Connect a model, or add "
                        + provider.api_key_env
                        + " to .env"
                    ),
                )
            )
    return entries


def _record_usage(ledger: UsageLedger, stats: GenerationStats) -> None:
    tokens = token_usage(stats)
    ledger.record(
        model=stats.model,
        backend=stats.backend,
        input_tokens=tokens.input_tokens,
        output_tokens=tokens.output_tokens,
        input_source=tokens.input_source,
        output_source=tokens.output_source,
    )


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
    usage_ledger: UsageLedger | None = None,
    registry_path: Path | None = None,
    shard_manager: ModelShardManager | None = None,
    shard_catalog: ShardCatalog | None = None,
    knowledge_store: KnowledgeStore | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    paths = settings.project_paths
    paths.ensure_writable_dirs()
    configure_logging(settings, paths.logs_dir)
    knowledge_store = knowledge_store or KnowledgeStore(paths.knowledge_dir, settings.retrieval)
    usage_ledger = usage_ledger or UsageLedger(paths.logs_dir / "usage_ledger.jsonl")
    registry_path = registry_path or paths.config_dir / "models.yaml"
    try:
        registry = ModelRegistry.load(
            registry_path,
            enabled_external_engines=settings.backends.enabled_external(),
        )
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
        app.state.usage_ledger = usage_ledger
        app.state.knowledge_store = knowledge_store
        app.state.shard_manager = shard_manager
        app.state.shard_catalog = shard_catalog
        await asyncio.to_thread(knowledge_store.prune_attachments)
        restore = getattr(resident, "restore_native_runtime", None)
        if restore is not None:
            try:
                restored = await restore()
            except Exception as exc:  # startup must never fail because of a stale child
                logging.getLogger(__name__).warning("native runtime restore failed: %s", exc)
            else:
                if restored and restored.get("model"):
                    logging.getLogger(__name__).info(
                        "native runtime restored: %s", restored
                    )
        yield
        await resident.close()
        if shard_manager is not None:
            await shard_manager.close()

    app = FastAPI(
        title="LiteResident",
        version="0.1.0",
        description="Local-first, CPU-only resident inference with RAM guardrails.",
        lifespan=lifespan,
        # Swagger UI and ReDoc load their JavaScript from a CDN. That is a cloud dependency in a
        # local-first tool and it cannot be served under the page's own Content Security Policy;
        # /openapi.json stays for tooling and the UI's Connect-a-model guide is the human copy.
        docs_url=None,
        redoc_url=None,
    )
    app.add_middleware(
        HardeningMiddleware,
        bind_host=settings.api.host,
        allowed_hosts=list(settings.api.allowed_hosts),
        max_body_bytes=settings.api.max_request_body_bytes,
    )
    app.state.settings = settings
    app.state.paths = paths
    app.state.registry = registry
    app.state.resident = resident
    app.state.telemetry = telemetry
    app.state.usage_ledger = usage_ledger
    app.state.knowledge_store = knowledge_store
    app.state.shard_manager = shard_manager
    app.state.shard_catalog = shard_catalog

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "request failed"
        content = {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": f"http_{exc.status_code}",
            },
            "detail": exc.detail,
        }
        if exc.headers:
            return JSONResponse(
                status_code=exc.status_code, content=content, headers=dict(exc.headers)
            )
        return JSONResponse(status_code=exc.status_code, content=content)

    @app.exception_handler(KnowledgeError)
    async def knowledge_error_handler(request: Request, exc: KnowledgeError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error={"message": str(exc), "type": "knowledge_error", "code": exc.code}
            ).model_dump(mode="json"),
        )

    @app.exception_handler(DocumentError)
    async def document_error_handler(request: Request, exc: DocumentError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error={"message": str(exc), "type": "invalid_request_error", "code": exc.code}
            ).model_dump(mode="json"),
        )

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

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Answer a rejected body with the envelope the UI already reads.

        FastAPI's default 422 payload is ``{"detail": [...]}``, while every other failure this API
        raises is ``{"error": {"message", "type", "code"}}``. The chat page only understands the
        second shape, so any bound it tripped over surfaced as "Request failed (422)" with no
        reason and no next step.
        """
        errors = exc.errors() or [{}]
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        reason = str(first.get("msg") or "the request body did not validate")
        message = f"{location}: {reason}" if location else reason
        if len(errors) > 1:
            message = f"{message} (and {len(errors) - 1} more problem(s) in this request)"
        body = exc.body if isinstance(exc.body, dict) else {}
        requested_model = body.get("model")
        request.app.state.telemetry.record_rejection(
            request_id=uuid4().hex,
            model=requested_model if isinstance(requested_model, str) else None,
            reason=message,
        )
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error={
                    "message": message,
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            ).model_dump(mode="json"),
        )

    @app.get("/", include_in_schema=False)
    async def root() -> FileResponse:
        return FileResponse(Path(__file__).resolve().parents[1] / "ui" / "index.html")

    @app.get("/app.js", include_in_schema=False)
    async def ui_script() -> FileResponse:
        return FileResponse(
            Path(__file__).resolve().parents[1] / "ui" / "app.js",
            media_type="text/javascript",
        )

    @app.get("/app.css", include_in_schema=False)
    async def ui_stylesheet() -> FileResponse:
        return FileResponse(
            Path(__file__).resolve().parents[1] / "ui" / "app.css",
            media_type="text/css",
        )

    @app.get("/connect-a-model.md", include_in_schema=False)
    async def connect_a_model_guide() -> FileResponse:
        path = Path(__file__).resolve().parents[1] / "ui" / "connect-a-model.md"
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "guide_missing",
                    "message": "the connect-a-model guide is not installed",
                },
            )
        return FileResponse(path, media_type="text/markdown; charset=utf-8")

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
        native_status: dict[str, Any] = {"runtime_attached": False, "active_model": None}
        status_reader = getattr(request.app.state.resident, "shard_status", None)
        if status_reader is not None:
            try:
                native_status = await status_reader()
            except BackendError as exc:
                native_status = {"runtime_attached": False, "error": str(exc)}
        native_enabled = settings.resident_model.backend == "llama_cpp_sharded" or any(
            (spec := registry.get(name)) is not None and spec.backend == "llama_cpp_sharded"
            for name in registry.names()
        )
        if manager is None:
            if not native_enabled:
                return {
                    "enabled": False,
                    "runtime_attached": False,
                    "manifest_path": str(settings.sharding.manifest_path),
                    "note": "Sharding is disabled; normal whole-model inference is unchanged.",
                }
            return {
                "enabled": True,
                "runtime_attached": bool(native_status.get("runtime_attached")),
                "executor": native_status,
                "note": "Native llama.cpp layer shards stream through a managed local process.",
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
            "runtime_attached": bool(native_status.get("runtime_attached")),
            "executor": native_status,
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
                "Native llama.cpp layer shards are active; the inventory manager remains "
                "available for simulation and benchmark telemetry."
            ),
        }

    @app.get("/v1/models", response_model=ModelList)
    async def models(request: Request) -> ModelList:
        remote_models = await request.app.state.resident.list_models()
        entries = [ModelEntry(id=model.name, owned_by="local") for model in remote_models]
        providers = settings.provider_status()
        for name in registry.names():
            spec = registry.get(name)
            if spec is None or not spec.runs_remotely:
                continue
            provider = providers.get(spec.backend or "")
            if provider is not None and provider["configured"]:
                entries.append(ModelEntry(id=name, owned_by=provider["display_name"]))
        return ModelList(data=entries)

    @app.get("/v1/providers", response_model=ProviderList)
    async def providers(request: Request) -> ProviderList:
        """Provider readiness only: an API key value is never returned by this API."""
        del request
        return ProviderList(
            data=[
                ProviderEntry(name=name, **status)
                for name, status in settings.provider_status().items()
            ]
        )

    # provider name -> (monotonic time fetched, entries). Per app so tests start clean.
    catalogue_cache: dict[str, tuple[float, list[CloudModelEntry]]] = {}

    @app.get("/v1/providers/{name}/models", response_model=ProviderModelList)
    async def provider_models(
        name: str, request: Request, refresh: bool = False
    ) -> ProviderModelList:
        """List what one provider's key can reach, asked from the provider itself.

        The catalogue is cached because a vendor adds models on its own schedule, the chat UI
        opens this on every menu visit, and a request per visit would bill the key for nothing.
        """
        resident: ResidentModel = request.app.state.resident
        status = settings.provider_status().get(name)
        if status is None:
            raise HTTPException(
                status_code=404,
                detail=f"{name!r} is not a provider in config/settings.yaml or a connected vendor",
            )
        if not status["configured"]:
            raise HTTPException(
                status_code=400,
                detail="add {} to .env to list {} models".format(
                    status["api_key_env"], status["display_name"]
                ),
            )
        cached = catalogue_cache.get(name)
        if cached is not None and not refresh:
            age = time.monotonic() - cached[0]
            if age < _PROVIDER_CATALOGUE_TTL_S:
                return ProviderModelList(
                    provider=name,
                    display_name=status["display_name"],
                    models=cached[1],
                    fetched_at=time.time() - age,
                    cached=True,
                )
        entries = [
            CloudModelEntry(
                id=model.name,
                ref=cloud_ref(name, model.name),
                label=model.name,
                provider=name,
                owned_by=status["display_name"],
            )
            for model in await resident.provider_models(name)
            if model.name
        ]
        entries.sort(key=lambda entry: entry.id)
        catalogue_cache[name] = (time.monotonic(), entries)
        return ProviderModelList(
            provider=name,
            display_name=status["display_name"],
            models=entries,
            fetched_at=time.time(),
            cached=False,
        )

    @app.post("/v1/providers/external", response_model=ConnectedProviderResponse)
    async def connect_external_provider(
        payload: ConnectProviderRequest, request: Request
    ) -> ConnectedProviderResponse:
        """Point LiteResident at a vendor that settings.yaml does not list.

        The key is read once, held in the process, and never written to disk, echoed back, or
        logged. The endpoint is refused unless it is HTTPS or this machine, so a key can only
        ever travel encrypted.
        """
        try:
            vendor, provider, key_held = external_providers.connect(
                settings,
                display_name=payload.display_name,
                base_url=payload.base_url,
                model_ids=payload.model_ids,
                kind=payload.kind,
                name=payload.name,
                api_key=payload.api_key,
                api_key_env=payload.api_key_env,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        request.app.state.resident.invalidate_provider(vendor)
        catalogue_cache.pop(vendor, None)
        status = settings.provider_status()[vendor]
        return ConnectedProviderResponse(
            provider=ProviderEntry(name=vendor, **status),
            key_held=key_held,
            models=_external_model_entries(settings, settings.provider_status()),
        )

    @app.delete("/v1/providers/external/{name}", response_model=ProviderList)
    async def disconnect_external_provider(name: str, request: Request) -> ProviderList:
        """Forget a connected vendor and its in-memory key. Authored vendors stay put."""
        try:
            external_providers.disconnect(settings, name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        catalogue_cache.pop(name, None)
        request.app.state.resident.invalidate_provider(name)
        return ProviderList(
            data=[
                ProviderEntry(name=key, **value)
                for key, value in settings.provider_status().items()
            ]
        )

    @app.get("/v1/ui/bootstrap", response_model=UIBootstrap)
    async def ui_bootstrap(request: Request) -> UIBootstrap:
        resident: ResidentModel = request.app.state.resident
        health_data = await health(request)
        try:
            shards = await resident.shard_status()
        except BackendError:
            shards = {"runtime_attached": False, "error": "native shard status unavailable"}
        return UIBootstrap(
            health=health_data,
            configured_model=resident.configured_model,
            models=await _ui_model_entries(resident, registry, settings),
            deep_model=settings.deep_model.model_dump(mode="json"),
            shards=shards,
            providers=[
                ProviderEntry(name=name, **status)
                for name, status in settings.provider_status().items()
            ],
        )

    @app.get("/v1/usage", response_model=UsageResponse)
    async def usage(request: Request) -> UsageResponse:
        summary = await asyncio.to_thread(request.app.state.usage_ledger.summary)
        return UsageResponse(
            **summary.model_dump(),
            models=await _ui_model_entries(
                request.app.state.resident, registry, settings
            ),
        )

    @app.get("/v1/knowledge/bases", response_model=KnowledgeBaseList)
    async def list_knowledge_bases(request: Request) -> KnowledgeBaseList:
        store: KnowledgeStore = request.app.state.knowledge_store
        entries = await asyncio.to_thread(store.list_knowledge_bases)
        limits = settings.retrieval
        return KnowledgeBaseList(
            knowledge_bases=entries,
            limits={
                "max_file_bytes": limits.max_file_bytes,
                "max_url_bytes": limits.max_url_bytes,
                "max_attachments_per_request": limits.max_attachments_per_request,
                "max_sources_per_kb": limits.max_sources_per_kb,
                "attachment_retention_hours": limits.attachment_retention_hours,
                "supported_formats": SUPPORTED_FORMATS,
            },
        )

    @app.post(
        "/v1/knowledge/bases",
        response_model=KnowledgeBaseEntry,
        status_code=201,
    )
    async def create_knowledge_base(
        payload: CreateKnowledgeBaseRequest, request: Request
    ) -> KnowledgeBaseEntry:
        store: KnowledgeStore = request.app.state.knowledge_store
        entry = await asyncio.to_thread(
            store.create_knowledge_base, payload.name, payload.description
        )
        return KnowledgeBaseEntry(**entry)

    @app.get("/v1/knowledge/bases/{knowledge_base_id}", response_model=KnowledgeBaseDetail)
    async def get_knowledge_base(
        knowledge_base_id: str, request: Request
    ) -> KnowledgeBaseDetail:
        store: KnowledgeStore = request.app.state.knowledge_store
        entry = await asyncio.to_thread(store.require_knowledge_base, knowledge_base_id)
        sources = await asyncio.to_thread(store.list_sources, knowledge_base_id)
        return KnowledgeBaseDetail(**entry, sources=sources)

    @app.delete("/v1/knowledge/bases/{knowledge_base_id}")
    async def delete_knowledge_base(knowledge_base_id: str, request: Request) -> dict[str, Any]:
        store: KnowledgeStore = request.app.state.knowledge_store
        deleted = await asyncio.to_thread(store.delete_knowledge_base, knowledge_base_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="knowledge base was not found")
        return {"deleted": knowledge_base_id}

    @app.post(
        "/v1/knowledge/bases/{knowledge_base_id}/files",
        response_model=SourceEntry,
        status_code=201,
    )
    async def add_knowledge_file(
        knowledge_base_id: str,
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> SourceEntry:
        store: KnowledgeStore = request.app.state.knowledge_store
        await asyncio.to_thread(store.require_knowledge_base, knowledge_base_id)
        data = await _upload_bytes(file, settings.retrieval.max_file_bytes)
        entry = await asyncio.to_thread(
            store.add_file,
            data,
            file.filename or "upload",
            knowledge_base_id=knowledge_base_id,
            content_type=file.content_type,
        )
        return SourceEntry(**entry)

    @app.post(
        "/v1/knowledge/bases/{knowledge_base_id}/links",
        response_model=SourceEntry,
        status_code=201,
    )
    async def add_knowledge_link(
        knowledge_base_id: str,
        payload: AddLinkRequest,
        request: Request,
    ) -> SourceEntry:
        store: KnowledgeStore = request.app.state.knowledge_store
        await asyncio.to_thread(store.require_knowledge_base, knowledge_base_id)
        fetched = await fetch_link(payload.url, settings.retrieval)
        entry = await asyncio.to_thread(
            store.add_file,
            fetched.data,
            fetched.filename,
            knowledge_base_id=knowledge_base_id,
            kind="link",
            origin=fetched.url,
            content_type=fetched.content_type,
        )
        return SourceEntry(**entry)

    @app.delete("/v1/knowledge/bases/{knowledge_base_id}/sources/{source_id}")
    async def delete_knowledge_source(
        knowledge_base_id: str, source_id: str, request: Request
    ) -> dict[str, Any]:
        store: KnowledgeStore = request.app.state.knowledge_store
        await asyncio.to_thread(store.require_knowledge_base, knowledge_base_id)
        source = await asyncio.to_thread(store.get_source, source_id)
        if source is None or source["knowledge_base_id"] != knowledge_base_id:
            raise SourceNotFoundError(f"source {source_id!r} was not found in this knowledge base")
        await asyncio.to_thread(store.delete_source, source_id)
        return {"deleted": source_id}

    @app.post("/v1/attachments", response_model=SourceEntry, status_code=201)
    async def upload_attachment(
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> SourceEntry:
        store: KnowledgeStore = request.app.state.knowledge_store
        data = await _upload_bytes(file, settings.retrieval.max_file_bytes)
        entry = await asyncio.to_thread(
            store.add_file,
            data,
            file.filename or "attachment",
            content_type=file.content_type,
        )
        return SourceEntry(**entry)

    @app.get("/v1/attachments", response_model=AttachmentList)
    async def list_attachments(request: Request) -> AttachmentList:
        store: KnowledgeStore = request.app.state.knowledge_store
        entries = await asyncio.to_thread(store.list_attachments)
        return AttachmentList(attachments=entries)

    @app.delete("/v1/attachments/{source_id}")
    async def delete_attachment(source_id: str, request: Request) -> dict[str, Any]:
        store: KnowledgeStore = request.app.state.knowledge_store
        source = await asyncio.to_thread(store.get_source, source_id)
        if source is None or source["scope"] != "attachment":
            raise SourceNotFoundError(f"attachment {source_id!r} was not found")
        await asyncio.to_thread(store.delete_source, source_id)
        return {"deleted": source_id}

    @app.post("/v1/models/load")
    async def load_model(payload: LoadModelRequest, request: Request) -> dict[str, Any]:
        resident: ResidentModel = request.app.state.resident
        if payload.model and not _selectable_model(payload.model, resident, registry, settings):
            raise HTTPException(
                status_code=404,
                detail=f"model {payload.model!r} is not registered",
            )
        if payload.model and _remote_model(payload.model, registry, settings):
            raise HTTPException(
                status_code=400,
                detail=f"{payload.model} runs on the provider's servers: nothing loads "
                "locally, so send a message instead",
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
        if payload.model and not _selectable_model(payload.model, resident, registry, settings):
            raise HTTPException(
                status_code=404,
                detail=f"model {payload.model!r} is not registered; choose an installed "
                "registry model, a @provider:model cloud reference, or the configured "
                "resident model",
            )
        prompt, system_prompt, context = _request_parts(payload)
        request_id = uuid4().hex
        created = int(time.time())
        completion_id = f"chatcmpl-{request_id}"
        model_name = payload.model or resident.configured_model
        if payload.tools:
            spec = registry.get(model_name)
            named_backend = spec.backend if spec and spec.backend else ""
            engine = settings.external_engine(named_backend)
            engine_key = external_engine_key(named_backend)
            if engine is not None and engine_key is not None and not engine.supports_tools:
                raise HTTPException(
                    status_code=400,
                    detail=f"external engine {engine_key} is registered with supports_tools: "
                    "false, so this request's tool definitions would be silently dropped. "
                    "Set supports_tools: true for that engine only after verifying it returns "
                    "structured tool calls; LiteResident will not answer the tools with a "
                    "different runtime instead.",
                )

        evidence_sources: list[dict[str, Any]] = []
        if payload.attachment_ids or payload.knowledge_base_id:
            if len(payload.attachment_ids) > settings.retrieval.max_attachments_per_request:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "a request may include at most "
                        f"{settings.retrieval.max_attachments_per_request} attachments"
                    ),
                )
            store: KnowledgeStore = request.app.state.knowledge_store
            await asyncio.to_thread(store.prune_attachments)
            attachments = await asyncio.to_thread(store.require_sources, payload.attachment_ids)
            if any(source["scope"] != "attachment" for source in attachments):
                raise HTTPException(status_code=400, detail="invalid attachment source")
            if payload.knowledge_base_id:
                await asyncio.to_thread(
                    store.require_knowledge_base, payload.knowledge_base_id
                )
            spec = registry.get(model_name)
            context_tokens = (
                spec.context_tokens if spec else settings.resident_model.context_tokens
            )
            output_reserve = (
                payload.max_tokens
                or (spec.max_tokens if spec else None)
                or settings.resident_model.max_tokens
            )
            fixed_tokens = (
                estimate_tokens(prompt)
                + estimate_tokens(system_prompt or "")
                + 16
            )
            history_reserve = min(
                settings.rolling_memory.recent_window_tokens,
                max(0, context_tokens // 4),
            )
            evidence_budget = min(
                settings.retrieval.max_evidence_tokens,
                context_tokens - output_reserve - fixed_tokens - history_reserve - 128,
            )
            if evidence_budget < 100:
                raise ContextOverflowError(
                    "the selected context has no safe room for document evidence; "
                    "reduce max_tokens or shorten the conversation"
                )
            chunks = await asyncio.to_thread(
                store.retrieve,
                _retrieval_query(payload),
                knowledge_base_id=payload.knowledge_base_id,
                attachment_ids=payload.attachment_ids,
                token_budget=evidence_budget,
            )
            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail="the selected sources contain no retrievable text",
                )
            evidence = build_evidence(
                system_prompt,
                chunks,
                token_budget=evidence_budget,
            )
            system_prompt = evidence.system_prompt
            evidence_sources = evidence.sources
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
                        if event.text or event.reasoning_text:
                            chunk = ChatCompletionChunk(
                                id=completion_id,
                                created=created,
                                model=event.stats.model if event.stats else model_name,
                                choices=[
                                    ChatCompletionChunkChoice(
                                        delta=DeltaMessage(
                                            content=event.text or None,
                                            reasoning_content=event.reasoning_text or None,
                                        )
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
                        literesident=_metadata(
                            stats, backend, evidence_sources, payload.trimmed_messages
                        ),
                    )
                    request.app.state.telemetry.record_generation(
                        request_id=request_id,
                        model=model_name,
                        backend=backend or stats.backend,
                        prompt=prompt,
                        stats=stats,
                    )
                    _record_usage(request.app.state.usage_ledger, stats)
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
        _record_usage(request.app.state.usage_ledger, result.stats)
        message: dict[str, Any] = {"role": "assistant", "content": result.text}
        if result.reasoning_text:
            message["reasoning_content"] = result.reasoning_text
        return ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=result.stats.model,
            choices=[
                ChatCompletionChoice(
                    message=message,
                    finish_reason=result.finish_reason.value,
                )
            ],
            usage=usage_from_stats(result.stats),
            literesident=_metadata(
                result.stats, result.stats.backend, evidence_sources, payload.trimmed_messages
            ),
        )

    return app
