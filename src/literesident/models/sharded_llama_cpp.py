# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Managed llama.cpp executor with native layer-shard streaming."""

import asyncio
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from literesident.config import (
    BYTES_PER_GB,
    Settings,
    ShardedLlamaCppEndpointSettings,
)
from literesident.models.base import (
    BackendError,
    BackendHTTPError,
    BackendStatus,
    BackendTimeoutError,
    GenerationRequest,
    LoadedModel,
    RemoteModel,
    StreamEvent,
    gb_from_bytes,
)
from literesident.models.http_utils import (
    ERROR_BODY_LIMIT,
    bounded_get,
    open_client,
    read_error_excerpt,
)
from literesident.models.openai_compat import OpenAiCompatBackend
from literesident.models.registry import same_model_name
from literesident.models.shard_admission import (
    ExpertMetadata,
    WindowAdmission,
    evaluate_window_admission,
    read_gguf_experts,
    stream_bytes_of,
)
from literesident.models.shard_warmup import (
    WarmupProgress,
    WarmupState,
    describe_progress,
    disabled_progress,
    shard_paths_for,
    sidecar_bytes,
    warm_shards,
)

logger = logging.getLogger(__name__)

#: The llama.cpp tuning a profile may pin, in the order the runtime stores its signature.
#: A profile that names none of these spawns exactly as it did before per-profile tuning
#: existed: the flag is omitted and llama.cpp applies its own default.
TUNING_FLAGS: tuple[tuple[str, str], ...] = (
    ("--batch-size", "batch_size"),
    ("--ubatch-size", "ubatch_size"),
    ("--threads-batch", "batch_threads"),
    ("--flash-attn", "flash_attn"),
)

#: One entry per flag in :data:`TUNING_FLAGS`, as llama.cpp was told to run it.
NativeTuning = tuple[str | int | None, ...]

#: What a server running entirely on llama.cpp's own defaults looks like.
DEFAULT_NATIVE_TUNING: NativeTuning = (None, None, None, None)

#: process, port, core artifact, context size, tuning.
NativeProcessInfo = tuple[psutil.Process, int, str, int | None, NativeTuning]


def native_tuning_flags(request: GenerationRequest) -> list[str]:
    flags: list[str] = []
    for flag, attribute in TUNING_FLAGS:
        value = getattr(request, attribute)
        if value is not None:
            flags.extend((flag, str(value)))
    return flags


def native_tuning_signature(cmdline: list[str]) -> NativeTuning:
    """Read the tuning a running server was spawned with, so a config change forces a restart.

    An absent flag means that server is running llama.cpp's default for it, which is what a
    profile that pins nothing asks for; the two therefore compare equal.
    """
    parsed: list[str | int | None] = []
    for flag, attribute in TUNING_FLAGS:
        try:
            index = cmdline.index(flag)
        except ValueError:
            parsed.append(None)
            continue
        raw = cmdline[index + 1] if index + 1 < len(cmdline) else None
        if raw is None:
            parsed.append(None)
        elif attribute == "flash_attn":
            parsed.append(raw)
        else:
            parsed.append(int(raw) if raw.isdigit() else None)
    return tuple(parsed)


def load_throughput(artifact_bytes: int, load_latency_s: float | None) -> dict[str, Any]:
    """Divide the whole artifact by the measured load time.

    A load does not necessarily read every byte - the shards are mapped, not slurped, so a page it
    never touches costs nothing here - which makes this an apparent rate rather than a device
    benchmark. It still separates the two things an operator cannot otherwise tell apart: gpt-oss
    loading at 47 MiB/s from a cold volume, and the same artifact reloading at 8,582 MiB/s once the
    page cache holds it. On 2026-12-07 that volume measured 41 MiB/s against 4,587 MiB/s on the
    machine's other drive, and no llama.cpp thread, batch, affinity or load-mode flag moved
    generation speed out of noise.
    """
    if artifact_bytes <= 0 or not load_latency_s:
        return {"artifact_bytes": artifact_bytes, "apparent_mib_per_s": None}
    mib_per_s = artifact_bytes / 2**20 / load_latency_s
    return {
        "artifact_bytes": artifact_bytes,
        "apparent_mib_per_s": round(mib_per_s, 1),
        "seconds_per_gib": round(1024.0 / mib_per_s, 2),
    }


class RuntimeShardFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    streamable: bool = False
    layer_start: int | None = Field(None, ge=0)
    layer_end: int | None = Field(None, ge=0)


class RuntimeShardManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    model: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    source_digest: str = Field(min_length=1)
    architecture: str = Field(min_length=1)
    quantization: str | None = None
    source_size_bytes: int = Field(gt=0)
    splitter_version: str = Field(min_length=1)
    splitter_commit: str = Field(min_length=1)
    split_max_layers: int = Field(1, ge=1)
    core: str = Field(min_length=1)
    files: list[RuntimeShardFile] = Field(min_length=2)
    chat_template_file: str | None = None
    chat_template_sha256: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    excluded_tensor_prefixes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_files(self) -> "RuntimeShardManifest":
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("runtime shard file paths must be unique")
        if self.files[0].path != self.core or any(
            not item.streamable for item in self.files[1:]
        ):
            raise ValueError(
                "files must start with one non-streamable core followed by stream shards"
            )
        previous_layer_end = -1
        for item in self.files:
            relative = Path(item.path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe shard path: {item.path}")
            if item.streamable:
                if (
                    item.layer_start is None
                    or item.layer_end is None
                    or item.layer_end < item.layer_start
                ):
                    raise ValueError(f"stream shard has invalid layer range: {item.path}")
                if item.layer_start <= previous_layer_end:
                    raise ValueError(
                        "stream shard layer ranges must be ordered and non-overlapping"
                    )
                if item.layer_end - item.layer_start + 1 > self.split_max_layers:
                    raise ValueError(
                        f"stream shard exceeds split_max_layers={self.split_max_layers}: "
                        f"{item.path}"
                    )
                previous_layer_end = item.layer_end
        if self.chat_template_file:
            relative = Path(self.chat_template_file)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe chat-template path: {self.chat_template_file}")
        if bool(self.chat_template_file) != bool(self.chat_template_sha256):
            raise ValueError("chat template file and hash must be provided together")
        return self


class ShardedLlamaCppBackend(OpenAiCompatBackend):
    exclusive_model_residency = True
    _STATE_FILENAME = ".native-runtime.json"

    def __init__(
        self,
        settings: Settings,
        *,
        name: str = "llama_cpp_sharded",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        executor = settings.backends.llama_cpp_sharded
        super().__init__(executor, name=name, transport=transport)
        self._settings = settings
        self._executor: ShardedLlamaCppEndpointSettings = executor
        root = settings.project_paths.root
        self._executable = (
            self._executor.executable
            if self._executor.executable.is_absolute()
            else root / self._executor.executable
        ).resolve()
        self._artifacts_root = (
            self._executor.artifacts_root
            if self._executor.artifacts_root.is_absolute()
            else root / self._executor.artifacts_root
        ).resolve()
        self._process_lock = asyncio.Lock()
        self._process: asyncio.subprocess.Process | None = None
        self._adopted: psutil.Process | None = None
        self._adopted_create_time = 0.0
        self._native_ctx_tokens: int | None = None
        self._native_tuning: NativeTuning | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._log_lines: deque[str] = deque(maxlen=80)
        self._active_manifest: RuntimeShardManifest | None = None
        self._manifest_file: Path | None = None
        self._origin: str | None = None
        self._load_latency_s: float | None = None
        self._manifest_errors: list[str] = []
        self._warmup: WarmupProgress | None = None
        self._warmup_stop = asyncio.Event()
        self._expert_cache: dict[str, ExpertMetadata] = {}

    def _expert_metadata(
        self, manifest_file: Path, manifest: RuntimeShardManifest
    ) -> ExpertMetadata:
        """Read the routed-expert count out of the core the native server is about to load.

        Cached by path, size and mtime because walking the header costs about a second on a cold
        volume while the status route is polled continuously, and keyed by mtime so a regenerated
        or migrated artifact is not answered from a stale verdict.
        """
        core = self._artifact_path(manifest_file.parent.resolve(), manifest.core)
        try:
            stat = core.stat()
            key = f"{core}|{stat.st_size}|{stat.st_mtime_ns}"
        except OSError:
            key = f"{core}|unreadable"
        cached = self._expert_cache.get(key)
        if cached is not None:
            return cached
        metadata = read_gguf_experts(core, manifest.architecture)
        if len(self._expert_cache) > 16:
            self._expert_cache.clear()
        self._expert_cache[key] = metadata
        return metadata

    async def _window_admission(
        self, manifest_file: Path, manifest: RuntimeShardManifest
    ) -> WindowAdmission:
        """Whether this window can stream this manifest, using only the artifact's numbers.

        The GGUF read goes through a worker thread: the status route calls this on every poll, and
        a second of header walking on the event loop would stall the stream it is watching.
        """
        config = self._executor.admission
        metadata = await asyncio.to_thread(self._expert_metadata, manifest_file, manifest)
        return evaluate_window_admission(
            window_bytes=self._window_bytes,
            stream_bytes=stream_bytes_of(manifest.files),
            metadata=metadata,
            free_ram_bytes=psutil.virtual_memory().available,
            reserve_bytes=round(
                self._settings.hardware.min_free_after_load_gb * BYTES_PER_GB
            ),
            enforce_moe_window=config.refuse_moe_under_window,
            check_page_residency=config.report_page_pressure,
        )

    async def _warm_after_load(self, manifest_file: Path) -> None:
        """Sequentially read the stream sidecars so the decode path finds them in RAM.

        Runs after the native server is ready, so the load time the status reports stays the load
        time, and before the first chat request is streamed, so that request waits on the pass
        rather than on 40.7 MiB/s shard fetches mid-decode. Nothing here can fail a load: the pass
        swallows its own errors, and ``_stop_process_locked`` flips the event its thread polls.
        """
        config = self._executor.warmup
        if not config.enabled:
            self._warmup = disabled_progress()
            return
        paths = shard_paths_for(manifest_file)
        self._warmup_stop.clear()

        def stop_requested() -> bool:
            # Also ends the pass when the server it warmed for has been stopped or swapped: the
            # manifest reference is cleared by _stop_process_locked.
            return self._warmup_stop.is_set() or self._manifest_file != manifest_file

        progress = WarmupProgress(chunk_bytes=config.chunk_bytes, files_total=len(paths))
        progress.bytes_total = sidecar_bytes(paths)
        self._warmup = progress
        await warm_shards(
            paths,
            chunk_bytes=config.chunk_bytes,
            manifest_file=manifest_file,
            progress=progress,
            skip_when_warm=config.skip_when_warm,
            require_free_ram=config.require_free_ram,
            should_stop=stop_requested,
        )
        if progress.state is WarmupState.FAILED:
            logger.warning(
                "shard warm-up failed, continuing with a cold page cache: %s", progress.error
            )

    @property
    def active_model_name(self) -> str | None:
        return self._active_manifest.model if self._active_manifest else None

    @property
    def _window_bytes(self) -> int:
        return self._executor.shard_window_mib * 1024 * 1024

    async def ping(self) -> BackendStatus:
        if sys.platform != "win32":
            return BackendStatus(
                reachable=False, error="native runtime sharding currently requires Windows x64"
            )
        if not self._executable.is_file():
            return BackendStatus(
                reachable=False,
                error=f"sharded llama-server executable not found: {self._executable}",
            )
        try:
            manifests, errors = self._validated_manifests()
        except BackendError as exc:
            return BackendStatus(reachable=False, error=str(exc))
        if not manifests:
            detail = "; ".join(errors) or (
                f"no runtime shard artifacts found in {self._artifacts_root}"
            )
            return BackendStatus(reachable=False, error=detail)
        commit = manifests[0][1].splitter_commit
        return BackendStatus(
            reachable=True,
            version=f"sharded-{commit[:12]}",
            error="; ".join(errors) or None,
        )

    async def list_models(self) -> list[RemoteModel]:
        models: list[RemoteModel] = []
        manifests, _ = self._validated_manifests()
        for _, manifest in manifests:
            size = sum(item.size_bytes for item in manifest.files)
            models.append(
                RemoteModel(
                    name=manifest.model,
                    size_gb=gb_from_bytes(size),
                    quantization=manifest.quantization,
                )
            )
        return sorted(models, key=lambda model: model.name)

    async def loaded_models(self) -> list[LoadedModel] | None:
        if not self._is_process_alive():
            return []
        if self._active_manifest is not None and self._load_latency_s is None:
            return None
        try:
            status = await self._native_status()
            self._require_native_status(
                status,
                self._manifest_file,
                self._active_manifest,
                self._window_bytes,
            )
        except BackendError:
            return None
        size = status.get("process_working_set_bytes") or status.get(
            "process_private_working_set_bytes"
        )
        private_size = status.get("process_private_working_set_bytes") or size
        return [
            LoadedModel(
                name=self._active_manifest.model if self._active_manifest else "",
                size_gb=gb_from_bytes(size),
                private_size_gb=gb_from_bytes(private_size),
            )
        ]

    def _launch_differs(self, request: GenerationRequest) -> bool:
        """Whether the live native server was started with something other than this profile asks.

        Context size and every tuning flag are spawn-time arguments, so a server left by an
        earlier run — or by a config the operator has since edited — cannot be reused for a
        profile it was not started for. An unreadable value stays as it is rather than
        forcing a reload of a 10+ GB model on a guess.
        """
        ctx_changed = self._native_ctx_tokens is not None and (
            self._native_ctx_tokens != request.context_tokens
        )
        if ctx_changed:
            return True
        if self._native_tuning is None:
            return False
        return self._native_tuning != native_tuning_signature(native_tuning_flags(request))

    async def preload(self, request: GenerationRequest) -> None:
        warm_manifest: Path | None = None
        async with self._process_lock:
            manifest_file, manifest = self._manifest_for(request.model)
            self._validate_files(manifest_file, manifest)
            if not self._is_process_alive():
                await self._restore_locked()
            if self._is_process_alive() and self._active_manifest == manifest:
                if self._launch_differs(request):
                    await self._stop_process_locked()
                else:
                    try:
                        status = await self._native_status()
                        self._require_native_status(
                            status,
                            manifest_file,
                            manifest,
                            self._window_bytes,
                        )
                        return
                    except BackendError:
                        await self._stop_process_locked()
            admission = await self._window_admission(manifest_file, manifest)
            if admission.refused:
                # Raised before the stop below: this is a verdict on the config being asked to
                # load, so a model that is already running and serving keeps running.
                raise BackendError(admission.refusal)
            await self._stop_process_locked()
            started = time.perf_counter()
            try:
                await self._spawn_locked(manifest_file, manifest, request)
                status = await self._wait_until_ready(manifest_file, manifest)
                self._enforce_process_memory(status)
            except (asyncio.CancelledError, Exception):
                await self._stop_process_locked()
                raise
            # Set before the warm-up pass so load_throughput keeps describing the load alone.
            self._load_latency_s = time.perf_counter() - started
            warm_manifest = manifest_file
        # Outside the lock on purpose: an unload must be able to reach _stop_process_locked to
        # cancel the pass, and the pass only reads files that belong to the server already running.
        if warm_manifest is not None:
            await self._warm_after_load(warm_manifest)

    async def restore(self) -> dict[str, Any]:
        """Adopt a native server left by a previous process, or reap a leaked one.

        A managed llama-server must outlive crashes to keep the model warm, but a
        restarted app otherwise cannot see the 10+ GB that server holds, so every
        admission fails the free-memory check. Adopted servers are validated against
        the current manifests and window, and leaked ones whose owner is gone are
        stopped so their RAM returns to the budget.
        """
        async with self._process_lock:
            if self._is_process_alive():
                return {
                    "adopted": self._adopted is not None,
                    "model": self.active_model_name,
                    "reaped": 0,
                    "error": None,
                }
            return await self._restore_locked()

    async def stream(self, request: GenerationRequest) -> AsyncIterator[StreamEvent]:
        if (
            not self._is_process_alive()
            or self._active_manifest is None
            or not same_model_name(self._active_manifest.model, request.model)
        ):
            await self.preload(request)
        endpoint = self._endpoint.model_copy(update={"base_url": f"{self._origin}/v1"})
        delegate = OpenAiCompatBackend(endpoint, name=self.name, transport=self._transport)
        async for event in delegate.stream(request):
            if event.done:
                status = await self._native_status()
                self._require_native_status(
                    status,
                    self._manifest_file,
                    self._active_manifest,
                    self._window_bytes,
                    require_mapping_activity=True,
                )
                stats = event.stats
                if stats is None:
                    raise BackendError(
                        "sharded backend completion event did not include statistics"
                    )
                working_set = status.get("process_working_set_bytes") or status.get(
                    "process_private_working_set_bytes"
                )
                peak = status.get("process_peak_working_set_bytes") or working_set
                event = event.model_copy(
                    update={
                        "stats": stats.model_copy(
                            update={
                                "load_latency_s": self._load_latency_s,
                                "backend_rss_gb": gb_from_bytes(working_set),
                                "peak_backend_rss_gb": gb_from_bytes(peak),
                            }
                        )
                    }
                )
            yield event

    async def unload_model(self, model_name: str) -> None:
        async with self._process_lock:
            if self._active_manifest is not None and same_model_name(
                self._active_manifest.model, model_name
            ):
                await self._stop_process_locked()

    async def close(self) -> None:
        async with self._process_lock:
            await self._stop_process_locked()

    async def shard_status(self) -> dict[str, Any]:
        status = self._empty_status()
        pins = self._native_tuning or DEFAULT_NATIVE_TUNING
        status.update(
            {
                "active_model": self._active_manifest.model if self._active_manifest else None,
                "manifest_file": str(self._manifest_file) if self._manifest_file else None,
                "load_latency_s": self._load_latency_s,
                "executable": str(self._executable),
                "artifacts_root": str(self._artifacts_root),
                "adopted": self._adopted is not None,
                # The tuning the live server was really spawned with. An edited profile that has
                # not taken effect yet shows up here instead of having to be inferred.
                "native_tuning": {
                    attribute: value
                    for (_, attribute), value in zip(TUNING_FLAGS, pins, strict=True)
                },
                "load_throughput": self._load_throughput(),
                "warmup": None if self._warmup is None else self._warmup.to_dict(),
                "warming": self._warmup is not None and self._warmup.is_running,
                "warmup_label": describe_progress(self._warmup),
            }
        )
        if self._active_manifest is not None and self._manifest_file is not None:
            # Recomputed per poll because the free-RAM half of the verdict is a live quantity; the
            # GGUF half is cached, so this costs a psutil read and a dict lookup once the first
            # poll has paid for the header.
            admission = await self._window_admission(self._manifest_file, self._active_manifest)
            status["admission"] = admission.to_dict()
            status["admission_state"] = admission.state
            status["admission_label"] = admission.label
        if not self._is_process_alive():
            return status
        if self._active_manifest is not None and self._load_latency_s is None:
            status["loading"] = True
            return status
        try:
            native = await self._native_status()
            self._require_native_status(
                native,
                self._manifest_file,
                self._active_manifest,
                self._window_bytes,
            )
        except BackendError as exc:
            status["error"] = str(exc)
            return status
        status.update(native)
        status["loading"] = False
        return status

    def _load_throughput(self) -> dict[str, Any]:
        if self._active_manifest is None:
            return load_throughput(0, None)
        return load_throughput(
            sum(item.size_bytes for item in self._active_manifest.files),
            self._load_latency_s,
        )

    def _load_manifests(self) -> list[tuple[Path, RuntimeShardManifest]]:
        if not self._artifacts_root.is_dir():
            self._manifest_errors = []
            return []
        manifests: list[tuple[Path, RuntimeShardManifest]] = []
        errors: list[str] = []
        for path in sorted(self._artifacts_root.glob("*/manifest.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                manifest = RuntimeShardManifest.model_validate(raw)
            except (OSError, ValueError, ValidationError) as exc:
                errors.append(f"invalid runtime shard manifest {path}: {exc}")
                continue
            manifests.append((path, manifest))
        self._manifest_errors = errors
        return manifests

    def _validated_manifests(
        self,
    ) -> tuple[list[tuple[Path, RuntimeShardManifest]], list[str]]:
        manifests = self._load_manifests()
        valid: list[tuple[Path, RuntimeShardManifest]] = []
        errors = list(self._manifest_errors)
        for manifest_file, manifest in manifests:
            try:
                self._validate_files(manifest_file, manifest)
            except BackendError as exc:
                errors.append(str(exc))
                continue
            valid.append((manifest_file, manifest))
        return valid, errors

    def _manifest_for(self, model_name: str) -> tuple[Path, RuntimeShardManifest]:
        for path, manifest in self._load_manifests():
            names = [manifest.model, *manifest.aliases]
            if any(same_model_name(name, model_name) for name in names):
                return path, manifest
        raise BackendError(f"no runtime shard artifact is registered for model {model_name!r}")

    def _validate_files(self, manifest_file: Path, manifest: RuntimeShardManifest) -> None:
        root = manifest_file.parent.resolve()
        paths = [self._artifact_path(root, item.path) for item in manifest.files]
        window_bytes = self._executor.shard_window_mib * 1024 * 1024
        for item, path in zip(manifest.files, paths, strict=False):
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise BackendError(f"runtime shard artifact is missing: {path}") from exc
            if size != item.size_bytes:
                raise BackendError(
                    f"runtime shard artifact size mismatch for {path}: "
                    f"expected {item.size_bytes}, found {size}"
                )
            if item.streamable and size % (64 * 1024):
                raise BackendError(
                    f"stream shard {path} is not padded to the Windows mapping granularity"
                )
            if item.streamable and size > window_bytes:
                raise BackendError(
                    f"stream shard {path} exceeds the {self._executor.shard_window_mib} MiB "
                    "runtime window"
                )
        if manifest.chat_template_file:
            template = self._artifact_path(root, manifest.chat_template_file)
            if not template.is_file():
                raise BackendError(f"runtime chat template is missing: {template}")
            digest = hashlib.sha256(template.read_bytes()).hexdigest()
            if digest != manifest.chat_template_sha256:
                raise BackendError(f"runtime chat template hash mismatch: {template}")

    @staticmethod
    def _artifact_path(root: Path, relative: str) -> Path:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise BackendError(f"runtime shard path escapes its artifact directory: {relative}")
        return path

    def _is_process_alive(self) -> bool:
        if self._process is not None and self._process.returncode is None:
            return True
        adopted = self._adopted
        if adopted is None:
            return False
        if not self._process_running(adopted):
            return False
        created = self._create_time(adopted)
        return created is not None and abs(created - self._adopted_create_time) < 1.0

    async def _restore_locked(self) -> dict[str, Any]:
        try:
            manifests, errors = self._validated_manifests()
        except BackendError as exc:
            return {"adopted": False, "model": None, "reaped": 0, "error": str(exc)}
        by_core = {
            os.path.normcase(
                str((manifest_file.parent.resolve() / manifest.core).resolve())
            ): (manifest_file, manifest)
            for manifest_file, manifest in manifests
        }
        adopted_model: str | None = None
        reaped = 0
        for process, port, core, ctx, tuning in self._managed_processes():
            if self._owner_alive(process):
                logger.warning(
                    "leaving native llama-server pid %s alone: its owner is still running",
                    process.pid,
                )
                continue
            entry = by_core.get(os.path.normcase(str(Path(core).resolve())))
            if entry is None:
                if await self._terminate_process(process):
                    reaped += 1
                continue
            origin = f"http://127.0.0.1:{port}"
            try:
                status = await self._native_status_at(
                    origin,
                    read_timeout=max(1.0, self._executor.poll_interval_seconds * 10),
                )
                self._require_native_status(status, entry[0], entry[1], self._window_bytes)
            except BackendError:
                if await self._terminate_process(process):
                    reaped += 1
                continue
            if self._adopted is not None:
                if await self._terminate_process(process):
                    reaped += 1
                continue
            self._adopt(process, origin, port, ctx, tuning, entry[0], entry[1])
            adopted_model = entry[1].model
            logger.info(
                "adopted native llama-server pid %s on port %s for %s",
                process.pid,
                port,
                entry[1].model,
            )
        if self._adopted is None:
            self._clear_state()
        elif errors:
            logger.warning("runtime shard validation notes: %s", "; ".join(errors))
        return {
            "adopted": self._adopted is not None,
            "model": adopted_model,
            "reaped": reaped,
            "error": None,
        }

    def _managed_processes(self) -> list[NativeProcessInfo]:
        processes: list[psutil.Process] = []
        try:
            processes.extend(
                psutil.process_iter(["pid", "exe", "cmdline", "ppid", "create_time"])
            )
        except psutil.Error:
            pass
        state_pid = self._state_pid()
        if state_pid is not None:
            try:
                processes.append(psutil.Process(state_pid))
            except psutil.Error:
                self._clear_state()
        found: list[NativeProcessInfo] = []
        seen: set[int] = set()
        for process in processes:
            describe = self._describe_native_process(process)
            if describe is None or process.pid in seen:
                continue
            if process.pid == os.getpid():
                continue
            seen.add(process.pid)
            found.append(describe)
        return found

    def _describe_native_process(self, process: psutil.Process) -> NativeProcessInfo | None:
        try:
            info = getattr(process, "info", None)
            exe = (info or {}).get("exe") or process.exe()
            cmdline = (info or {}).get("cmdline") or process.cmdline()
        except psutil.Error:
            return None
        if not exe or os.path.normcase(str(Path(exe))) != os.path.normcase(
            str(self._executable)
        ):
            return None
        parsed = self._parse_native_command([str(item) for item in cmdline])
        if parsed is None:
            return None
        port, core, ctx, tuning = parsed
        try:
            core_path = Path(core).resolve()
        except (OSError, RuntimeError):
            return None
        if not core_path.is_relative_to(self._artifacts_root):
            return None
        return process, port, str(core_path), ctx, tuning

    @staticmethod
    def _parse_native_command(
        cmdline: list[str],
    ) -> tuple[int, str, int | None, NativeTuning] | None:
        def value(flag: str) -> str | None:
            try:
                index = cmdline.index(flag)
            except ValueError:
                return None
            return cmdline[index + 1] if index + 1 < len(cmdline) else None

        if value("--host") != "127.0.0.1":
            return None
        core = value("--model")
        port_text = value("--port")
        if not core or not port_text:
            return None
        try:
            port = int(port_text)
        except ValueError:
            return None
        if not 0 < port < 65536:
            return None
        ctx_text = value("--ctx-size")
        ctx = int(ctx_text) if ctx_text and ctx_text.isdigit() else None
        return port, core, ctx, native_tuning_signature(cmdline)

    @staticmethod
    def _owner_alive(process: psutil.Process) -> bool:
        try:
            parent_pid = process.ppid()
        except psutil.Error:
            return False
        if parent_pid <= 0 or parent_pid == os.getpid():
            return False
        try:
            return psutil.Process(parent_pid).is_running()
        except psutil.Error:
            return False

    def _adopt(
        self,
        process: psutil.Process,
        origin: str,
        port: int,
        ctx: int | None,
        tuning: NativeTuning,
        manifest_file: Path,
        manifest: RuntimeShardManifest,
    ) -> None:
        created = self._create_time(process) or 0.0
        self._process = None
        self._adopted = process
        self._adopted_create_time = created
        self._native_ctx_tokens = ctx
        self._native_tuning = tuning
        self._active_manifest = manifest
        self._manifest_file = manifest_file
        self._origin = origin
        self._load_latency_s = 0.0
        core = (manifest_file.parent.resolve() / manifest.core).resolve()
        self._write_state(
            pid=process.pid,
            create_time=created,
            port=port,
            core=str(core),
            ctx=ctx,
        )

    async def _terminate_process(self, process: psutil.Process) -> bool:
        # This ends a process the service did not start in this run, so the reason has to be
        # readable after the fact rather than inferred from a disappeared server.
        logger.warning(
            "terminating orphaned llama-server pid %s: %s",
            process.pid,
            self._describe(process),
        )
        try:
            process.terminate()
        except (psutil.Error, AttributeError):
            return False
        deadline = time.monotonic() + self._executor.shutdown_timeout_seconds
        while time.monotonic() < deadline:
            if not self._process_running(process):
                return True
            await asyncio.sleep(self._executor.poll_interval_seconds)
        with suppress(psutil.Error, AttributeError):
            process.kill()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if not self._process_running(process):
                return True
            await asyncio.sleep(self._executor.poll_interval_seconds)
        return not self._process_running(process)

    def _child_env_blocklist(self) -> list[str]:
        """Environment names the managed llama-server must not inherit."""
        names = [
            str(status["api_key_env"]) for status in self._settings.provider_status().values()
        ]
        for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "FTP_PROXY"):
            names.extend((proxy, proxy.lower()))
        return names

    @staticmethod
    def _describe(process: psutil.Process) -> str:
        """Best-effort command line, for the log line that justifies a terminate()."""
        try:
            return " ".join(process.cmdline())[:400] or "(unreadable command line)"
        except (psutil.Error, AttributeError):
            return "(unreadable command line)"

    @staticmethod
    def _process_running(process: psutil.Process) -> bool:
        try:
            return process.is_running()
        except psutil.Error:
            return False

    @staticmethod
    def _create_time(process: psutil.Process) -> float | None:
        try:
            return process.create_time()
        except (psutil.Error, AttributeError):
            return None

    @property
    def _state_path(self) -> Path:
        return self._artifacts_root / self._STATE_FILENAME

    def _read_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def _state_pid(self) -> int | None:
        data = self._read_state()
        pid = (data or {}).get("pid")
        return pid if isinstance(pid, int) and pid > 0 else None

    def _write_state(
        self,
        *,
        pid: int,
        create_time: float,
        port: int,
        core: str,
        ctx: int | None,
    ) -> None:
        payload = {
            "pid": pid,
            "create_time": create_time,
            "port": port,
            "core": core,
            "ctx_size": ctx,
            "window_mib": self._executor.shard_window_mib,
            "owner_pid": os.getpid(),
        }
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, self._state_path)
        except OSError as exc:
            logger.warning("cannot record the native runtime state: %s", exc)

    def _clear_state(self) -> None:
        data = self._read_state() or {}
        owner_pid = data.get("owner_pid")
        if isinstance(owner_pid, int) and owner_pid != os.getpid():
            try:
                if psutil.Process(owner_pid).is_running():
                    return
            except psutil.Error:
                pass
        with suppress(OSError):
            self._state_path.unlink()

    async def _spawn_locked(
        self,
        manifest_file: Path,
        manifest: RuntimeShardManifest,
        request: GenerationRequest,
    ) -> None:
        port = self._free_loopback_port()
        origin = f"http://127.0.0.1:{port}"
        core = self._artifact_path(manifest_file.parent.resolve(), manifest.core)
        command = [
            str(self._executable),
            "--model",
            str(core),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(request.context_tokens),
            "--threads",
            str(request.num_thread or self._settings.hardware.cpu_threads),
            "--n-gpu-layers",
            "0",
            "--parallel",
            "1",
            "--no-warmup",
            *native_tuning_flags(request),
        ]
        if manifest.chat_template_file:
            template = self._artifact_path(
                manifest_file.parent.resolve(), manifest.chat_template_file
            )
            command.extend(["--chat-template-file", str(template)])
        env = os.environ.copy()
        # llama.cpp never needs a vendor key, and a proxy inherited from this process would
        # apply to a server that only ever speaks to 127.0.0.1.
        for name in self._child_env_blocklist():
            env.pop(name, None)
        env["LLAMA_LITERESIDENT_SHARDING"] = "1"
        env["LLAMA_LITERESIDENT_SHARD_WINDOW_MIB"] = str(self._executor.shard_window_mib)
        self._log_lines.clear()
        self._process = await asyncio.create_subprocess_exec(
            *command,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._adopted = None
        self._adopted_create_time = 0.0
        self._native_ctx_tokens = request.context_tokens
        # Read back from the command itself so a server this run spawned and a server it adopted
        # are compared by the same rule.
        self._native_tuning = native_tuning_signature([str(item) for item in command])
        self._active_manifest = manifest
        self._manifest_file = manifest_file
        self._origin = origin
        self._load_latency_s = None
        created = self._create_time(self._process) or 0.0
        self._write_state(
            pid=self._process.pid,
            create_time=created,
            port=port,
            core=str(core),
            ctx=request.context_tokens,
        )
        self._log_task = asyncio.create_task(self._drain_logs(self._process.stdout))

    async def _drain_logs(self, stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        while line := await stream.readline():
            self._log_lines.append(line.decode("utf-8", errors="replace").rstrip())

    @staticmethod
    def _free_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    async def _wait_until_ready(
        self, manifest_file: Path, manifest: RuntimeShardManifest
    ) -> dict[str, Any]:
        endpoint = self._endpoint.model_copy(update={"base_url": self._origin or ""})
        deadline = time.monotonic() + self._executor.startup_timeout_seconds
        last_error = "server did not become ready"
        async with open_client(
            endpoint,
            read_timeout=max(1.0, self._executor.poll_interval_seconds * 2),
            transport=self._transport,
        ) as client:
            while time.monotonic() < deadline:
                process = self._process
                if process is None or process.returncode is not None:
                    raise BackendError(
                        f"sharded llama-server exited during startup: {self._log_tail()}"
                    )
                try:
                    response = await bounded_get(client, "/health", limit=ERROR_BODY_LIMIT)
                    if response.status_code == 200:
                        status = await self._native_status()
                        self._require_native_status(
                            status,
                            manifest_file,
                            manifest,
                            self._window_bytes,
                        )
                        return status
                    last_error = f"GET /health returned HTTP {response.status_code}"
                except httpx.HTTPError as exc:
                    last_error = str(exc)
                await asyncio.sleep(self._executor.poll_interval_seconds)
        raise BackendTimeoutError(
            f"sharded llama-server did not become ready within "
            f"{self._executor.startup_timeout_seconds:g}s: {last_error}; {self._log_tail()}"
        )

    async def _native_status(self) -> dict[str, Any]:
        if self._origin is None:
            raise BackendError("the sharded llama-server process has no loopback address")
        return await self._native_status_at(self._origin)

    async def _native_status_at(
        self, origin: str, *, read_timeout: float | None = None
    ) -> dict[str, Any]:
        endpoint = self._endpoint.model_copy(update={"base_url": origin})
        try:
            async with open_client(
                endpoint,
                read_timeout=read_timeout or self._executor.timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await bounded_get(client, "/shards/status")
        except httpx.HTTPError as exc:
            raise BackendError(f"cannot read native shard status: {exc}") from exc
        if response.status_code != 200:
            raise BackendHTTPError(response.status_code, await read_error_excerpt(response))
        try:
            status = response.json()
        except ValueError as exc:
            raise BackendError("native shard status is not valid JSON") from exc
        if not isinstance(status, dict):
            raise BackendError("native shard status is not a JSON object")
        return status

    @staticmethod
    def _require_native_status(
        status: dict[str, Any],
        manifest_file: Path | None = None,
        manifest: RuntimeShardManifest | None = None,
        window_bytes: int | None = None,
        *,
        require_mapping_activity: bool = False,
    ) -> None:
        capability = "windows-native-layer-stream-v1"
        if status.get("capability") != capability:
            raise BackendError(
                f"unsupported native shard capability: {status.get('capability')!r}; "
                f"expected {capability!r}"
            )
        if not status.get("runtime_attached") or not status.get("stream_shards"):
            raise BackendError("native runtime sharding is not attached to the loaded model")
        if status.get("failures") != 0:
            raise BackendError(f"native shard mapping failures: {status.get('failures')}")
        if manifest is not None and manifest_file is not None:
            expected = str(
                (manifest_file.parent.resolve() / manifest.core).resolve()
            ).casefold()
            actual = str(status.get("model_path") or "").casefold()
            if actual != expected:
                raise BackendError(
                    f"native model identity mismatch: expected {expected!r}, got {actual!r}"
                )
            expected_shards = len(manifest.files) - 1
            if status.get("stream_shards") != expected_shards:
                raise BackendError(
                    f"native stream shard mismatch: expected {expected_shards}, "
                    f"got {status.get('stream_shards')}"
                )
            expected_stream_bytes = sum(
                item.size_bytes for item in manifest.files if item.streamable
            )
            if status.get("stream_bytes") != expected_stream_bytes:
                raise BackendError(
                    f"native stream byte mismatch: expected {expected_stream_bytes}, "
                    f"got {status.get('stream_bytes')}"
                )
        if window_bytes is not None:
            if status.get("window_bytes") != window_bytes:
                raise BackendError(
                    f"native mmap window mismatch: expected {window_bytes}, "
                    f"got {status.get('window_bytes')}"
                )
            mapped_bytes = status.get("mapped_bytes") or 0
            peak_mapped_bytes = status.get("peak_mapped_bytes") or 0
            if mapped_bytes > window_bytes or peak_mapped_bytes > window_bytes:
                raise BackendError(
                    f"native mmap window exceeded: mapped {mapped_bytes}, "
                    f"peak {peak_mapped_bytes}, limit {window_bytes}"
                )
            if require_mapping_activity and (
                (status.get("maps") or 0) <= 0 or peak_mapped_bytes <= 0
            ):
                raise BackendError("native shard mapping was not exercised during generation")

    def _enforce_process_memory(self, status: dict[str, Any]) -> None:
        memory = psutil.virtual_memory()
        available_gb = memory.available / BYTES_PER_GB
        minimum_free = self._settings.hardware.min_free_after_load_gb
        if available_gb < minimum_free:
            raise BackendError(
                f"sharded model load left only {available_gb:.2f} GB available; "
                f"{minimum_free:.2f} GB is required"
            )
        peak = status.get("process_peak_working_set_bytes") or 0
        if peak > self._settings.hardware.model_budget_gb * BYTES_PER_GB:
            raise BackendError(
                f"sharded model peak working set {peak / BYTES_PER_GB:.2f} GB exceeds "
                f"the {self._settings.hardware.model_budget_gb:.2f} GB model budget"
            )

    async def _stop_process_locked(self) -> None:
        # A warming thread checks this before every chunk, so stopping the server also stops the
        # pass that is reading for it instead of waiting out a multi-minute read.
        self._warmup_stop.set()
        process = self._process
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(
                    process.wait(), timeout=self._executor.shutdown_timeout_seconds
                )
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
        adopted = self._adopted
        if adopted is not None:
            await self._terminate_process(adopted)
        if self._log_task is not None:
            self._log_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._log_task
            self._log_task = None
        self._process = None
        self._adopted = None
        self._adopted_create_time = 0.0
        self._native_ctx_tokens = None
        self._native_tuning = None
        self._active_manifest = None
        self._manifest_file = None
        self._origin = None
        self._load_latency_s = None
        self._warmup = None
        self._clear_state()

    def _log_tail(self) -> str:
        return "\n".join(list(self._log_lines)[-20:])[-4000:]

    @staticmethod
    def _empty_status() -> dict[str, Any]:
        return {
            "runtime_attached": False,
            "loading": False,
            "capability": None,
            "admission": None,
            "admission_state": None,
            "admission_label": "",
            "model_path": "",
            "stream_shards": 0,
            "stream_bytes": 0,
            "mapped_shards": 0,
            "mapped_bytes": 0,
            "peak_mapped_bytes": 0,
            "window_bytes": 0,
            "process_working_set_bytes": 0,
            "process_peak_working_set_bytes": 0,
            "process_private_working_set_bytes": 0,
            "hits": 0,
            "misses": 0,
            "maps": 0,
            "unmaps": 0,
            "evictions": 0,
            "failures": 0,
        }
