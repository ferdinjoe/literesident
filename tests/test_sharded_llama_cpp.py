# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import hashlib
import json
import shutil
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from literesident.config import BYTES_PER_GB
from literesident.models.base import BackendError, BackendHTTPError, GenerationRequest
from literesident.models.sharded_llama_cpp import (
    DEFAULT_NATIVE_TUNING,
    RuntimeShardManifest,
    ShardedLlamaCppBackend,
    load_throughput,
    native_tuning_flags,
    native_tuning_signature,
)


class FakeProcess:
    def __init__(self) -> None:
        self.pid = 4321
        self.returncode: int | None = None
        self.stdout: Any = None
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        self.killed = True
        self.returncode = 0

    async def wait(self) -> int:
        self.returncode = 0
        return 0


class FakeManagedProcess:
    """A native server left behind by an earlier app process."""

    def __init__(self, *, pid: int = 8765, ppid: int = 999_999) -> None:
        self.pid = pid
        self._ppid = ppid
        self._create_time = 100.0
        self.terminated = False
        self.killed = False

    def ppid(self) -> int:
        return self._ppid

    def create_time(self) -> float:
        return self._create_time

    def is_running(self) -> bool:
        return not (self.terminated or self.killed)

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


def collect(stream):
    async def run():
        return [event async for event in stream]

    return asyncio.run(run())


def request() -> GenerationRequest:
    return GenerationRequest(
        model="test-model",
        prompt="Hello",
        max_tokens=8,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        num_gpu=0,
        num_thread=8,
        thinking=False,
    )


def manifest_data() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "model": "test-model",
        "aliases": ["test-alias"],
        "source_digest": "sha256:" + "a" * 64,
        "architecture": "llama",
        "quantization": "Q4_K_M",
        "source_size_bytes": 128 * 1024,
        "splitter_version": "llama-gguf-split test commit 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "splitter_commit": "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d",
        "core": "model.gguf-00001-of-00003.gguf",
        "files": [
            {
                "path": "model.gguf-00001-of-00003.gguf",
                "size_bytes": 64 * 1024,
                "sha256": "a" * 64,
                "streamable": False,
            },
            {
                "path": "model.gguf-00002-of-00003.gguf",
                "size_bytes": 64 * 1024,
                "sha256": "b" * 64,
                "streamable": True,
                "layer_start": 0,
                "layer_end": 0,
            },
            {
                "path": "model.gguf-00003-of-00003.gguf",
                "size_bytes": 64 * 1024,
                "sha256": "c" * 64,
                "streamable": True,
                "layer_start": 1,
                "layer_end": 1,
            },
        ],
        "chat_template_file": "chat-template.jinja",
        "chat_template_sha256": "d" * 64,
    }


def write_artifacts(tmp_path, settings) -> tuple[ShardedLlamaCppBackend, Any, Any]:
    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"")
    artifacts_root = tmp_path / "runtime-shards"
    model_dir = artifacts_root / "test-model"
    model_dir.mkdir(parents=True)
    data = manifest_data()
    for item in data["files"]:
        payload = item["path"].encode("utf-8")
        (model_dir / item["path"]).write_bytes(payload.ljust(item["size_bytes"], b"\0"))
        item["sha256"] = hashlib.sha256((model_dir / item["path"]).read_bytes()).hexdigest()
    (model_dir / "chat-template.jinja").write_text("{{ messages }}", encoding="utf-8")
    data["chat_template_sha256"] = hashlib.sha256(
        (model_dir / "chat-template.jinja").read_bytes()
    ).hexdigest()
    manifest_file = model_dir / "manifest.json"
    manifest_file.write_text(json.dumps(data), encoding="utf-8")
    settings.backends.llama_cpp_sharded.executable = executable
    settings.backends.llama_cpp_sharded.artifacts_root = artifacts_root
    settings.hardware.min_free_after_load_gb = 0
    backend = ShardedLlamaCppBackend(settings)
    return backend, manifest_file, RuntimeShardManifest.model_validate(data)


def native_status(manifest_file, manifest, **updates) -> dict[str, Any]:
    status = {
        "capability": "windows-native-layer-stream-v1",
        "runtime_attached": True,
        "stream_shards": len(manifest.files) - 1,
        "stream_bytes": sum(
            item.size_bytes for item in manifest.files if item.streamable
        ),
        "window_bytes": 512 * 1024 * 1024,
        "mapped_bytes": 0,
        "peak_mapped_bytes": 0,
        "maps": 0,
        "unmaps": 0,
        "failures": 0,
        "model_path": str((manifest_file.parent / manifest.core).resolve()),
    }
    status.update(updates)
    return status


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 2, "schema_version"),
        ("core", "model.gguf-00002-of-00003.gguf", "core"),
        ("chat_template_file", "../escape.jinja", "unsafe chat-template path"),
        ("chat_template_sha256", "not-a-hash", "chat_template_sha256"),
    ],
)
def test_runtime_manifest_rejects_unsupported_or_unsafe_fields(field, value, message):
    data = manifest_data()
    data[field] = value
    with pytest.raises(ValidationError, match=message):
        RuntimeShardManifest.model_validate(data)


def test_runtime_manifest_records_and_bounds_layer_grouping():
    data = manifest_data()
    data["split_max_layers"] = 2
    data["files"][1]["layer_end"] = 1
    data["files"][2]["layer_start"] = 2
    data["files"][2]["layer_end"] = 3
    manifest = RuntimeShardManifest.model_validate(data)
    assert manifest.split_max_layers == 2

    data["files"][2]["layer_end"] = 4
    with pytest.raises(ValidationError, match="exceeds split_max_layers=2"):
        RuntimeShardManifest.model_validate(data)


def test_runtime_manifest_requires_template_hash_when_template_is_present():
    data = manifest_data()
    data["chat_template_sha256"] = None
    with pytest.raises(ValidationError, match="file and hash must be provided together"):
        RuntimeShardManifest.model_validate(data)


def test_runtime_manifest_rejects_duplicate_and_unordered_shards():
    duplicate = manifest_data()
    duplicate["files"][2]["path"] = duplicate["files"][1]["path"]
    with pytest.raises(ValidationError, match="unique"):
        RuntimeShardManifest.model_validate(duplicate)

    unordered = manifest_data()
    unordered["files"][2]["layer_start"] = 0
    with pytest.raises(ValidationError, match="ordered and non-overlapping"):
        RuntimeShardManifest.model_validate(unordered)


def test_runtime_manifest_rejects_unsafe_shard_path():
    data = manifest_data()
    data["files"][1]["path"] = "../outside.gguf"
    with pytest.raises(ValidationError, match="unsafe shard path"):
        RuntimeShardManifest.model_validate(data)


def test_sharded_ping_and_inventory_validate_real_artifacts(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("literesident.models.sharded_llama_cpp.sys.platform", "win32")
    backend, _, _ = write_artifacts(tmp_path, settings)

    async def run():
        return await backend.ping(), await backend.list_models()

    status, models = asyncio.run(run())
    assert status.reachable
    assert status.version.startswith("sharded-")
    assert models[0].name == "test-model"
    assert models[0].size_gb == pytest.approx(192 * 1024 / BYTES_PER_GB)


def test_sharded_ping_fails_closed_for_missing_or_misaligned_artifacts(
    settings, tmp_path, monkeypatch
):
    monkeypatch.setattr("literesident.models.sharded_llama_cpp.sys.platform", "win32")
    backend, manifest_file, _ = write_artifacts(tmp_path, settings)
    stream = manifest_file.parent / "model.gguf-00002-of-00003.gguf"
    stream.write_bytes(stream.read_bytes() + b"x")
    status = asyncio.run(backend.ping())
    assert not status.reachable
    assert "size mismatch" in status.error


def test_sharded_ping_rejects_modified_chat_template(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("literesident.models.sharded_llama_cpp.sys.platform", "win32")
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    template = manifest_file.parent / manifest.chat_template_file
    template.write_bytes(template.read_bytes() + b"\n")

    status = asyncio.run(backend.ping())
    assert not status.reachable
    assert "chat template hash mismatch" in status.error


def test_invalid_artifact_does_not_hide_other_models(settings, tmp_path, monkeypatch):
    monkeypatch.setattr("literesident.models.sharded_llama_cpp.sys.platform", "win32")
    backend, manifest_file, _ = write_artifacts(tmp_path, settings)
    shutil.copytree(manifest_file.parent, backend._artifacts_root / "a-valid-copy")
    stream = manifest_file.parent / "model.gguf-00002-of-00003.gguf"
    stream.write_bytes(stream.read_bytes() + b"x")

    status = asyncio.run(backend.ping())
    models = asyncio.run(backend.list_models())
    selected_file, selected_manifest = backend._manifest_for("test-model")
    backend._validate_files(selected_file, selected_manifest)

    assert status.reachable
    assert "size mismatch" in status.error
    assert [model.name for model in models] == ["test-model"]
    assert selected_file.parent.name == "a-valid-copy"


def test_sharded_ping_rejects_stream_shard_larger_than_window(
    settings, tmp_path, monkeypatch
):
    monkeypatch.setattr("literesident.models.sharded_llama_cpp.sys.platform", "win32")
    backend, manifest_file, _ = write_artifacts(tmp_path, settings)
    settings.backends.llama_cpp_sharded.shard_window_mib = 1
    stream = manifest_file.parent / "model.gguf-00002-of-00003.gguf"
    stream.write_bytes(stream.read_bytes().ljust(2 * 1024 * 1024, b"\0"))
    data = manifest_data()
    data["files"][1]["size_bytes"] = 2 * 1024 * 1024
    manifest_file.write_text(json.dumps(data), encoding="utf-8")

    status = asyncio.run(backend.ping())
    assert not status.reachable
    assert "exceeds the 1 MiB runtime window" in status.error


def test_sharded_preload_spawns_cpu_process_with_native_environment(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeProcess()
    captured: dict[str, Any] = {}

    async def spawn(*command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return process

    async def ready(*args):
        return native_status(manifest_file, manifest, window_bytes=backend._window_bytes)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8123)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)

    async def run():
        await backend.preload(request())
        await backend.close()

    asyncio.run(run())
    command = captured["command"]
    assert command[command.index("--model") + 1] == str(
        (manifest_file.parent / manifest.core).resolve()
    )
    assert command[command.index("--ctx-size") + 1] == "4096"
    assert command[command.index("--threads") + 1] == "8"
    assert command[command.index("--n-gpu-layers") + 1] == "0"
    assert command[command.index("--parallel") + 1] == "1"
    assert "--no-warmup" in command
    assert "--chat-template-file" in command
    assert captured["env"]["LLAMA_LITERESIDENT_SHARDING"] == "1"
    assert captured["env"]["LLAMA_LITERESIDENT_SHARD_WINDOW_MIB"] == str(
        settings.backends.llama_cpp_sharded.shard_window_mib
    )
    assert process.terminated


def test_native_status_requires_supported_capability():
    status = {
        "capability": "windows-native-layer-stream-v0",
        "runtime_attached": True,
        "stream_shards": 2,
        "failures": 0,
    }
    with pytest.raises(BackendError, match="unsupported native shard capability"):
        ShardedLlamaCppBackend._require_native_status(status)


def test_empty_native_status_does_not_claim_an_attached_runtime():
    status = ShardedLlamaCppBackend._empty_status()
    assert status["runtime_attached"] is False
    assert status["loading"] is False
    assert status["capability"] is None


def test_shard_status_reports_loading_without_querying_native_server(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file

    async def unexpected_status_request():
        raise AssertionError("native status was queried while the model was loading")

    monkeypatch.setattr(backend, "_native_status", unexpected_status_request)
    status = asyncio.run(backend.shard_status())

    assert status["loading"] is True
    assert status["runtime_attached"] is False
    assert status["active_model"] == "test-model"
    assert "error" not in status
    assert asyncio.run(backend.loaded_models()) is None


def test_shard_status_keeps_post_ready_http_503_as_an_error(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._load_latency_s = 1.0

    async def unavailable():
        raise BackendHTTPError(503, '{"error":{"message":"Loading model","code":503}}')

    monkeypatch.setattr(backend, "_native_status", unavailable)
    status = asyncio.run(backend.shard_status())

    assert status["loading"] is False
    assert status["runtime_attached"] is False
    assert "HTTP 503" in status["error"]


def test_shard_status_reports_ready_native_statistics(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._load_latency_s = 1.0
    backend._native_tuning = (4096, 1024, 8, "on")

    async def ready_status():
        return native_status(manifest_file, manifest, window_bytes=backend._window_bytes)

    monkeypatch.setattr(backend, "_native_status", ready_status)
    status = asyncio.run(backend.shard_status())

    assert status["loading"] is False
    assert status["runtime_attached"] is True
    assert status["stream_shards"] == 2
    # the diagnostics page shows what the child was told, not what the config asks for
    assert status["native_tuning"] == {
        "batch_size": 4096,
        "ubatch_size": 1024,
        "batch_threads": 8,
        "flash_attn": "on",
    }
    # 3 x 64 KiB of shards loaded in 1.0 s
    assert status["load_throughput"] == {
        "artifact_bytes": 192 * 1024,
        "apparent_mib_per_s": 0.2,
        "seconds_per_gib": 5461.33,
    }
    assert "error" not in status


def test_load_throughput_divides_the_whole_artifact_by_the_measured_load():
    assert load_throughput(13 * 2**30, 2.0) == {
        "artifact_bytes": 13 * 2**30,
        "apparent_mib_per_s": 6656.0,
        "seconds_per_gib": 0.15,
    }


def test_load_throughput_stays_null_until_a_load_has_been_measured():
    for artifact_bytes, latency in ((0, 5.0), (2**30, None), (2**30, 0.0)):
        assert load_throughput(artifact_bytes, latency) == {
            "artifact_bytes": artifact_bytes,
            "apparent_mib_per_s": None,
        }


def test_shard_status_reports_no_artifact_before_a_profile_is_active(settings, tmp_path):
    backend, _, _ = write_artifacts(tmp_path, settings)

    status = asyncio.run(backend.shard_status())

    assert status["load_throughput"]["apparent_mib_per_s"] is None
    assert status["load_throughput"]["artifact_bytes"] == 0


def test_shard_status_surfaces_invalid_ready_native_statistics(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._load_latency_s = 1.0

    async def invalid_status():
        return native_status(manifest_file, manifest, failures=1)

    monkeypatch.setattr(backend, "_native_status", invalid_status)
    status = asyncio.run(backend.shard_status())

    assert status["loading"] is False
    assert status["runtime_attached"] is False
    assert "mapping failures: 1" in status["error"]


def test_native_status_requires_matching_model_identity(settings, tmp_path):
    _, manifest_file, manifest = write_artifacts(tmp_path, settings)
    status = native_status(
        manifest_file,
        manifest,
        model_path="D:\\wrong-model.gguf",
    )
    with pytest.raises(BackendError, match="identity mismatch"):
        ShardedLlamaCppBackend._require_native_status(status, manifest_file, manifest)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"stream_shards": 1}, "stream shard mismatch"),
        ({"stream_bytes": 1}, "stream byte mismatch"),
        ({"window_bytes": 1}, "mmap window mismatch"),
        ({"mapped_bytes": 512 * 1024 * 1024 + 1}, "mmap window exceeded"),
        (
            {"peak_mapped_bytes": 512 * 1024 * 1024 + 1},
            "mmap window exceeded",
        ),
    ],
)
def test_native_status_requires_exact_manifest_and_window(
    settings, tmp_path, updates, message
):
    _, manifest_file, manifest = write_artifacts(tmp_path, settings)
    status = native_status(manifest_file, manifest, **updates)
    with pytest.raises(BackendError, match=message):
        ShardedLlamaCppBackend._require_native_status(
            status,
            manifest_file,
            manifest,
            512 * 1024 * 1024,
        )


def test_native_status_requires_mapping_activity_after_generation(settings, tmp_path):
    _, manifest_file, manifest = write_artifacts(tmp_path, settings)
    status = native_status(manifest_file, manifest)
    with pytest.raises(BackendError, match="mapping was not exercised"):
        ShardedLlamaCppBackend._require_native_status(
            status,
            manifest_file,
            manifest,
            512 * 1024 * 1024,
            require_mapping_activity=True,
        )


def test_loaded_model_inventory_fails_closed_when_native_status_fails(
    settings, tmp_path, monkeypatch
):
    backend, _, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest

    async def unavailable():
        raise BackendError("status unavailable")

    monkeypatch.setattr(backend, "_native_status", unavailable)
    assert asyncio.run(backend.loaded_models()) is None


def test_sharded_stream_forwards_top_k_and_preserves_native_memory_stats(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://sharded.test"
    backend._load_latency_s = 1.25
    seen: dict[str, Any] = {}
    chunks = [
        {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 5, "completion_tokens": 1}},
    ]
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"

    def handler(http_request: httpx.Request) -> httpx.Response:
        if http_request.url.path == "/shards/status":
            return httpx.Response(
                200,
                json=native_status(
                    manifest_file,
                    manifest,
                    window_bytes=backend._window_bytes,
                    maps=2,
                    unmaps=2,
                    peak_mapped_bytes=128 * 1024,
                    process_working_set_bytes=2 * BYTES_PER_GB,
                    process_peak_working_set_bytes=3 * BYTES_PER_GB,
                ),
            )
        seen.update(json.loads(http_request.content))
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    backend._transport = httpx.MockTransport(handler)
    events = collect(backend.stream(request()))
    assert "".join(event.text for event in events) == "Hi"
    assert seen["top_k"] == 20
    assert events[-1].stats.load_latency_s == 1.25
    assert events[-1].stats.backend_rss_gb == 2.0
    assert events[-1].stats.peak_backend_rss_gb == 3.0


@pytest.mark.parametrize(
    ("status_kind", "message"),
    [
        ("invalid", "stream shard mismatch"),
        ("unavailable", "status unavailable"),
    ],
)
def test_sharded_stream_rejects_invalid_or_unavailable_terminal_status(
    settings, tmp_path, monkeypatch, status_kind, message
):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://sharded.test"
    chunks = [
        {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 5, "completion_tokens": 1}},
    ]
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    body += "\n\ndata: [DONE]\n\n"

    if status_kind == "unavailable":
        async def unavailable():
            raise BackendError("status unavailable")

        monkeypatch.setattr(backend, "_native_status", unavailable)

    def handler(http_request: httpx.Request) -> httpx.Response:
        if http_request.url.path == "/shards/status":
            status = native_status(
                manifest_file,
                manifest,
                maps=2,
                unmaps=2,
                peak_mapped_bytes=128 * 1024,
            )
            if status_kind == "invalid":
                status["stream_shards"] = 1
            return httpx.Response(200, json=status)
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    backend._transport = httpx.MockTransport(handler)

    async def run():
        events = []
        with pytest.raises(BackendError, match=message):
            async for event in backend.stream(request()):
                events.append(event)
        return events

    events = asyncio.run(run())
    assert "".join(event.text for event in events) == "Hi"
    assert not any(event.done for event in events)


def test_unload_terminates_only_the_owned_active_process(settings, tmp_path):
    backend, _, manifest = write_artifacts(tmp_path, settings)
    process = FakeProcess()
    backend._process = process
    backend._active_manifest = manifest
    asyncio.run(backend.unload_model("another-model"))
    assert not process.terminated
    asyncio.run(backend.unload_model("test-model"))
    assert process.terminated
    assert backend._process is None


def test_sharded_load_refuses_memory_budget_overrun(settings, tmp_path, monkeypatch):
    backend, _, _ = write_artifacts(tmp_path, settings)
    settings.hardware.min_free_after_load_gb = 2
    settings.hardware.max_model_ram_gb = 1
    monkeypatch.setattr(
        "literesident.models.sharded_llama_cpp.psutil.virtual_memory",
        lambda: SimpleNamespace(available=8 * BYTES_PER_GB),
    )
    with pytest.raises(BackendError, match="exceeds"):
        backend._enforce_process_memory(
            {"process_peak_working_set_bytes": 2 * BYTES_PER_GB}
        )


def _orphan_status(backend, manifest_file, manifest, **updates):
    return native_status(
        manifest_file,
        manifest,
        window_bytes=backend._window_bytes,
        process_working_set_bytes=10 * BYTES_PER_GB,
        process_private_working_set_bytes=4 * BYTES_PER_GB,
        **updates,
    )


def test_restore_adopts_a_healthy_orphaned_server(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    core = str((manifest_file.parent / manifest.core).resolve())
    process = FakeManagedProcess()
    monkeypatch.setattr(
        backend, "_managed_processes", lambda: [(process, 8123, core, 4096, DEFAULT_NATIVE_TUNING)]
    )
    monkeypatch.setattr(backend, "_owner_alive", lambda process: False)

    async def probe(origin, *, read_timeout=None):
        assert origin == "http://127.0.0.1:8123"
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(backend, "_native_status_at", probe)

    restored = asyncio.run(backend.restore())

    assert restored == {"adopted": True, "model": "test-model", "reaped": 0, "error": None}
    assert backend._is_process_alive()
    loaded = asyncio.run(backend.loaded_models())
    assert loaded is not None
    assert loaded[0].name == "test-model"
    assert loaded[0].size_gb == pytest.approx(10.0)
    status = asyncio.run(backend.shard_status())
    assert status["loading"] is False
    assert status["runtime_attached"] is True
    assert status["adopted"] is True
    assert not process.terminated
    payload = json.loads((tmp_path / "runtime-shards" / ".native-runtime.json").read_text())
    assert payload["pid"] == process.pid
    assert payload["port"] == 8123
    assert payload["ctx_size"] == 4096


def test_restore_adopts_only_once_and_reaps_extra_servers(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    core = str((manifest_file.parent / manifest.core).resolve())
    first = FakeManagedProcess(pid=8765)
    second = FakeManagedProcess(pid=8766)
    monkeypatch.setattr(
        backend,
        "_managed_processes",
        lambda: [
            (first, 8123, core, 4096, DEFAULT_NATIVE_TUNING),
            (second, 8124, core, 4096, DEFAULT_NATIVE_TUNING),
        ],
    )
    monkeypatch.setattr(backend, "_owner_alive", lambda process: False)

    async def probe(origin, *, read_timeout=None):
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(backend, "_native_status_at", probe)

    restored = asyncio.run(backend.restore())

    assert restored["adopted"] is True
    assert restored["reaped"] == 1
    assert not first.terminated
    assert second.terminated


def test_restore_reaps_an_orphan_that_fails_native_validation(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    core = str((manifest_file.parent / manifest.core).resolve())
    process = FakeManagedProcess()
    monkeypatch.setattr(
        backend, "_managed_processes", lambda: [(process, 8123, core, 4096, DEFAULT_NATIVE_TUNING)]
    )
    monkeypatch.setattr(backend, "_owner_alive", lambda process: False)

    async def probe(origin, *, read_timeout=None):
        status = _orphan_status(backend, manifest_file, manifest)
        status["window_bytes"] = 1
        return status

    monkeypatch.setattr(backend, "_native_status_at", probe)

    restored = asyncio.run(backend.restore())

    assert restored == {"adopted": False, "model": None, "reaped": 1, "error": None}
    assert process.terminated
    assert not backend._is_process_alive()


def test_restore_leaves_a_server_owned_by_a_live_process_alone(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    core = str((manifest_file.parent / manifest.core).resolve())
    process = FakeManagedProcess()
    monkeypatch.setattr(
        backend, "_managed_processes", lambda: [(process, 8123, core, 4096, DEFAULT_NATIVE_TUNING)]
    )
    monkeypatch.setattr(backend, "_owner_alive", lambda process: True)

    async def unexpected(origin, *, read_timeout=None):
        raise AssertionError("a process owned by a live app must not be probed")

    monkeypatch.setattr(backend, "_native_status_at", unexpected)

    restored = asyncio.run(backend.restore())

    assert restored["adopted"] is False
    assert not process.terminated


def test_preload_respawns_an_adopted_server_with_a_different_context(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeManagedProcess()
    backend._adopted = process
    backend._adopted_create_time = process.create_time()
    backend._native_ctx_tokens = 2048
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://127.0.0.1:8123"
    backend._load_latency_s = 0.0
    spawned = FakeProcess()

    async def spawn(*command, **kwargs):
        return spawned

    async def ready(*args):
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8125)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)

    async def run():
        await backend.preload(request())
        await backend.close()

    asyncio.run(run())

    assert process.terminated
    assert spawned.terminated
    assert backend._active_manifest is None


def test_spawn_records_and_close_clears_native_runtime_state(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeProcess()

    async def spawn(*command, **kwargs):
        return process

    async def ready(*args):
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8123)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)

    asyncio.run(backend.preload(request()))

    payload = json.loads(backend._state_path.read_text(encoding="utf-8"))
    assert payload["pid"] == process.pid
    assert payload["port"] == 8123
    assert payload["ctx_size"] == 4096

    asyncio.run(backend.close())

    assert process.terminated
    assert not backend._state_path.exists()


def test_close_terminates_an_adopted_server(settings, tmp_path):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeManagedProcess()
    backend._adopted = process
    backend._adopted_create_time = process.create_time()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://127.0.0.1:8123"
    backend._load_latency_s = 0.0

    asyncio.run(backend.close())

    assert process.terminated


def test_native_tuning_flags_only_emit_what_a_profile_pins():
    assert native_tuning_flags(request()) == []

    tuned = request().model_copy(
        update={
            "batch_size": 2048,
            "ubatch_size": 1024,
            "batch_threads": 4,
            "flash_attn": "on",
        }
    )
    assert native_tuning_flags(tuned) == [
        "--batch-size",
        "2048",
        "--ubatch-size",
        "1024",
        "--threads-batch",
        "4",
        "--flash-attn",
        "on",
    ]


def test_native_tuning_signature_reads_a_live_command_line():
    assert native_tuning_signature(["--no-warmup", "--parallel", "1"]) == DEFAULT_NATIVE_TUNING
    assert native_tuning_signature(["--batch-size", "2048", "--flash-attn", "auto"]) == (
        2048,
        None,
        None,
        "auto",
    )
    # an unreadable spawn argument means "this server is on a default we cannot name", which
    # compares equal to the profile asking for nothing rather than forcing a reload of a 10 GB model
    assert native_tuning_signature(["--batch-size"]) == DEFAULT_NATIVE_TUNING
    assert native_tuning_signature(["--threads-batch", "abc"]) == DEFAULT_NATIVE_TUNING


def test_spawn_passes_pinned_tuning_and_close_clears_it(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeProcess()
    captured: dict[str, Any] = {}

    async def spawn(*command, **kwargs):
        captured["command"] = command
        return process

    async def ready(*args):
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8123)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)

    tuned = request().model_copy(
        update={
            "num_thread": 10,
            "batch_size": 4096,
            "ubatch_size": 1024,
            "batch_threads": 4,
            "flash_attn": "on",
        }
    )
    asyncio.run(backend.preload(tuned))

    command = captured["command"]
    assert command[command.index("--threads") + 1] == "10"
    assert command[command.index("--batch-size") + 1] == "4096"
    assert command[command.index("--ubatch-size") + 1] == "1024"
    assert command[command.index("--threads-batch") + 1] == "4"
    assert command[command.index("--flash-attn") + 1] == "on"
    assert backend._native_tuning == (4096, 1024, 4, "on")

    asyncio.run(backend.close())

    assert backend._native_tuning is None
    assert backend._native_ctx_tokens is None


def test_preload_reuses_a_server_adopted_with_the_same_tuning(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeManagedProcess()
    backend._adopted = process
    backend._adopted_create_time = process.create_time()
    backend._native_ctx_tokens = 4096
    backend._native_tuning = (2048, 512, 4, "auto")
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://127.0.0.1:8123"
    backend._load_latency_s = 0.0

    async def spawn(*command, **kwargs):
        raise AssertionError("a server started with the profile's tuning must not be respawned")

    async def status():
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_native_status", status)

    reused = request().model_copy(
        update={"batch_size": 2048, "ubatch_size": 512, "batch_threads": 4, "flash_attn": "auto"}
    )
    asyncio.run(backend.preload(reused))

    assert not process.terminated


def test_preload_respawns_a_server_adopted_with_different_tuning(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeManagedProcess()
    backend._adopted = process
    backend._adopted_create_time = process.create_time()
    backend._native_ctx_tokens = 4096
    backend._native_tuning = (2048, 512, None, None)
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._origin = "http://127.0.0.1:8123"
    backend._load_latency_s = 0.0
    spawned = FakeProcess()

    async def spawn(*command, **kwargs):
        return spawned

    async def ready(*args):
        return _orphan_status(backend, manifest_file, manifest)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8125)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)

    async def run():
        # the same profile, but the operator has since dropped the batch pins
        await backend.preload(request())
        await backend.close()

    asyncio.run(run())

    assert process.terminated
    assert spawned.terminated
    assert backend._native_tuning is None
    assert not backend._is_process_alive()
