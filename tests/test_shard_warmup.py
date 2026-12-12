# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Tests for the opt-in sequential shard warm-up pass (Task 3).

The pass exists to be measured, so these tests pin the three properties that make measuring it
honest: it never fails the load it follows, it never reads when the cache probe says the bytes are
already resident, and the seconds it spends do not leak into the load time the status reports.
"""

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from literesident.models.shard_warmup import (
    WarmupProgress,
    WarmupState,
    describe_progress,
    disabled_progress,
    shard_paths_for,
    sidecar_bytes,
    warm_shards,
)
from literesident.performance.benchmark import ShardSnapshot
from literesident.performance.cache_probe import CacheProbeResult, CacheState
from tests.test_sharded_llama_cpp import (
    FakeProcess,
    manifest_data,
    native_status,
    request,
    write_artifacts,
)

MIB = 1024 * 1024
#: Patched on the real module because shard_warmup imports the probe lazily to dodge an import ring.
PROBE = "literesident.performance.cache_probe.probe_cache"


def _probe(state: CacheState = CacheState.COLD, free_ram_gb: float = 30.0) -> CacheProbeResult:
    return CacheProbeResult(
        state=state,
        mib_per_s=40.7 if state is CacheState.COLD else 4880.5,
        free_ram_gb=free_ram_gb,
    )


@pytest.fixture
def shards(tmp_path: Path) -> list[Path]:
    paths = []
    for index, size in enumerate((3 * MIB, 5 * MIB), start=1):
        path = tmp_path / f"model.gguf-0000{index}-of-00003.gguf"
        path.write_bytes(bytes((index * 7 + i) % 251 for i in range(size)))
        paths.append(path)
    return paths


def test_disabled_pass_says_so_in_one_line():
    progress = disabled_progress()
    assert progress.state is WarmupState.SKIPPED
    assert progress.disabled
    assert describe_progress(progress) == "warming skipped: warming is disabled in configuration"


def test_a_profile_with_no_sidecars_skips_rather_than_reports_a_zero_second_warm(tmp_path):
    progress = asyncio.run(warm_shards([], chunk_bytes=MIB, manifest_file=tmp_path / "none.json"))
    assert progress.state is WarmupState.SKIPPED
    assert progress.reason == "no stream shards to warm"
    assert progress.fraction is None


def test_a_warm_probe_skips_the_read(shards, tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "literesident.performance.cache_probe.probe_cache", lambda *a, **k: _probe(CacheState.WARM)
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    reads = _CountingReader(shards)
    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", reads)

    progress = asyncio.run(
        warm_shards(shards, chunk_bytes=MIB, manifest_file=manifest, clock=lambda: 0.0)
    )
    assert progress.state is WarmupState.SKIPPED
    assert "cache already warm" in progress.reason
    assert reads.calls == 0
    assert progress.bytes_done == 0


def test_a_cold_probe_reads_every_shard_start_to_end(shards, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        PROBE, lambda *a, **k: _probe(CacheState.COLD)
    )
    manifest = shards[0].parent / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    progress = asyncio.run(warm_shards(shards, chunk_bytes=MIB, manifest_file=manifest))
    assert progress.state is WarmupState.DONE
    assert progress.bytes_done == sidecar_bytes(shards) == 8 * MIB
    assert progress.files_done == 2
    assert progress.fraction == 1.0
    assert progress.probe_mib_per_s == 40.7
    assert progress.reason is None
    assert describe_progress(progress).startswith("warmed 8 MiB in ")


def test_free_ram_below_the_pass_size_skips_it(shards, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        PROBE, lambda *a, **k: _probe(CacheState.COLD, free_ram_gb=0.0)
    )
    reads = _CountingReader(shards)
    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", reads)

    progress = asyncio.run(warm_shards(shards, chunk_bytes=MIB, manifest_file=shards[0]))
    assert progress.state is WarmupState.SKIPPED
    assert "free RAM 0.00 GiB is below the 0.01 GiB" in progress.reason
    assert "evicted before the first reply" in progress.reason
    assert reads.calls == 0


def test_the_free_ram_gate_can_be_switched_off(shards, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        PROBE, lambda *a, **k: _probe(CacheState.COLD, free_ram_gb=1.0)
    )
    progress = asyncio.run(
        warm_shards(shards, chunk_bytes=MIB, require_free_ram=False, skip_when_warm=False)
    )
    assert progress.state is WarmupState.DONE
    assert progress.files_done == 2


def test_an_unprobeable_manifest_leaves_the_cache_state_unknown(shards):
    progress = asyncio.run(
        warm_shards(shards, chunk_bytes=MIB, manifest_file=None, require_free_ram=False)
    )
    assert progress.state is WarmupState.DONE
    assert progress.probe_mib_per_s is None


def test_cancellation_stops_between_chunks(shards):
    calls = iter([False, False, True])

    progress = asyncio.run(
        warm_shards(
            shards,
            chunk_bytes=MIB,
            require_free_ram=False,
            skip_when_warm=False,
            should_stop=lambda: next(calls, True),
        )
    )
    assert progress.state is WarmupState.CANCELLED
    assert progress.reason == "cancelled mid-shard"
    assert progress.bytes_done == 2 * MIB
    assert progress.files_done == 0
    assert describe_progress(progress) == "warming stopped after 2 MiB"
    assert describe_progress(_progress(WarmupState.FAILED, error="disk gone")) == (
        "warming failed: disk gone"
    )


def test_cancellation_before_the_first_chunk_reads_nothing(shards):
    progress = asyncio.run(
        warm_shards(
            shards,
            chunk_bytes=MIB,
            require_free_ram=False,
            skip_when_warm=False,
            should_stop=lambda: True,
        )
    )
    assert progress.state is WarmupState.CANCELLED
    assert progress.bytes_done == 0
    assert progress.files_done == 0


def _progress(state: WarmupState, **updates: Any) -> WarmupProgress:
    progress = WarmupProgress(state=state, chunk_bytes=MIB, files_total=2, bytes_total=8 * MIB)
    for key, value in updates.items():
        setattr(progress, key, value)
    return progress


def test_a_vanished_shard_fails_the_pass_without_raising(shards, tmp_path):
    missing = tmp_path / "model.gguf-00009-of-00003.gguf"
    progress = asyncio.run(
        warm_shards([*shards, missing], chunk_bytes=MIB, require_free_ram=False)
    )
    assert progress.state is WarmupState.FAILED
    assert "FileNotFoundError" in progress.error
    assert progress.current_file == missing.name


def test_a_broken_probe_fails_the_pass_without_raising(shards, monkeypatch: pytest.MonkeyPatch):
    def explode(*args, **kwargs):
        raise OSError("volume not ready")

    monkeypatch.setattr("literesident.performance.cache_probe.probe_cache", explode)
    manifest = shards[0].parent / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    progress = asyncio.run(warm_shards(shards, chunk_bytes=MIB, manifest_file=manifest))
    assert progress.state is WarmupState.FAILED
    assert progress.error == "probe: OSError: volume not ready"


def test_progress_serialises_the_fields_the_ui_polls(shards):
    progress = WarmupProgress(chunk_bytes=MIB, files_total=2, bytes_total=8 * MIB)
    progress.bytes_done = 2 * MIB
    progress.current_file = shards[0].name
    payload = progress.to_dict()
    assert payload["state"] == "running"
    assert payload["fraction"] == 0.25
    assert payload["files_total"] == 2
    assert payload["current_file"] == shards[0].name
    assert describe_progress(progress) == "warming 0/2 shards 25%"
    assert progress.is_running


def test_shard_paths_for_reads_the_manifest_the_runtime_loaded(tmp_path):
    data = manifest_data()
    directory = tmp_path / "test-model"
    directory.mkdir()
    for item in data["files"]:
        (directory / item["path"]).write_bytes(b"\0" * 64)
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps(data), encoding="utf-8")

    paths = shard_paths_for(manifest)
    assert [path.name for path in paths] == [
        "model.gguf-00002-of-00003.gguf",
        "model.gguf-00003-of-00003.gguf",
    ]
    assert shard_paths_for(None) == []


class _CountingReader:
    """Stand in for read_pass so a skip can be proven to have touched no bytes."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.calls = 0

    def __call__(self, paths, progress, *, should_stop=None) -> WarmupProgress:
        self.calls += 1
        progress.bytes_done = sidecar_bytes(paths)
        progress.files_done = len(paths)
        progress.state = WarmupState.DONE
        return progress


def _prepare_preload(settings, tmp_path, monkeypatch: pytest.MonkeyPatch, on_ready=None):
    backend, manifest_file, manifest = write_artifacts(tmp_path, settings)
    process = FakeProcess()

    async def spawn(*command, **kwargs):
        return process

    async def ready(*args):
        if on_ready is not None:
            on_ready()
        return native_status(manifest_file, manifest, window_bytes=backend._window_bytes)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(backend, "_free_loopback_port", lambda: 8123)
    monkeypatch.setattr(backend, "_wait_until_ready", ready)
    monkeypatch.setattr(backend, "_enforce_process_memory", lambda status: None)
    return backend, manifest_file, manifest, process


def test_warming_is_off_and_says_so_until_it_is_switched_on(settings, tmp_path, monkeypatch):
    backend, _, _, _ = _prepare_preload(settings, tmp_path, monkeypatch)

    async def run():
        await backend.preload(request())
        return await backend.shard_status()

    status = asyncio.run(run())
    assert status["warming"] is False
    assert status["warmup"]["state"] == "skipped"
    assert status["warmup"]["disabled"] is True
    assert status["warmup_label"] == "warming skipped: warming is disabled in configuration"


def test_enabled_warming_reads_the_sidecars_after_the_server_is_ready(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, _, _ = _prepare_preload(settings, tmp_path, monkeypatch)
    settings.backends.llama_cpp_sharded.warmup.enabled = True
    reads: list[list[str]] = []

    def recording(paths, progress, *, should_stop=None):
        reads.append([Path(path).name for path in paths])
        progress.bytes_done = sidecar_bytes(paths)
        progress.files_done = len(paths)
        progress.state = WarmupState.DONE
        return progress

    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())
    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", recording)

    async def run():
        await backend.preload(request())
        return await backend.shard_status()

    status = asyncio.run(run())
    assert reads == [["model.gguf-00002-of-00003.gguf", "model.gguf-00003-of-00003.gguf"]]
    assert status["warming"] is False
    assert status["warmup"]["state"] == "done"
    assert status["warmup"]["bytes_total"] == status["warmup"]["bytes_done"] == 128 * 1024
    assert status["warmup_label"].startswith("warmed ")


def test_warm_up_seconds_are_not_charged_to_the_load(settings, tmp_path, monkeypatch):
    """The pass runs after ``_load_latency_s`` is recorded, so load throughput stays the load's own.

    Had the 588 s of warming been counted, the same status would report 3,276,800 s/GiB instead of
    65,536 - the difference is what makes a five-minute load readable as a 41 MiB/s volume.
    """
    clock = {"now": 0.0}
    backend, manifest_file, _, _ = _prepare_preload(
        settings, tmp_path, monkeypatch, on_ready=lambda: clock.update(now=12.0)
    )
    settings.backends.llama_cpp_sharded.warmup.enabled = True
    monkeypatch.setattr(
        "literesident.models.sharded_llama_cpp.time.perf_counter", lambda: clock["now"]
    )
    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())

    def slow(paths, progress, *, should_stop=None):
        clock["now"] = 600.0
        progress.bytes_done = sidecar_bytes(paths)
        progress.files_done = len(paths)
        progress.state = WarmupState.DONE
        return progress

    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", slow)

    async def run():
        await backend.preload(request())
        return await backend.shard_status()

    status = asyncio.run(run())
    assert backend._load_latency_s == 12.0
    assert status["load_throughput"] == {
        "artifact_bytes": 192 * 1024,
        "apparent_mib_per_s": 0.0,
        "seconds_per_gib": 65536.0,
    }


def test_the_benchmark_snapshot_records_whether_the_pass_ran():
    """A paired run must be able to say afterwards which arm actually warmed."""
    status = {
        "runtime_attached": True,
        "stream_shards": 2,
        "warmup": {
            "state": "done",
            "seconds": 273.4,
            "bytes_done": 10_681_000_000,
            "reason": None,
        },
    }
    snapshot = ShardSnapshot.from_status(status)
    assert snapshot.warmup_state == "done"
    assert snapshot.warmup_seconds == 273.4
    assert snapshot.warmup_bytes == 10_681_000_000

    skipped = ShardSnapshot.from_status(
        {"runtime_attached": True, "warmup": {"state": "skipped", "seconds": 0.0, "reason": "cold"}}
    )
    assert skipped.warmup_state == "skipped"
    assert skipped.warmup_bytes == 0
    assert skipped.warmup_reason == "cold"

    unwarmed = ShardSnapshot.from_status({"runtime_attached": True})
    assert unwarmed.warmup_state is None
    assert unwarmed.warmup_seconds is None


def test_status_reports_live_progress_while_the_pass_runs(
    settings, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    backend, manifest_file, manifest, _ = _prepare_preload(settings, tmp_path, monkeypatch)
    settings.backends.llama_cpp_sharded.warmup.enabled = True
    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())

    async def ready_status():
        return native_status(manifest_file, manifest, window_bytes=backend._window_bytes)

    monkeypatch.setattr(backend, "_native_status", ready_status)
    gate = threading.Event()

    def mid_pass(paths, progress, *, should_stop=None):
        progress.bytes_done = 32 * 1024
        progress.files_done = 1
        progress.current_file = Path(paths[0]).name
        gate.wait(10)
        progress.state = WarmupState.DONE
        return progress

    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", mid_pass)

    async def run():
        task = asyncio.create_task(backend.preload(request()))
        while backend._warmup is None or backend._warmup.bytes_done == 0:
            await asyncio.sleep(0.005)
        live = await backend.shard_status()
        gate.set()
        await task
        return live

    # Reaching this line at all proves the pass does not block the loop it was started from.
    live = asyncio.run(asyncio.wait_for(run(), timeout=30))
    assert live["warming"] is True
    assert live["warmup"]["state"] == "running"
    assert live["warmup"]["files_done"] == 1
    assert live["warmup"]["files_total"] == 2
    assert live["warmup"]["bytes_total"] == 128 * 1024
    assert live["warmup"]["current_file"] == "model.gguf-00002-of-00003.gguf"
    assert live["warmup_label"] == "warming 1/2 shards 25%"
    # the shard handshake still answers while the pass holds a worker thread
    assert live["runtime_attached"] is True
    assert live["loading"] is False

    after = asyncio.run(backend.shard_status())
    assert after["warming"] is False
    assert after["warmup"]["state"] == "done"


def test_stopping_the_process_cancels_a_pass_in_flight(settings, tmp_path, monkeypatch):
    backend, manifest_file, _, _ = _prepare_preload(settings, tmp_path, monkeypatch)
    settings.backends.llama_cpp_sharded.warmup.enabled = True
    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())

    def blocking(paths, progress, *, should_stop=None):
        progress.bytes_done = 1
        while not should_stop():
            time.sleep(0.005)
        progress.state = WarmupState.CANCELLED
        progress.reason = "cancelled mid-shard"
        return progress

    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", blocking)

    async def run():
        task = asyncio.create_task(backend.preload(request()))
        while backend._warmup is None:
            await asyncio.sleep(0)
        progress = backend._warmup
        assert progress.state is WarmupState.RUNNING
        await backend.close()
        await task
        return progress

    progress = asyncio.run(asyncio.wait_for(run(), timeout=30))
    # close() clears the backend's own reference, so the label is proven on the object it detached.
    assert progress.state is WarmupState.CANCELLED
    assert progress.bytes_done == 1
    assert backend._warmup is None


def test_a_failing_warm_up_still_leaves_the_model_loaded(settings, tmp_path, monkeypatch):
    backend, manifest_file, _, process = _prepare_preload(settings, tmp_path, monkeypatch)
    settings.backends.llama_cpp_sharded.warmup.enabled = True
    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())

    def broken(paths, progress, *, should_stop=None):
        raise RuntimeError("reader exploded")

    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", broken)

    async def run():
        await backend.preload(request())
        return await backend.shard_status()

    status = asyncio.run(run())
    assert backend._is_process_alive()
    assert backend._load_latency_s is not None
    assert status["warmup"]["state"] == "failed"
    assert status["warmup"]["error"] == "RuntimeError: reader exploded"
    assert status["warming"] is False


def test_the_pass_uses_the_configured_chunk_size(settings, tmp_path, monkeypatch):
    backend, manifest_file, _, _ = _prepare_preload(settings, tmp_path, monkeypatch)
    executor = settings.backends.llama_cpp_sharded
    executor.warmup.enabled = True
    executor.warmup.chunk_mib = 9
    seen: dict[str, Any] = {}
    monkeypatch.setattr(PROBE, lambda *a, **k: _probe())

    def capture(paths, progress, *, should_stop=None):
        seen["chunk_bytes"] = progress.chunk_bytes
        seen["paths"] = list(paths)
        progress.state = WarmupState.DONE
        return progress

    monkeypatch.setattr("literesident.models.shard_warmup.read_pass", capture)
    asyncio.run(backend.preload(request()))
    assert seen["chunk_bytes"] == 9 * MIB
