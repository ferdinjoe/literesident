# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Tests for the window admission rule (Task 4).

The rule has to be provable from the artifact alone, so these tests build real GGUF metadata in a
temp artifact directory rather than trusting a hand-labelled profile: the reader either finds the
expert count the file declares or reports that it could not read it, and only a positively-read
MoE profile can be refused.
"""

import asyncio
import hashlib
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from literesident.config import BYTES_PER_GB, ShardAdmissionSettings
from literesident.models.base import BackendError
from literesident.models.shard_admission import (
    ExpertMetadata,
    evaluate_window_admission,
    read_gguf_experts,
    stream_bytes_of,
)
from literesident.models.sharded_llama_cpp import RuntimeShardManifest, ShardedLlamaCppBackend
from literesident.performance.benchmark import ShardSnapshot
from tests.test_sharded_llama_cpp import FakeProcess, manifest_data, native_status, request

MIB = 1024 * 1024
GIB = BYTES_PER_GB
READER = "literesident.models.sharded_llama_cpp.read_gguf_experts"
FREE_RAM = "literesident.models.sharded_llama_cpp.psutil.virtual_memory"

UINT32 = 4
STRING = 8
ARRAY = 9


def _encoded(value: Any, kind: int) -> bytes:
    if kind == ARRAY:
        element_type, items = value
        raw = struct.pack("<I", element_type) + struct.pack("<Q", len(items))
        return raw + b"".join(_encoded(item, element_type) for item in items)
    if kind == STRING:
        return struct.pack("<Q", len(value.encode("utf-8"))) + value.encode("utf-8")
    if kind == UINT32:
        return struct.pack("<I", value)
    raise AssertionError(f"unsupported test type {kind}")


def gguf_bytes(
    pairs: list[tuple[str, int, Any]], *, version: int = 3, magic: bytes = b"GGUF"
) -> bytes:
    raw = bytearray(magic)
    raw += struct.pack("<I", version)
    raw += struct.pack("<Q", 3)
    raw += struct.pack("<Q", len(pairs))
    for key, kind, value in pairs:
        raw += _encoded(key, STRING)
        raw += struct.pack("<I", kind)
        raw += _encoded(value, kind)
    return bytes(raw)


def write_gguf(path: Path, pairs, **kwargs) -> Path:
    path.write_bytes(gguf_bytes(pairs, **kwargs))
    return path


#: The metadata gpt-oss:20b really declares, measured from its core on 2026-12-08.
MOE_PAIRS: list[tuple[str, int, Any]] = [
    ("general.architecture", STRING, "gpt-oss"),
    ("general.name", STRING, "gpt-oss-20b"),
    ("tokenizer.ggml.tokens", ARRAY, (STRING, ["hello", "world"])),
    ("gpt-oss.block_count", UINT32, 24),
    ("gpt-oss.expert_count", UINT32, 32),
    ("gpt-oss.expert_used_count", UINT32, 4),
    ("split_max_layers", UINT32, 1),
]

DENSE_PAIRS: list[tuple[str, int, Any]] = [
    ("general.architecture", STRING, "llama"),
    ("llama.block_count", UINT32, 32),
]


def test_reader_finds_the_expert_count_the_core_declares(tmp_path):
    core = write_gguf(tmp_path / "core.gguf", MOE_PAIRS)
    metadata = read_gguf_experts(core, "gpt-oss")
    assert metadata.readable is True
    assert metadata.expert_count == 32
    assert metadata.expert_used_count == 4
    assert metadata.moe is True


def test_a_core_without_experts_is_readable_and_not_moe(tmp_path):
    core = write_gguf(tmp_path / "core.gguf", DENSE_PAIRS)
    metadata = read_gguf_experts(core, "llama")
    assert metadata.readable is True
    assert metadata.expert_count is None
    assert metadata.moe is False


def test_a_zero_expert_count_is_a_dense_declaration_not_a_missing_value(tmp_path):
    core = write_gguf(tmp_path / "core.gguf", [*DENSE_PAIRS, ("llama.expert_count", UINT32, 0)])
    metadata = read_gguf_experts(core, "llama")
    assert metadata.expert_count == 0
    assert metadata.moe is False


def test_reader_prefers_the_manifest_architecture(tmp_path):
    pairs = [*MOE_PAIRS, ("qwen4exp.expert_count", UINT32, 256)]
    core = write_gguf(tmp_path / "core.gguf", pairs)
    assert read_gguf_experts(core, "qwen4exp").expert_count == 256
    assert read_gguf_experts(core, "gpt-oss").expert_count == 32
    # Two unrelated counts and no architecture to choose between is not a measurement.
    assert read_gguf_experts(core, None).expert_count is None


def test_reader_names_a_file_that_is_not_gguf(tmp_path):
    core = tmp_path / "core.gguf"
    core.write_bytes(b"GTTF" + gguf_bytes(MOE_PAIRS)[4:])
    metadata = read_gguf_experts(core, "gpt-oss")
    assert metadata.readable is False
    assert metadata.error == "core is not a GGUF file"


def test_reader_rejects_a_version_it_cannot_walk(tmp_path):
    core = write_gguf(tmp_path / "core.gguf", MOE_PAIRS, version=1)
    assert read_gguf_experts(core, "gpt-oss").error == "unsupported GGUF version 1"


def test_reader_survives_a_header_cut_off_mid_metadata(tmp_path):
    pairs = [("general.architecture", STRING, "llama"), ("llama.expert_count", UINT32, 2)]
    core = tmp_path / "core.gguf"
    # Cut inside the first value, after the header counts still read as plausible.
    core.write_bytes(gguf_bytes(pairs)[:60])
    metadata = read_gguf_experts(core, "llama")
    assert metadata.readable is False
    assert metadata.error.startswith("truncated GGUF")


def test_reader_refuses_an_implausible_metadata_count(tmp_path):
    raw = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 10**12)
    core = tmp_path / "core.gguf"
    core.write_bytes(raw)
    assert read_gguf_experts(core, "gpt-oss").error == "implausible GGUF metadata count"


def test_reader_reports_a_missing_core_without_raising(tmp_path):
    metadata = read_gguf_experts(tmp_path / "absent.gguf", "gpt-oss")
    assert metadata.readable is False
    assert "FileNotFoundError" in metadata.error


def test_a_moe_stream_larger_than_the_window_is_refused():
    verdict = evaluate_window_admission(
        window_bytes=6144 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=20 * GIB,
        reserve_bytes=2 * GIB,
    )
    assert verdict.state == "refused"
    assert verdict.profile_kind == "moe"
    assert verdict.refused is True
    assert verdict.shortfall_bytes == (10_934 - 6144) * MIB
    # The refusal is a set of numbers the operator can act on, not a verdict to argue with.
    assert "6,144 MiB" in verdict.reason
    assert "10,934 MiB" in verdict.reason
    assert "4,790 MiB" in verdict.reason
    assert "1.89" in verdict.reason and "14.40" in verdict.reason
    assert verdict.label == "window 6,144 MiB below 10,934 MiB MoE stream"


def test_the_refusal_text_gives_the_smallest_window_that_would_pass():
    verdict = evaluate_window_admission(
        window_bytes=6144 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=20 * GIB,
        reserve_bytes=2 * GIB,
    )
    assert "to at least 10,934 MiB" in verdict.refusal
    assert "refuse_moe_under_window" in verdict.refusal
    assert verdict.refusal.startswith(verdict.reason)


def test_a_window_exactly_the_size_of_the_stream_is_admitted():
    verdict = evaluate_window_admission(
        window_bytes=10_934 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=30 * GIB,
        reserve_bytes=2 * GIB,
    )
    assert verdict.state == "ok"
    assert verdict.shortfall_bytes == 0


def test_the_shipped_window_admits_the_largest_installed_stream():
    # gpt-oss:20b measured 10,934 MiB of stream against the shipped 11,264 MiB window.
    verdict = evaluate_window_admission(
        window_bytes=11_264 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=30 * GIB,
        reserve_bytes=2 * GIB,
    )
    assert verdict.state == "ok"
    assert not verdict.refused


def test_switching_the_rule_off_stops_the_refusal_but_keeps_the_numbers():
    verdict = evaluate_window_admission(
        window_bytes=6144 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=30 * GIB,
        reserve_bytes=2 * GIB,
        enforce_moe_window=False,
    )
    assert verdict.state != "refused"
    assert verdict.shortfall_bytes == 0
    assert verdict.enforce_moe_window is False


def test_a_dense_profile_is_never_refused_for_its_window():
    verdict = evaluate_window_admission(
        window_bytes=512 * MIB,
        stream_bytes=3_994 * MIB,
        metadata=ExpertMetadata(True, None, None),
        free_ram_bytes=4 * GIB,
        reserve_bytes=2 * GIB,
    )
    assert verdict.profile_kind == "dense"
    assert verdict.state == "degraded"
    assert not verdict.refused


def test_page_pressure_reports_when_the_stream_and_reserve_exceed_free_ram():
    verdict = evaluate_window_admission(
        window_bytes=11_264 * MIB,
        stream_bytes=7_541 * MIB,
        metadata=ExpertMetadata(True, None, None),
        free_ram_bytes=6_922 * MIB,
        reserve_bytes=2_048 * MIB,
    )
    assert verdict.state == "degraded"
    assert verdict.over_commit_bytes == 2_667 * MIB
    assert "7,541 MiB" in verdict.reason
    assert "6,922 MiB" in verdict.reason
    assert verdict.label == "stream 7,541 MiB + reserve 2,048 MiB above 6,922 MiB free"


def test_stream_plus_reserve_exactly_equal_to_free_ram_is_not_degraded():
    verdict = evaluate_window_admission(
        window_bytes=11_264 * MIB,
        stream_bytes=4_874 * MIB,
        metadata=ExpertMetadata(True, None, None),
        free_ram_bytes=6_922 * MIB,
        reserve_bytes=2_048 * MIB,
    )
    assert verdict.state == "ok"
    assert verdict.label == ""


def test_page_pressure_can_be_switched_off_entirely():
    verdict = evaluate_window_admission(
        window_bytes=11_264 * MIB,
        stream_bytes=7_541 * MIB,
        metadata=ExpertMetadata(True, None, None),
        free_ram_bytes=1 * GIB,
        reserve_bytes=2 * GIB,
        check_page_residency=False,
    )
    assert verdict.state == "ok"


def test_unreadable_metadata_skips_the_moe_rule_and_says_so():
    verdict = evaluate_window_admission(
        window_bytes=6144 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(False, error="core is not a GGUF file"),
        free_ram_bytes=30 * GIB,
        reserve_bytes=2 * GIB,
    )
    # An unreadable core must never cost an operator a model that runs.
    assert verdict.profile_kind == "unknown"
    assert not verdict.refused
    assert verdict.state == "ok"
    assert "expert metadata unreadable" in verdict.label
    assert verdict.to_dict()["metadata_error"] == "core is not a GGUF file"


def test_the_verdict_serialises_every_number_that_produced_it():
    verdict = evaluate_window_admission(
        window_bytes=6144 * MIB,
        stream_bytes=10_934 * MIB,
        metadata=ExpertMetadata(True, 32, 4),
        free_ram_bytes=6_922 * MIB,
        reserve_bytes=2_048 * MIB,
    )
    payload = verdict.to_dict()
    assert payload["state"] == "refused"
    assert payload["profile_kind"] == "moe"
    assert payload["window_bytes"] == 6144 * MIB
    assert payload["stream_bytes"] == 10_934 * MIB
    assert payload["free_ram_bytes"] == 6_922 * MIB
    assert payload["reserve_bytes"] == 2_048 * MIB
    assert payload["expert_count"] == 32
    assert payload["expert_used_count"] == 4
    assert payload["shortfall_bytes"] == 4_790 * MIB
    assert payload["over_commit_bytes"] == 6_060 * MIB


def test_stream_bytes_of_counts_only_the_streamed_shards():
    files = [SimpleNamespace(size_bytes=64 * 1024, streamable=False)]
    files += [SimpleNamespace(size_bytes=48 * 1024, streamable=True) for _ in range(3)]
    assert stream_bytes_of(files) == 144 * 1024


def write_profile(
    tmp_path: Path,
    settings,
    *,
    shard_count: int = 8,
    shard_mib: int = 1,
    pairs: list | None = None,
    architecture: str = "gpt-oss",
) -> tuple[ShardedLlamaCppBackend, Path, RuntimeShardManifest]:
    """A runtime artifact set whose core really is a GGUF file.

    The shards are each smaller than the window so the existing per-shard check cannot be the one
    that trips: only the stream total over the window can.
    """
    root = tmp_path / "runtime-shards" / "test-model"
    root.mkdir(parents=True)
    total = shard_count + 1
    core = root / f"model.gguf-00001-of-{total:05d}.gguf"
    core.write_bytes(gguf_bytes(pairs if pairs is not None else MOE_PAIRS).ljust(64 * 1024, b"\0"))
    files: list[dict[str, Any]] = [
        {
            "path": core.name,
            "size_bytes": core.stat().st_size,
            "sha256": "",
            "streamable": False,
        }
    ]
    for index in range(1, shard_count + 1):
        path = root / f"model.gguf-{index + 1:05d}-of-{total:05d}.gguf"
        path.write_bytes(bytes([index % 251]) * (shard_mib * MIB))
        files.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": "",
                "streamable": True,
                "layer_start": index - 1,
                "layer_end": index - 1,
            }
        )
    for item in files:
        item["sha256"] = hashlib.sha256((root / item["path"]).read_bytes()).hexdigest()
    data = manifest_data()
    data["core"] = core.name
    data["files"] = files
    data["architecture"] = architecture
    data["chat_template_file"] = None
    data["chat_template_sha256"] = None
    (root / "chat-template.jinja").write_text("{{ messages }}", encoding="utf-8")
    manifest_file = root / "manifest.json"
    manifest_file.write_text(json.dumps(data), encoding="utf-8")

    executable = tmp_path / "llama-server.exe"
    executable.write_bytes(b"")
    settings.backends.llama_cpp_sharded.executable = executable
    settings.backends.llama_cpp_sharded.artifacts_root = tmp_path / "runtime-shards"
    settings.hardware.min_free_after_load_gb = 2
    backend = ShardedLlamaCppBackend(settings)
    return backend, manifest_file, RuntimeShardManifest.model_validate(data)


def _running(backend, manifest_file, manifest, monkeypatch, free_ram_bytes: int):
    """Point the backend at a live native server and a chosen free-RAM figure."""
    backend._process = FakeProcess()
    backend._active_manifest = manifest
    backend._manifest_file = manifest_file
    backend._load_latency_s = 1.0
    monkeypatch.setattr(
        FREE_RAM, lambda: SimpleNamespace(available=free_ram_bytes)
    )

    async def ready_status():
        return native_status(manifest_file, manifest, window_bytes=backend._window_bytes)

    monkeypatch.setattr(backend, "_native_status", ready_status)


def test_preload_refuses_an_under_window_moe_load_before_spawning(
    settings, tmp_path, monkeypatch
):
    backend, _, _ = write_profile(tmp_path, settings, shard_count=8, shard_mib=1)
    settings.backends.llama_cpp_sharded.shard_window_mib = 4
    monkeypatch.setattr(FREE_RAM, lambda: SimpleNamespace(available=30 * GIB))
    spawned: list[FakeProcess] = []
    stopped: list[bool] = []

    async def spawn(*args):
        spawned.append(FakeProcess())

    async def stop():
        stopped.append(True)

    monkeypatch.setattr(backend, "_spawn_locked", spawn)
    monkeypatch.setattr(backend, "_stop_process_locked", stop)

    with pytest.raises(BackendError) as caught:
        asyncio.run(backend.preload(request()))
    message = str(caught.value)
    assert "4 MiB" in message
    assert "8 MiB" in message
    assert "32-expert" in message
    assert spawned == []
    # The refusal is a verdict on the config being asked to load, so nothing already running stops.
    assert stopped == []


def test_the_same_load_passes_once_the_window_holds_the_stream(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_profile(
        tmp_path, settings, shard_count=8, shard_mib=1
    )
    settings.backends.llama_cpp_sharded.shard_window_mib = 8
    monkeypatch.setattr(FREE_RAM, lambda: SimpleNamespace(available=30 * GIB))
    verdict = asyncio.run(backend._window_admission(manifest_file, manifest))
    assert verdict.state == "ok"
    assert verdict.profile_kind == "moe"
    assert verdict.expert_count == 32


def test_a_dense_core_with_a_small_window_is_only_warned_about(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_profile(
        tmp_path, settings, shard_count=8, shard_mib=1, pairs=DENSE_PAIRS, architecture="llama"
    )
    settings.backends.llama_cpp_sharded.shard_window_mib = 4
    monkeypatch.setattr(FREE_RAM, lambda: SimpleNamespace(available=30 * GIB))
    verdict = asyncio.run(backend._window_admission(manifest_file, manifest))
    assert verdict.state == "ok"
    assert verdict.profile_kind == "dense"


def test_status_reports_the_verdict_and_its_numbers(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_profile(
        tmp_path, settings, shard_count=8, shard_mib=1, pairs=DENSE_PAIRS, architecture="llama"
    )
    settings.backends.llama_cpp_sharded.shard_window_mib = 11_264
    _running(backend, manifest_file, manifest, monkeypatch, 30 * GIB)
    status = asyncio.run(backend.shard_status())
    assert status["admission_state"] == "ok"
    assert status["admission"]["profile_kind"] == "dense"
    assert status["admission"]["window_bytes"] == 11_264 * MIB
    assert status["admission"]["stream_bytes"] == 8 * MIB
    assert status["admission"]["reserve_bytes"] == 2 * GIB
    assert status["admission_label"] == ""


def test_status_reports_a_refused_verdict_for_the_loaded_model(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_profile(tmp_path, settings)
    settings.backends.llama_cpp_sharded.shard_window_mib = 4
    _running(backend, manifest_file, manifest, monkeypatch, 30 * GIB)
    status = asyncio.run(backend.shard_status())
    assert status["admission_state"] == "refused"
    assert status["admission"]["shortfall_bytes"] == 4 * MIB
    assert status["admission_label"] == "window 4 MiB below 8 MiB MoE stream"


def test_status_reports_page_pressure_with_live_free_ram(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_profile(
        tmp_path, settings, shard_count=40, shard_mib=1, pairs=DENSE_PAIRS, architecture="llama"
    )
    settings.backends.llama_cpp_sharded.shard_window_mib = 11_264
    _running(backend, manifest_file, manifest, monkeypatch, 1 * GIB)
    status = asyncio.run(backend.shard_status())
    assert status["admission_state"] == "degraded"
    assert status["admission_label"] == (
        "stream 40 MiB + reserve 2,048 MiB above 1,024 MiB free"
    )
    # A degraded page-cache verdict is a label, not a fault: the runtime stays attached.
    assert status["runtime_attached"] is True
    assert not status.get("error")


def test_the_header_is_read_once_per_artifact_and_reused(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_profile(tmp_path, settings)
    reads: list[str] = []

    def fake_read(path, architecture=None, **kwargs):
        reads.append(str(path))
        return ExpertMetadata(True, 32, 4)

    monkeypatch.setattr(READER, fake_read)
    monkeypatch.setattr(FREE_RAM, lambda: SimpleNamespace(available=30 * GIB))
    for _ in range(4):
        asyncio.run(backend._window_admission(manifest_file, manifest))
    assert len(reads) == 1
    assert reads[0].endswith("model.gguf-00001-of-00009.gguf")


def test_a_changed_core_invalidates_the_cached_header(settings, tmp_path, monkeypatch):
    backend, manifest_file, manifest = write_profile(tmp_path, settings)
    reads: list[str] = []

    def fake_read(path, architecture=None, **kwargs):
        reads.append(str(path))
        return ExpertMetadata(True, 32, 4)

    monkeypatch.setattr(READER, fake_read)
    monkeypatch.setattr(FREE_RAM, lambda: SimpleNamespace(available=30 * GIB))
    asyncio.run(backend._window_admission(manifest_file, manifest))
    core = manifest_file.parent / manifest.core
    stat = core.stat()
    # Same size, new mtime: an artifact replaced in place must not inherit the old verdict.
    os.utime(core, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    asyncio.run(backend._window_admission(manifest_file, manifest))
    assert len(reads) == 2


def test_a_healthy_running_server_is_not_re_evaluated_by_a_request(
    settings, tmp_path, monkeypatch
):
    backend, manifest_file, manifest = write_profile(tmp_path, settings)
    settings.backends.llama_cpp_sharded.shard_window_mib = 11_264

    def fail_read(*args, **kwargs):
        raise AssertionError("a serving model must not be re-admitted by an ordinary request")

    monkeypatch.setattr(READER, fail_read)
    _running(backend, manifest_file, manifest, monkeypatch, 30 * GIB)
    asyncio.run(backend.preload(request()))
    assert backend._active_manifest == manifest


def test_admission_defaults_and_unknown_keys():
    config = ShardAdmissionSettings()
    assert config.refuse_moe_under_window is True
    assert config.report_page_pressure is True
    with pytest.raises(ValidationError):
        ShardAdmissionSettings(refuses_moe_under_window=True)


def test_admission_is_part_of_the_sharded_endpoint(settings):
    endpoint = settings.backends.llama_cpp_sharded
    assert endpoint.admission.refuse_moe_under_window is True
    assert endpoint.admission.report_page_pressure is True


def test_the_benchmark_snapshot_records_whether_the_window_passed():
    snapshot = ShardSnapshot.from_status(
        native_status(
            Path("model/manifest.json"),
            RuntimeShardManifest.model_validate(manifest_data()),
            window_bytes=6144 * MIB,
            admission_state="refused",
            admission={
                "expert_count": 32,
                "shortfall_bytes": 4790 * MIB,
                "over_commit_bytes": 6060 * MIB,
            },
        )
    )
    assert snapshot.admission_state == "refused"
    assert snapshot.expert_count == 32
    assert snapshot.admission_shortfall_bytes == 4790 * MIB
    assert snapshot.admission_over_commit_bytes == 6060 * MIB
