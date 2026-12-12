# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Sequential post-load warming of runtime shard sidecars.

The pass exists to be measured, not to be believed. Reading the whole artifact before the load was
already tried on this host and lost: 546.97 s to read 21.79 GiB, first token at ~615 s against 268 s
without the prefetch (docs/model_sharding.md). What is different here is the position - the model is
loaded and serving when the pass runs, so it trades wall-clock before the first reply for pages
the decode path would otherwise fetch at 40.7 MiB/s one 477 MiB shard at a time.

It therefore skips itself whenever the cache probe reports warm, whenever free RAM cannot hold the
bytes it is about to read, and whenever it is not switched on. A failure here never fails a load.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from literesident.config import BYTES_PER_GB


def _probe_api():
    """Import the cache probe on call rather than at module scope.

    ``literesident.performance/__init__`` eagerly imports ``context_optimizer``, which imports
    ``literesident.memory.rolling_memory``, which imports ``literesident.models.base`` and so runs
    ``models/__init__`` - the package that imports this module. A module-scope import here closes
    that ring and makes the import order of the whole app fatal.
    """
    from literesident.performance import cache_probe as module

    return module

BYTES_PER_MIB = 1024 * 1024


class WarmupState(StrEnum):
    RUNNING = "running"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WarmupProgress:
    """Live, pollable view of one warming pass."""

    state: WarmupState = WarmupState.RUNNING
    bytes_total: int = 0
    bytes_done: int = 0
    files_total: int = 0
    files_done: int = 0
    current_file: str | None = None
    chunk_bytes: int = 0
    started_at: float = field(default_factory=time.monotonic)
    seconds: float = 0.0
    reason: str | None = None
    error: str | None = None
    probe_mib_per_s: float | None = None
    free_ram_gb: float | None = None
    disabled: bool = False

    @property
    def fraction(self) -> float | None:
        if self.bytes_total <= 0:
            return None
        return min(1.0, self.bytes_done / self.bytes_total)

    @property
    def is_running(self) -> bool:
        return self.state is WarmupState.RUNNING

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "bytes_total": self.bytes_total,
            "bytes_done": self.bytes_done,
            "files_total": self.files_total,
            "files_done": self.files_done,
            "current_file": self.current_file,
            "chunk_bytes": self.chunk_bytes,
            "fraction": None if self.fraction is None else round(self.fraction, 4),
            "seconds": round(self.seconds, 2),
            "reason": self.reason,
            "error": self.error,
            "probe_mib_per_s": self.probe_mib_per_s,
            "free_ram_gb": self.free_ram_gb,
            "disabled": self.disabled,
        }


def sidecar_bytes(paths: Sequence[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def read_pass(
    paths: Sequence[Path],
    progress: WarmupProgress,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> WarmupProgress:
    """Read each shard start-to-end so the OS caches it. Blocking; call from a worker thread."""
    for path in paths:
        if should_stop is not None and should_stop():
            progress.state = WarmupState.CANCELLED
            progress.reason = "cancelled by the operator or a newer request"
            return progress
        progress.current_file = path.name
        try:
            with path.open("rb") as stream:
                while chunk := stream.read(progress.chunk_bytes):
                    progress.bytes_done += len(chunk)
                    if should_stop is not None and should_stop():
                        progress.state = WarmupState.CANCELLED
                        progress.reason = "cancelled mid-shard"
                        return progress
        except OSError as exc:
            progress.state = WarmupState.FAILED
            progress.error = f"{type(exc).__name__}: {exc}"
            progress.current_file = path.name
            return progress
        progress.files_done += 1
    progress.state = WarmupState.DONE
    progress.current_file = None
    return progress


async def warm_shards(
    paths: Sequence[Path],
    *,
    chunk_bytes: int,
    manifest_file: Path | None = None,
    progress: WarmupProgress | None = None,
    skip_when_warm: bool = True,
    require_free_ram: bool = True,
    cold_threshold_mib_per_s: float = 450.0,
    probe_samples: int = 4,
    probe_chunk_mib: int = 2,
    clock: Callable[[], float] = time.monotonic,
    should_stop: Callable[[], bool] | None = None,
) -> WarmupProgress:
    """Run the warming pass, or explain in one line why it is not worth running.

    Pass ``progress`` to keep polling the same object the pass is writing into; a caller that wants
    a one-shot result can leave it out.
    """
    if progress is None:
        progress = WarmupProgress(chunk_bytes=max(1, chunk_bytes), files_total=len(paths))
    progress.bytes_total = sidecar_bytes(paths)
    if not paths:
        progress.state = WarmupState.SKIPPED
        progress.reason = "no stream shards to warm"
        progress.seconds = 0.0
        return progress

    if skip_when_warm or require_free_ram:
        if manifest_file is None:
            progress.reason = "cache state unknown: no manifest to probe"
        else:
            api = _probe_api()
            try:
                probe = await asyncio.to_thread(
                    api.probe_cache,
                    manifest_file,
                    samples=probe_samples,
                    chunk_mib=probe_chunk_mib,
                    threshold_mib_per_s=cold_threshold_mib_per_s,
                )
            except Exception as exc:
                progress.state = WarmupState.FAILED
                progress.error = f"probe: {type(exc).__name__}: {exc}"
                progress.seconds = clock() - progress.started_at
                return progress
            progress.probe_mib_per_s = probe.mib_per_s
            progress.free_ram_gb = probe.free_ram_gb
            if skip_when_warm and probe.state is api.CacheState.WARM:
                progress.state = WarmupState.SKIPPED
                progress.reason = f"cache already warm ({probe.mib_per_s} MiB/s probe read)"
                progress.seconds = clock() - progress.started_at
                return progress
            if require_free_ram:
                free_bytes = int((probe.free_ram_gb or 0.0) * BYTES_PER_GB)
                if free_bytes < progress.bytes_total:
                    progress.state = WarmupState.SKIPPED
                    progress.reason = (
                        f"free RAM {probe.free_ram_gb:.2f} GiB is below the "
                        f"{progress.bytes_total / BYTES_PER_GB:.2f} GiB this pass reads, "
                        "so the pages would be evicted before the first reply"
                    )
                    progress.seconds = clock() - progress.started_at
                    return progress
            progress.reason = None

    started = clock()
    try:
        # A worker thread, not the loop: on a 40.7 MiB/s volume a pass over a 10 GiB stream runs for
        # minutes, and the status poll that reports its progress must stay responsive.
        await asyncio.to_thread(read_pass, paths, progress, should_stop=should_stop)
    except Exception as exc:  # a warming pass must never fail the load it follows
        progress.state = WarmupState.FAILED
        progress.error = f"{type(exc).__name__}: {exc}"
    progress.seconds = clock() - started
    return progress


def disabled_progress() -> WarmupProgress:
    progress = WarmupProgress(state=WarmupState.SKIPPED, disabled=True)
    progress.reason = "warming is disabled in configuration"
    return progress


def shard_paths_for(manifest_file: Path | None) -> list[Path]:
    """Absolute sidecar paths in manifest order, or an empty list when nothing is known."""
    if manifest_file is None:
        return []
    return list(_probe_api().stream_shard_paths(manifest_file))


def describe_progress(progress: WarmupProgress | None) -> str:
    if progress is None:
        return ""
    if progress.state is WarmupState.RUNNING:
        pct = "" if progress.fraction is None else f" {int(progress.fraction * 100)}%"
        return f"warming {progress.files_done}/{progress.files_total} shards{pct}"
    if progress.state is WarmupState.DONE:
        return f"warmed {progress.bytes_done // BYTES_PER_MIB:,} MiB in {progress.seconds:.1f} s"
    if progress.state is WarmupState.CANCELLED:
        return f"warming stopped after {progress.bytes_done // BYTES_PER_MIB:,} MiB"
    if progress.state is WarmupState.FAILED:
        return f"warming failed: {progress.error or progress.reason or 'unknown error'}"
    return f"warming skipped: {progress.reason or progress.error or progress.state.value}"


__all__ = [
    "WarmupProgress",
    "WarmupState",
    "describe_progress",
    "disabled_progress",
    "read_pass",
    "shard_paths_for",
    "sidecar_bytes",
    "warm_shards",
]
