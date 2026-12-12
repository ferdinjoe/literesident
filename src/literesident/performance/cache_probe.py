# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Label a measured run by the page-cache state its shard bytes were in.

Two measured numbers on this host make the case: the artifact volume streams at
40.7 MiB/s when cold and the same bytes come back at about 4,880 MiB/s once the OS
page cache holds them (docs/model_sharding.md, "CPU tuning sweep - 2026-12-07"). That
120x span is wider than any llama.cpp spawn flag measured here, so a warm run and a
cold run are not comparable evidence even when every other argument matches. The probe
times a small bounded read of the stream sidecars so each benchmark run can be labelled,
and the report then splits by label instead of averaging across it.

The probe is read-only apart from the page cache it touches. It reads a few MiB per run,
which is recorded in its own notes rather than hidden.
"""

import json
import time
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path

import psutil
from pydantic import BaseModel, ConfigDict

from literesident.config import BYTES_PER_GB

MIB = 1024 * 1024

# Calibrated against this host's two observed states: 40.7 MiB/s cold volume reads
# against ~4,880 MiB/s cached reads. The states sit an order of magnitude either side of
# any value in this band, so the exact figure is not sensitive.
COLD_THRESHOLD_MIB_PER_S = 450.0


class CacheState(StrEnum):
    COLD = "cold"
    WARM = "warm"
    UNKNOWN = "unknown"


def classify_cache_state(
    mib_per_s: float | None,
    threshold_mib_per_s: float = COLD_THRESHOLD_MIB_PER_S,
) -> CacheState:
    """Map a measured read rate onto a cache state.

    ``unknown`` is a real answer: a probe that read nothing, read too slowly to time, or
    found no sidecars must not silently claim a state the run may not have had.
    """
    if mib_per_s is None or mib_per_s <= 0:
        return CacheState.UNKNOWN
    return CacheState.WARM if mib_per_s >= threshold_mib_per_s else CacheState.COLD


def stream_shard_paths(manifest_file: Path) -> list[Path]:
    """Return existing streamable sidecars listed by a runtime shard manifest.

    Deliberately lenient and stdlib-only: a profiling probe must never turn a malformed
    manifest into a failed benchmark, and importing the backend's pydantic model here
    would drag the whole sharded runtime into the performance package. Unreadable
    manifests and unsafe paths yield nothing, which the caller reports as ``unknown``.
    """
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, list):
        return []
    directory = manifest_file.parent
    paths: list[Path] = []
    for item in files:
        if not isinstance(item, dict) or not item.get("streamable"):
            continue
        relative = item.get("path")
        if not isinstance(relative, str) or not relative:
            continue
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            continue
        resolved = directory / candidate
        if resolved.is_file():
            paths.append(resolved)
    return paths


class CacheProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    state: CacheState = CacheState.UNKNOWN
    mib_per_s: float | None = None
    seconds: float = 0.0
    bytes_read: int = 0
    chunk_bytes: int = 0
    files_sampled: int = 0
    files_available: int = 0
    threshold_mib_per_s: float = COLD_THRESHOLD_MIB_PER_S
    free_ram_gb: float | None = None
    notes: tuple[str, ...] = ()

    @property
    def probe_bytes_mib(self) -> float:
        return self.bytes_read / MIB


def spread_indexes(count: int, samples: int) -> tuple[int, ...]:
    """Pick ``samples`` indexes spread evenly over ``count`` items, ascending, unique."""
    if count <= 0 or samples <= 0:
        return ()
    if samples >= count:
        return tuple(range(count))
    return tuple(index * count // samples for index in range(samples))


def _read_chunk(path: Path, chunk_bytes: int) -> int:
    """Read ``chunk_bytes`` from inside a sidecar and discard them.

    The offset is a quarter into the file: the GGUF header and tensor-info arrays sit at
    the front, so a mid-file read touches the data section the loader actually streams.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(min(size // 4, max(0, size - chunk_bytes)))
            remaining = chunk_bytes
            read = 0
            while remaining > 0:
                block = handle.read(min(remaining, MIB))
                if not block:
                    break
                read += len(block)
                remaining -= len(block)
        return read
    except OSError:
        return 0


def _free_ram_gb() -> float | None:
    try:
        return psutil.virtual_memory().available / BYTES_PER_GB
    except (AttributeError, NotImplementedError, OSError):
        return None


def probe_paths(
    paths: Sequence[Path],
    *,
    samples: int = 4,
    chunk_mib: int = 2,
    threshold_mib_per_s: float = COLD_THRESHOLD_MIB_PER_S,
    clock: Callable[[], float] = time.perf_counter,
    free_ram: Callable[[], float | None] = _free_ram_gb,
    origin: str = "the probe file list",
) -> CacheProbeResult:
    """Label a run by the cache state of an arbitrary file list.

    The manifest-shaped variant, :func:`probe_cache`, is this function with the sidecar
    lookup in front of it. Cross-engine benchmarking needs the same cold/warm label for
    weights this project did not shard, so the file list is the input rather than a manifest.
    """
    available = len(paths)
    chunk_bytes = max(1, chunk_mib) * MIB
    selected = tuple(paths[index] for index in spread_indexes(available, samples))
    started = clock()
    bytes_read = sum(_read_chunk(path, chunk_bytes) for path in selected)
    seconds = max(0.0, clock() - started)
    rate = bytes_read / MIB / seconds if bytes_read and seconds > 0 else None
    state = classify_cache_state(rate, threshold_mib_per_s)
    notes = [
        f"probe read {bytes_read / MIB:.1f} MiB of {len(selected)} file(s); "
        "those bytes are now in the page cache",
    ]
    if not paths:
        notes.append(f"{origin} names no readable file, so the cache state is unmeasured")
    elif not bytes_read:
        notes.append("the probe read no bytes, so the cache state is unmeasured")
    elif state is CacheState.WARM:
        notes.append(
            f"weights are cached (~{rate:.0f} MiB/s): this run measures the byte path "
            "from RAM, not from the volume"
        )
    elif state is CacheState.COLD:
        notes.append(
            f"weights are not cached (~{rate:.0f} MiB/s): the volume is in the read path"
        )
    else:
        notes.append("the probe read bytes faster than the clock could time them")
    return CacheProbeResult(
        state=state,
        mib_per_s=rate,
        seconds=seconds,
        bytes_read=bytes_read,
        chunk_bytes=max(1, chunk_mib) * MIB,
        files_sampled=len(selected),
        files_available=available,
        threshold_mib_per_s=threshold_mib_per_s,
        free_ram_gb=free_ram(),
        notes=tuple(notes),
    )


def probe_cache(
    manifest_file: Path | None,
    *,
    samples: int = 4,
    chunk_mib: int = 2,
    threshold_mib_per_s: float = COLD_THRESHOLD_MIB_PER_S,
    clock: Callable[[], float] = time.perf_counter,
    free_ram: Callable[[], float | None] = _free_ram_gb,
) -> CacheProbeResult:
    """Time a bounded sequential read of the stream sidecars and classify it.

    Synchronous by design; async callers use ``asyncio.to_thread``.

    The clock is ``perf_counter`` rather than ``monotonic`` on purpose: Windows backs
    ``monotonic`` with ``GetTickCount64`` at a 15.6 ms resolution, and a cached sidecar
    read finishes in well under one tick, which would leave every warm run — the exact
    runs this probe exists to separate — labelled with an untimed rate.
    """
    chunk_bytes = max(1, chunk_mib) * MIB
    if manifest_file is None:
        return CacheProbeResult(
            chunk_bytes=chunk_bytes,
            threshold_mib_per_s=threshold_mib_per_s,
            free_ram_gb=free_ram(),
            notes=("no runtime shard manifest is known, so the cache state is unmeasured",),
        )
    paths = stream_shard_paths(manifest_file)
    result = probe_paths(
        paths,
        samples=samples,
        chunk_mib=chunk_mib,
        threshold_mib_per_s=threshold_mib_per_s,
        clock=clock,
        free_ram=free_ram,
        origin=f"manifest {manifest_file}",
    )
    if paths or not result.notes:
        return result
    # A manifest with no sidecars is a different failure from an empty file list, and the
    # original wording is the one the sharded runtime's callers expect to read.
    return result.model_copy(
        update={
            "notes": result.notes
            + (f"manifest {manifest_file} lists no readable streamable sidecars",)
        }
    )


def describe_states(runs: Sequence[CacheState | str]) -> str:
    """One-line summary of which states a set of runs covers, for report notes."""
    if not runs:
        return "no measured runs"
    counts: dict[str, int] = {}
    for state in runs:
        counts[str(state)] = counts.get(str(state), 0) + 1
    return ", ".join(f"{count} {state}" for state, count in sorted(counts.items()))
