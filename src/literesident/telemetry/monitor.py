# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Non-blocking RAM and CPU sampling around one generation."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import psutil
from pydantic import BaseModel

from literesident.config import BYTES_PER_GB
from literesident.models.base import GenerationStats


def _gb(value: int) -> float:
    return value / BYTES_PER_GB


def _normalise_process_name(name: str) -> str:
    return name.casefold().removesuffix(".exe").strip()


@dataclass(frozen=True)
class SystemSnapshot:
    available_gb: float
    used_gb: float
    total_gb: float
    cpu_percent: float
    backend_rss_gb: float
    backend_process_count: int


def _backend_process_pids(rows: list[dict[str, Any]], root_names: set[str]) -> set[int]:
    children: dict[int, list[int]] = {}
    roots: list[int] = []
    for row in rows:
        pid = row.get("pid")
        parent_pid = row.get("ppid")
        if not isinstance(pid, int):
            continue
        if isinstance(parent_pid, int):
            children.setdefault(parent_pid, []).append(pid)
        if _normalise_process_name(str(row.get("name") or "")) in root_names:
            roots.append(pid)
    selected: set[int] = set()
    pending = list(roots)
    while pending:
        pid = pending.pop()
        if pid in selected:
            continue
        selected.add(pid)
        pending.extend(children.get(pid, ()))
    return selected


class GenerationMonitor:
    """Sample system metrics without putting blocking sleeps on the event loop."""

    def __init__(self, process_names: tuple[str, ...], sample_interval_ms: int) -> None:
        self._process_names = {_normalise_process_name(name) for name in process_names}
        self._interval_seconds = sample_interval_ms / 1000
        self._task: asyncio.Task[None] | None = None
        self._baseline: SystemSnapshot | None = None
        self._final: SystemSnapshot | None = None
        self._peak_backend_rss_gb = 0.0
        self._peak_cpu_percent = 0.0
        self._minimum_available_gb: float | None = None
        self._stats: GenerationStats | None = None
        psutil.cpu_percent(interval=None)

    async def __aenter__(self) -> "GenerationMonitor":
        self._absorb(self._sample())
        if self._interval_seconds > 0:
            self._task = asyncio.create_task(self._sample_loop())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        snapshot = self._sample()
        self._absorb(snapshot)
        self._final = snapshot
        if self._stats is not None:
            self.apply(self._stats)

    def track_stats(self, stats: GenerationStats) -> None:
        self._stats = stats
        self.apply(stats)

    def apply(self, stats: GenerationStats) -> None:
        final = self._final or self._baseline
        sampled_rss = final.backend_rss_gb if final and final.backend_process_count else None
        stats.backend_rss_gb = (
            sampled_rss if sampled_rss is not None else stats.backend_rss_gb or 0.0
        )
        stats.peak_backend_rss_gb = max(
            self._peak_backend_rss_gb, stats.peak_backend_rss_gb or 0.0
        )
        stats.system_available_before_gb = (
            self._baseline.available_gb if self._baseline is not None else None
        )
        stats.system_available_gb = final.available_gb if final is not None else None
        stats.peak_cpu_percent = self._peak_cpu_percent

    def _sample(self) -> SystemSnapshot:
        memory = psutil.virtual_memory()
        rows: list[dict[str, Any]] = []
        for process in psutil.process_iter(["pid", "ppid", "name", "memory_info"]):
            try:
                rows.append(process.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        backend_pids = _backend_process_pids(rows, self._process_names)
        backend_rss = sum(
            row["memory_info"].rss
            for row in rows
            if row.get("pid") in backend_pids and row.get("memory_info") is not None
        )
        return SystemSnapshot(
            available_gb=_gb(memory.available),
            used_gb=_gb(memory.used),
            total_gb=_gb(memory.total),
            cpu_percent=float(psutil.cpu_percent(interval=None)),
            backend_rss_gb=_gb(backend_rss),
            backend_process_count=len(backend_pids),
        )

    def _absorb(self, snapshot: SystemSnapshot) -> None:
        if self._baseline is None:
            self._baseline = snapshot
        self._peak_backend_rss_gb = max(self._peak_backend_rss_gb, snapshot.backend_rss_gb)
        self._peak_cpu_percent = max(self._peak_cpu_percent, snapshot.cpu_percent)
        self._minimum_available_gb = (
            snapshot.available_gb
            if self._minimum_available_gb is None
            else min(self._minimum_available_gb, snapshot.available_gb)
        )

    async def _sample_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_seconds)
            self._absorb(self._sample())


class RamSnapshot(BaseModel):
    total_gb: float
    available_gb: float
    used_gb: float
    utilization_percent: float


def ram_snapshot() -> RamSnapshot:
    memory = psutil.virtual_memory()
    return RamSnapshot(
        total_gb=_gb(memory.total),
        available_gb=_gb(memory.available),
        used_gb=_gb(memory.used),
        utilization_percent=memory.percent,
    )
