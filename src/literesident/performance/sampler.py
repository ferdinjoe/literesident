# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Per-generation resource sampling with explicit unavailable measurements.

The sampler records what the operating system actually exposes: per-core CPU
utilisation, CPU frequency, system RAM, backend process RSS, and backend process
I/O counters.  It never estimates a counter that the runtime does not report.
Unavailable values stay ``None`` so a report can say "not measured" instead of
inventing a number.
"""

import asyncio
import time
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict

from literesident.config import BYTES_PER_GB
from literesident.performance.clock import ProcessorPerformanceCounter
from literesident.telemetry.monitor import _backend_process_pids


def _gb(value: int | float) -> float:
    return value / BYTES_PER_GB


class SamplerSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    duration_s: float
    sample_count: int
    mean_cpu_percent: float | None = None
    peak_cpu_percent: float | None = None
    per_core_mean_percent: tuple[float, ...] = ()
    per_core_peak_percent: tuple[float, ...] = ()
    mean_frequency_mhz: float | None = None
    min_frequency_mhz: float | None = None
    max_frequency_mhz: float | None = None
    frequency_drop_fraction: float | None = None
    frequency_source: str | None = None
    mean_processor_performance_percent: float | None = None
    min_processor_performance_percent: float | None = None
    thermal_sensor_available: bool = False
    thermal_sensors: tuple[str, ...] = ()
    baseline_backend_rss_gb: float | None = None
    peak_backend_rss_gb: float | None = None
    min_available_ram_gb: float | None = None
    mean_available_ram_gb: float | None = None
    process_read_bytes: int | None = None
    process_write_bytes: int | None = None
    read_bytes_per_generated_token: float | None = None
    notes: tuple[str, ...] = ()


class _IoSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    read_bytes: int = 0
    write_bytes: int = 0


class _Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_s: float
    cpu_percent: float
    per_core_percent: tuple[float, ...]
    frequency_mhz: float | None
    processor_performance_percent: float | None = None
    available_ram_gb: float
    backend_rss_gb: float
    io: _IoSnapshot


def _probe_thermal_sensors() -> tuple[str, ...]:
    try:
        sensors = psutil.sensors_temperatures()
    except (AttributeError, NotImplementedError, OSError):
        return ()
    return tuple(
        f"{group}:{entry.label or 'sensor'}"
        for group, entries in (sensors or {}).items()
        for entry in entries
    )


def _frequency_mhz() -> float | None:
    try:
        frequency = psutil.cpu_freq(percpu=False)
    except (AttributeError, NotImplementedError, OSError):
        return None
    if frequency is None or not frequency.current:
        return None
    return float(frequency.current)


def _drop_fraction(values: Sequence[float]) -> float | None:
    high = max(values)
    if high <= 0:
        return None
    drop = max(0.0, (high - min(values)) / high)
    return 0.0 if drop < 0.02 else drop


class ResourceSampler:
    """Sample CPU, RAM, and backend I/O around one generation call."""

    def __init__(
        self,
        process_names: tuple[str, ...],
        sample_interval_ms: int,
        clock: ProcessorPerformanceCounter | None = None,
    ) -> None:
        self._process_names = {
            name.casefold().removesuffix(".exe").strip()
            for name in process_names
            if name.strip()
        }
        self._interval_seconds = sample_interval_ms / 1000
        self._task: asyncio.Task[None] | None = None
        self._samples: list[_Sample] = []
        self._baseline_io: dict[int, _IoSnapshot] = {}
        self._final_io: dict[int, _IoSnapshot] = {}
        self._started_at = 0.0
        self._stopped_at = 0.0
        self._thermal_sensors = _probe_thermal_sensors()
        self._own_clock = clock is None
        self._clock = clock if clock is not None else ProcessorPerformanceCounter()
        # Prime psutil's internal counters so the first sample is a real interval.
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)

    async def __aenter__(self) -> "ResourceSampler":
        self._started_at = time.monotonic()
        first = await asyncio.to_thread(self._take_sample)
        self._baseline_io = self._read_io()
        if first is not None:
            self._samples.append(first)
        if self._interval_seconds > 0:
            self._task = asyncio.create_task(self._sample_loop())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        final = await asyncio.to_thread(self._take_sample)
        self._final_io = self._read_io()
        if final is not None:
            self._samples.append(final)
        self._stopped_at = time.monotonic()
        if self._own_clock:
            self._clock.close()

    async def _sample_loop(self) -> None:
        while True:
            await asyncio.sleep(self._interval_seconds)
            sample = await asyncio.to_thread(self._take_sample)
            if sample is not None:
                self._samples.append(sample)

    def _backend_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for process in psutil.process_iter(["pid", "ppid", "name", "memory_info"]):
            try:
                rows.append(process.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return rows

    def _read_io(self) -> dict[int, _IoSnapshot]:
        rows = self._backend_rows()
        pids = _backend_process_pids(rows, self._process_names)
        snapshot: dict[int, _IoSnapshot] = {}
        for pid in pids:
            try:
                counters = psutil.Process(pid).io_counters()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue
            snapshot[pid] = _IoSnapshot(
                read_bytes=int(counters.read_bytes),
                write_bytes=int(counters.write_bytes),
            )
        return snapshot

    def _take_sample(self) -> _Sample | None:
        rows = self._backend_rows()
        pids = _backend_process_pids(rows, self._process_names)
        rss = sum(
            row["memory_info"].rss
            for row in rows
            if row.get("pid") in pids and row.get("memory_info") is not None
        )
        per_core = tuple(
            float(value) for value in psutil.cpu_percent(interval=None, percpu=True)
        )
        cpu = (
            sum(per_core) / len(per_core)
            if per_core
            else float(psutil.cpu_percent(interval=None))
        )
        io = _IoSnapshot()
        for pid in pids:
            try:
                counters = psutil.Process(pid).io_counters()
            except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
                continue
            io = _IoSnapshot(
                read_bytes=io.read_bytes + int(counters.read_bytes),
                write_bytes=io.write_bytes + int(counters.write_bytes),
            )
        return _Sample(
            timestamp_s=time.monotonic() - self._started_at,
            cpu_percent=cpu,
            per_core_percent=per_core,
            frequency_mhz=_frequency_mhz(),
            processor_performance_percent=self._clock.read(),
            available_ram_gb=_gb(psutil.virtual_memory().available),
            backend_rss_gb=_gb(rss),
            io=io,
        )

    def _io_delta(self) -> tuple[int | None, int | None]:
        if not self._final_io:
            return None, None
        read_total = 0
        write_total = 0
        for pid, final in self._final_io.items():
            baseline = self._baseline_io.get(pid)
            read_total += max(0, final.read_bytes - (baseline.read_bytes if baseline else 0))
            write_total += max(0, final.write_bytes - (baseline.write_bytes if baseline else 0))
        return read_total, write_total

    def summary(self, generated_tokens: int | None = None) -> SamplerSummary:
        samples = self._samples
        notes: list[str] = []
        if not samples:
            return SamplerSummary(
                duration_s=0.0,
                sample_count=0,
                thermal_sensor_available=bool(self._thermal_sensors),
                thermal_sensors=self._thermal_sensors,
                notes=("no resource samples were captured",),
            )
        core_count = max(len(sample.per_core_percent) for sample in samples)
        if core_count == 0:
            per_core_mean: tuple[float, ...] = ()
            per_core_peak: tuple[float, ...] = ()
        else:
            per_core_mean = tuple(
                sum(
                    (
                        sample.per_core_percent[index]
                        if index < len(sample.per_core_percent)
                        else 0.0
                    )
                    for sample in samples
                )
                / len(samples)
                for index in range(core_count)
            )
            per_core_peak = tuple(
                max(
                    (
                        sample.per_core_percent[index]
                        if index < len(sample.per_core_percent)
                        else 0.0
                    )
                    for sample in samples
                )
                for index in range(core_count)
            )
        cpu_values = [sample.cpu_percent for sample in samples]
        frequencies = [
            sample.frequency_mhz for sample in samples if sample.frequency_mhz is not None
        ]
        performance = [
            sample.processor_performance_percent
            for sample in samples
            if sample.processor_performance_percent is not None
        ]
        drop: float | None = None
        source: str | None = None
        if frequencies:
            drop = _drop_fraction(frequencies)
            source = "psutil"
        rss_values = [sample.backend_rss_gb for sample in samples]
        available = [sample.available_ram_gb for sample in samples]
        read_bytes, write_bytes = self._io_delta()
        if not self._thermal_sensors:
            notes.append(
                "CPU temperature is not exposed on this platform; throttling is inferred "
                "from frequency loss only."
            )
        if read_bytes is not None:
            notes.append(
                "Process read/write bytes come from OS I/O counters for the backend process "
                "tree, not from whole-device SSD throughput."
            )
        if frequencies and drop == 0.0 and source == "psutil":
            notes.append("CPU frequency stayed within 2% of its observed maximum.")
        if performance and frequencies and (
            max(frequencies) - min(frequencies)
        ) <= max(1.0, 0.01 * max(frequencies)):
            notes.append(
                "psutil reported a static clock; processor performance is reported as "
                "a level against the nominal clock, not as a drop."
            )
        if performance:
            mean_performance = sum(performance) / len(performance)
            notes.append(
                f"Processor performance averaged {mean_performance:.0f}% of the nominal "
                f"clock (min {min(performance):.0f}%); absolute throughput scales with "
                "this clock state."
            )
        return SamplerSummary(
            duration_s=max(0.0, self._stopped_at - self._started_at),
            sample_count=len(samples),
            mean_cpu_percent=sum(cpu_values) / len(cpu_values),
            peak_cpu_percent=max(cpu_values),
            per_core_mean_percent=per_core_mean,
            per_core_peak_percent=per_core_peak,
            mean_frequency_mhz=(
                sum(frequencies) / len(frequencies) if frequencies else None
            ),
            min_frequency_mhz=min(frequencies) if frequencies else None,
            max_frequency_mhz=max(frequencies) if frequencies else None,
            frequency_drop_fraction=drop,
            frequency_source=source,
            mean_processor_performance_percent=(
                sum(performance) / len(performance) if performance else None
            ),
            min_processor_performance_percent=(min(performance) if performance else None),
            thermal_sensor_available=bool(self._thermal_sensors),
            thermal_sensors=self._thermal_sensors,
            baseline_backend_rss_gb=rss_values[0],
            peak_backend_rss_gb=max(rss_values),
            min_available_ram_gb=min(available),
            mean_available_ram_gb=sum(available) / len(available),
            process_read_bytes=read_bytes,
            process_write_bytes=write_bytes,
            read_bytes_per_generated_token=(
                read_bytes / generated_tokens
                if read_bytes is not None and generated_tokens
                else None
            ),
            notes=tuple(notes),
        )