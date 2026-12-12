# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Prompt-free shard cache, memory, and latency telemetry."""

from collections import deque
from dataclasses import dataclass, field
from math import ceil

from pydantic import BaseModel, ConfigDict


class ShardTelemetrySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requests: int = 0
    hits: int = 0
    cold_misses: int = 0
    eviction_misses: int = 0
    dependency_misses: int = 0
    loads: int = 0
    load_failures: int = 0
    load_time_s: float = 0.0
    logical_bytes: int = 0
    actual_bytes_read: int = 0
    mmap_bytes: int = 0
    prefetch_attempts: int = 0
    prefetch_hits: int = 0
    prefetch_misses: int = 0
    request_prefetch_hits: int = 0
    requests_with_prefetch: int = 0
    ram_pressure_events: int = 0
    ram_pressure_duration_s: float = 0.0
    ram_pressure_requests: int = 0
    evictions: int = 0
    affinity_evictions: int = 0
    rejected_admissions: int = 0
    active_lease_evictions: int = 0
    budget_violations: int = 0
    active_shard_bytes: int = 0
    mmap_resident_bytes: int = 0
    reserved_kv_bytes: int = 0
    scratch_bytes: int = 0
    external_loaded_model_bytes: int | None = None
    accounted_bytes: int = 0
    peak_accounted_bytes: int = 0
    ram_budget_bytes: int = 0
    cached_shards: int = 0
    pinned_shards: int = 0
    p50_latency_s: float | None = None
    p95_latency_s: float | None = None
    mean_tokens_per_second: float | None = None

    @property
    def prefetch_precision(self) -> float | None:
        if not self.prefetch_attempts:
            return None
        return self.prefetch_hits / self.prefetch_attempts

    @property
    def request_prefetch_hit_rate(self) -> float | None:
        if not self.requests_with_prefetch:
            return None
        return self.request_prefetch_hits / self.requests_with_prefetch

    @property
    def ram_pressure_request_rate(self) -> float | None:
        if not self.requests:
            return None
        return self.ram_pressure_requests / self.requests


@dataclass
class ShardTelemetry:
    requests: int = 0
    hits: int = 0
    cold_misses: int = 0
    eviction_misses: int = 0
    dependency_misses: int = 0
    loads: int = 0
    load_failures: int = 0
    load_time_s: float = 0.0
    logical_bytes: int = 0
    actual_bytes_read: int = 0
    mmap_bytes: int = 0
    prefetch_attempts: int = 0
    prefetch_hits: int = 0
    prefetch_misses: int = 0
    request_prefetch_hits: int = 0
    requests_with_prefetch: int = 0
    ram_pressure_events: int = 0
    ram_pressure_duration_s: float = 0.0
    ram_pressure_requests: int = 0
    evictions: int = 0
    affinity_evictions: int = 0
    rejected_admissions: int = 0
    active_lease_evictions: int = 0
    budget_violations: int = 0
    active_shard_bytes: int = 0
    mmap_resident_bytes: int = 0
    reserved_kv_bytes: int = 0
    scratch_bytes: int = 0
    external_loaded_model_bytes: int | None = None
    peak_accounted_bytes: int = 0
    _latencies: deque[float] = field(default_factory=lambda: deque(maxlen=10_000))
    _throughput: deque[float] = field(default_factory=lambda: deque(maxlen=10_000))
    _pressure_started: float | None = None

    @property
    def accounted_bytes(self) -> int:
        external = self.external_loaded_model_bytes or 0
        return (
            self.active_shard_bytes
            + self.mmap_resident_bytes
            + self.reserved_kv_bytes
            + self.scratch_bytes
            + external
        )

    def update_peak(self, budget_bytes: int) -> None:
        accounted = self.accounted_bytes
        self.peak_accounted_bytes = max(self.peak_accounted_bytes, accounted)
        if accounted > budget_bytes:
            self.budget_violations += 1

    def snapshot(
        self,
        *,
        ram_budget_bytes: int,
        cached_shards: int,
        pinned_shards: int,
    ) -> ShardTelemetrySnapshot:
        latencies = sorted(self._latencies)
        throughput = list(self._throughput)

        def percentile(fraction: float) -> float | None:
            if not latencies:
                return None
            index = max(0, ceil(len(latencies) * fraction) - 1)
            return latencies[index]

        return ShardTelemetrySnapshot(
            requests=self.requests,
            hits=self.hits,
            cold_misses=self.cold_misses,
            eviction_misses=self.eviction_misses,
            dependency_misses=self.dependency_misses,
            loads=self.loads,
            load_failures=self.load_failures,
            load_time_s=self.load_time_s,
            logical_bytes=self.logical_bytes,
            actual_bytes_read=self.actual_bytes_read,
            mmap_bytes=self.mmap_bytes,
            prefetch_attempts=self.prefetch_attempts,
            prefetch_hits=self.prefetch_hits,
            prefetch_misses=self.prefetch_misses,
            request_prefetch_hits=self.request_prefetch_hits,
            requests_with_prefetch=self.requests_with_prefetch,
            ram_pressure_events=self.ram_pressure_events,
            ram_pressure_duration_s=self.ram_pressure_duration_s,
            ram_pressure_requests=self.ram_pressure_requests,
            evictions=self.evictions,
            affinity_evictions=self.affinity_evictions,
            rejected_admissions=self.rejected_admissions,
            active_lease_evictions=self.active_lease_evictions,
            budget_violations=self.budget_violations,
            active_shard_bytes=self.active_shard_bytes,
            mmap_resident_bytes=self.mmap_resident_bytes,
            reserved_kv_bytes=self.reserved_kv_bytes,
            scratch_bytes=self.scratch_bytes,
            external_loaded_model_bytes=self.external_loaded_model_bytes,
            accounted_bytes=self.accounted_bytes,
            peak_accounted_bytes=self.peak_accounted_bytes,
            ram_budget_bytes=ram_budget_bytes,
            cached_shards=cached_shards,
            pinned_shards=pinned_shards,
            p50_latency_s=percentile(0.50),
            p95_latency_s=percentile(0.95),
            mean_tokens_per_second=(sum(throughput) / len(throughput) if throughput else None),
        )
