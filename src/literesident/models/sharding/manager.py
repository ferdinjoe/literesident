# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""RAM-guarded shard leases, SSD/mmap caching, affinity, and prefetch."""

import asyncio
import hashlib
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import perf_counter
from uuid import uuid4

from literesident.models.sharding.manifest import ModelManifest, ShardCatalog, ShardSpec
from literesident.models.sharding.storage import ShardStorage, StoredShard
from literesident.models.sharding.telemetry import (
    ShardTelemetry,
    ShardTelemetrySnapshot,
)


class ShardAdmissionError(RuntimeError):
    pass


class ShardLoadError(RuntimeError):
    pass


class ShardPrefetchTimeout(RuntimeError):
    pass


@dataclass(frozen=True)
class ShardRequestPlan:
    model: str
    shard_ids: tuple[str, ...] = ()
    task_tags: tuple[str, ...] = ("inference",)
    context_tokens: int | None = None
    prompt_hash: str | None = None


@dataclass(frozen=True)
class PrefetchResult:
    accepted: bool
    requested: tuple[str, ...] = ()
    completed: tuple[str, ...] = ()
    timed_out: bool = False
    reason: str | None = None


@dataclass
class _CacheEntry:
    shard: ShardSpec
    stored: StoredShard
    last_used: float
    pins: int = 0
    task_uses: Counter[str] = field(default_factory=Counter)
    prefetch_tokens: set[str] = field(default_factory=set)

    @property
    def resident_bytes(self) -> int:
        return 0 if self.stored.mapped_bytes else self.shard.size_bytes


@dataclass
class _LoadFlight:
    task: asyncio.Task[None]
    reservation_token: str
    waiters: int = 0


class ShardLease:
    def __init__(self, request: "ShardLeaseSet", entry: _CacheEntry) -> None:
        self._request = request
        self.shard = entry.shard
        self._entry = entry
        self.active = True

    def read(self, offset: int = 0, size: int | None = None) -> bytes:
        if not self.active:
            raise RuntimeError(f"lease for {self.shard.id} is no longer active")
        return self._entry.stored.read(offset, size)


class ShardLeaseSet:
    def __init__(
        self,
        manager: "ModelShardManager",
        manifest: ModelManifest,
        *,
        request_id: str,
        task_tags: tuple[str, ...],
        context_tokens: int,
        prompt_hash: str | None,
    ) -> None:
        self.manager = manager
        self.manifest = manifest
        self.request_id = request_id
        self.task_tags = task_tags
        self.context_tokens = context_tokens
        self.prompt_hash = prompt_hash
        self.leases: dict[str, ShardLease] = {}
        self.started = perf_counter()
        self.released = False
        self.pressure_affected = False
        self.used_prefetch = False

    async def acquire(self, shard_ids: Iterable[str]) -> tuple[ShardLease, ...]:
        if self.released:
            raise RuntimeError("cannot acquire a shard after its request is released")
        ids = tuple(dict.fromkeys(shard_ids))
        await self.manager._acquire(self, ids)
        return tuple(self.leases[shard_id] for shard_id in ids)

    async def release(self) -> None:
        await self.manager._release_request(self)


LayerPlanner = Callable[
    [str, tuple[str, ...]], Awaitable[tuple[str, ...]]
]


class ModelShardManager:
    def __init__(
        self,
        catalog: ShardCatalog,
        storage: ShardStorage,
        *,
        ram_budget_bytes: int,
        min_free_bytes: int = 0,
        memory_available_bytes: Callable[[], int] | None = None,
        external_model_bytes: Callable[[], int | None] | None = None,
        max_concurrent_loads: int = 2,
        scratch_overhead_bytes: int = 0,
        pressure_threshold: float = 0.90,
        affinity_slots: int = 4,
        prefetch_max_bytes: int = 256 * 1024 * 1024,
        prefetch_deadline_s: float = 2.0,
    ) -> None:
        if ram_budget_bytes < 1 or min_free_bytes < 0 or scratch_overhead_bytes < 0:
            raise ValueError("RAM budget, free reserve, and scratch values are invalid")
        if max_concurrent_loads < 1 or affinity_slots < 0:
            raise ValueError("load concurrency and affinity slots must be non-negative")
        if not 0 < pressure_threshold <= 1:
            raise ValueError("pressure_threshold must be in (0, 1]")
        if prefetch_max_bytes < 0 or prefetch_deadline_s <= 0:
            raise ValueError("prefetch limits must be non-negative and its deadline positive")
        if memory_available_bytes is None:
            import psutil

            def memory_available_bytes() -> int:
                return psutil.virtual_memory().available
        self.catalog = catalog
        self.storage = storage
        self.ram_budget_bytes = ram_budget_bytes
        self.min_free_bytes = min_free_bytes
        self._memory_available_bytes = memory_available_bytes
        self._external_model_bytes = external_model_bytes or (lambda: 0)
        self._max_concurrent_loads = max_concurrent_loads
        self._scratch_overhead_bytes = scratch_overhead_bytes
        self._pressure_threshold = pressure_threshold
        self._affinity_slots = affinity_slots
        self._prefetch_max_bytes = prefetch_max_bytes
        self._prefetch_deadline_s = prefetch_deadline_s
        self._lock = asyncio.Lock()
        self._cache: dict[str, _CacheEntry] = {}
        self._inflight: dict[str, _LoadFlight] = {}
        self._reservations: dict[str, int] = {}
        self._evicted_ids: set[str] = set()
        self._prefetch_tokens: dict[str, str] = {}
        self._prefix_routes: dict[tuple[str, int, str], tuple[str, ...]] = {}
        self._active_requests: dict[str, ShardLeaseSet] = {}
        self._active_task_counts: Counter[str] = Counter()
        self._kv_requests: Counter[str] = Counter()
        self._load_slots = asyncio.Semaphore(max_concurrent_loads)
        self._closed = False
        self._telemetry = ShardTelemetry()
        self._external_loaded_model_bytes: int | None = None
        self._external_override_set = False
        self._external_override_value: int | None = None

    @asynccontextmanager
    async def request(
        self,
        model: str | ShardRequestPlan,
        shard_ids: Iterable[str] = (),
        *,
        task_tags: tuple[str, ...] = ("inference",),
        context_tokens: int | None = None,
        prompt_hash: str | None = None,
    ) -> AsyncIterator[ShardLeaseSet]:
        plan = model if isinstance(model, ShardRequestPlan) else ShardRequestPlan(
            model=model,
            shard_ids=tuple(shard_ids),
            task_tags=task_tags,
            context_tokens=context_tokens,
            prompt_hash=prompt_hash,
        )
        lease_set = await self.open_request(plan)
        try:
            yield lease_set
        finally:
            await lease_set.release()

    async def open_request(self, plan: ShardRequestPlan) -> ShardLeaseSet:
        manifest = self.catalog.get(plan.model)
        context_tokens = (
            manifest.context_tokens if plan.context_tokens is None else plan.context_tokens
        )
        if context_tokens < 1:
            raise ShardAdmissionError("context_tokens must be positive")
        if context_tokens > manifest.context_tokens:
            raise ShardAdmissionError(
                f"context {context_tokens} exceeds {manifest.name}'s "
                f"{manifest.context_tokens} limit"
            )
        tags = tuple(dict.fromkeys(plan.task_tags))
        async with self._lock:
            self._ensure_open_locked()
            self._update_pressure_locked()
            if not self._refresh_external_locked():
                raise self._reject_locked("external loaded-model RAM is unknown")
            if self._kv_requests[manifest.name] >= manifest.kv_profile.max_concurrency:
                raise self._reject_locked(
                    f"KV concurrency limit reached for {manifest.name}"
                )
            try:
                kv_bytes = manifest.kv_profile.fixed_bytes + (
                    manifest.kv_profile.bytes_per_token or 0
                ) * context_tokens
                if manifest.kv_profile.bytes_per_token is None:
                    raise ValueError("unknown bytes per token")
            except ValueError as exc:
                raise self._reject_locked(str(exc)) from exc
            if not self._evict_for_locked(kv_bytes, set()):
                raise self._reject_locked(
                    f"KV reservation of {kv_bytes} bytes exceeds the sharding RAM budget"
                )
            try:
                available = self._memory_available_bytes()
            except Exception as exc:
                raise self._reject_locked(f"system RAM is unavailable: {exc}") from exc
            if available < kv_bytes + self.min_free_bytes:
                raise self._reject_locked(
                    f"KV reservation would not preserve the {self.min_free_bytes}-byte free reserve"
                )
            lease_set = ShardLeaseSet(
                self,
                manifest,
                request_id=uuid4().hex,
                task_tags=tags,
                context_tokens=context_tokens,
                prompt_hash=plan.prompt_hash,
            )
            lease_set.pressure_affected = self._telemetry._pressure_started is not None
            self._active_requests[lease_set.request_id] = lease_set
            self._kv_requests[manifest.name] += 1
            self._telemetry.reserved_kv_bytes += kv_bytes
            self._telemetry.requests += 1
            for tag in tags:
                self._active_task_counts[tag] += 1
            self._update_peak_locked()
            self._update_pressure_locked()
        if plan.shard_ids:
            try:
                await lease_set.acquire(plan.shard_ids)
            except BaseException:
                await lease_set.release()
                raise
        return lease_set

    async def prefetch(
        self,
        model: str,
        shard_ids: Iterable[str],
        *,
        task_tags: tuple[str, ...] = ("inference",),
        deadline_s: float | None = None,
        prompt_hash: str | None = None,
        context_tokens: int | None = None,
    ) -> PrefetchResult:
        manifest = self.catalog.get(model)
        requested = tuple(dict.fromkeys(shard_ids))
        expanded = self._expand(manifest, requested)
        deadline = deadline_s or self._prefetch_deadline_s
        if deadline <= 0:
            raise ValueError("prefetch deadline must be positive")
        if context_tokens is not None and not 1 <= context_tokens <= manifest.context_tokens:
            raise ValueError("prefetch context_tokens is outside the model context limit")
        kv_headroom = 0
        if context_tokens is not None:
            if manifest.kv_profile.bytes_per_token is None:
                raise ShardAdmissionError("cannot prefetch with an unknown KV profile")
            kv_headroom = manifest.kv_profile.fixed_bytes + (
                manifest.kv_profile.bytes_per_token * context_tokens
            )
        tokens: dict[str, str] = {}
        reservations: dict[str, str] = {}
        async with self._lock:
            self._ensure_open_locked()
            if not self._prefetch_max_bytes:
                return PrefetchResult(False, requested, reason="prefetch is disabled")
            if not self._refresh_external_locked():
                self._telemetry.rejected_admissions += 1
                return PrefetchResult(False, requested, reason="external RAM is unknown")
            missing = [shard_id for shard_id in expanded if shard_id not in self._cache]
            additional = sum(
                self._shard_locked(shard_id).size_bytes + self._scratch_overhead_bytes
                for shard_id in missing
            )
            if additional > self._prefetch_max_bytes:
                self._telemetry.rejected_admissions += 1
                return PrefetchResult(False, requested, reason="prefetch byte ceiling exceeded")
            if not self._system_reserve_fits_locked(additional):
                self._telemetry.rejected_admissions += 1
                return PrefetchResult(
                    False,
                    requested,
                    reason="system free-RAM reserve would be exceeded",
                )
            if not self._evict_for_locked(additional + kv_headroom, set()):
                self._telemetry.rejected_admissions += 1
                return PrefetchResult(False, requested, reason="insufficient evictable RAM")
            for shard_id in expanded:
                token = uuid4().hex
                tokens[shard_id] = token
                self._prefetch_tokens[token] = shard_id
                self._telemetry.prefetch_attempts += 1
                entry = self._cache.get(shard_id)
                if entry is not None:
                    entry.prefetch_tokens.add(token)
                    entry.last_used = perf_counter()
                else:
                    size = self._shard_locked(shard_id).size_bytes + self._scratch_overhead_bytes
                    reservations[shard_id] = self._reserve_locked(size)
            if prompt_hash is not None:
                self._telemetry.requests_with_prefetch += 1
            self._update_peak_locked()
            self._update_pressure_locked()
        monotonic_deadline = perf_counter() + deadline
        tasks = [
            asyncio.create_task(
                self._prefetch_one(
                    shard_id,
                    tokens[shard_id],
                    reservations.get(shard_id),
                    max(0.0, monotonic_deadline - perf_counter()),
                )
            )
            for shard_id in expanded
        ]
        completed: list[str] = []
        if tasks:
            try:
                done, pending = await asyncio.wait(tasks, timeout=deadline)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            completed = [
                shard_id
                for shard_id, task in zip(expanded, tasks, strict=True)
                if task in done and not task.cancelled() and task.exception() is None
            ]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return PrefetchResult(
            accepted=True,
            requested=requested,
            completed=tuple(completed),
            timed_out=bool(tasks and len(completed) != len(tasks)),
        )

    def register_route(self, model: str, prompt_prefix: str, shard_ids: Iterable[str]) -> None:
        manifest = self.catalog.get(model)
        normalized = tuple(dict.fromkeys(shard_ids))
        self._expand(manifest, normalized)
        if not prompt_prefix:
            raise ValueError("prompt prefix cannot be empty")
        prefix_hash = hashlib.sha256(prompt_prefix.encode("utf-8")).hexdigest()
        self._prefix_routes[(manifest.name, len(prompt_prefix), prefix_hash)] = normalized

    async def prefetch_for_prompt(
        self,
        model: str,
        prompt: str,
        *,
        task_tags: tuple[str, ...] = ("inference",),
        deadline_s: float | None = None,
        context_tokens: int | None = None,
    ) -> PrefetchResult:
        manifest = self.catalog.get(model)
        candidates = [
            (length, shard_ids)
            for (candidate_model, length, prefix_hash), shard_ids in self._prefix_routes.items()
            if candidate_model == manifest.name
            and length <= len(prompt)
            and hashlib.sha256(prompt[:length].encode("utf-8")).hexdigest() == prefix_hash
        ]
        if not candidates:
            return PrefetchResult(False, reason="no typed-prefix route")
        _, route = max(candidates, key=lambda candidate: candidate[0])
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        return await self.prefetch(
            manifest.name,
            route,
            task_tags=task_tags,
            deadline_s=deadline_s,
            prompt_hash=digest,
            context_tokens=context_tokens,
        )

    async def prefetch_after_layer(
        self,
        model: str,
        completed_shards: Iterable[str],
        planner: LayerPlanner,
        *,
        task_tags: tuple[str, ...] = ("inference",),
        deadline_s: float | None = None,
        context_tokens: int | None = None,
    ) -> PrefetchResult:
        manifest = self.catalog.get(model)
        predicted = tuple(await planner(manifest.name, tuple(completed_shards)))
        return await self.prefetch(
            manifest.name,
            predicted,
            task_tags=task_tags,
            deadline_s=deadline_s,
            context_tokens=context_tokens,
        )

    def record_generation(
        self,
        request: ShardLeaseSet,
        *,
        latency_s: float,
        tokens_per_second: float | None = None,
    ) -> None:
        if request.released or latency_s < 0:
            raise ValueError("generation must be recorded before request release")
        self._telemetry._latencies.append(latency_s)
        if tokens_per_second is not None and tokens_per_second >= 0:
            self._telemetry._throughput.append(tokens_per_second)

    def set_external_model_bytes(self, size_bytes: int | None) -> None:
        if size_bytes is not None and size_bytes < 0:
            raise ValueError("external model bytes cannot be negative")
        self._external_override_set = True
        self._external_override_value = size_bytes
        self._external_loaded_model_bytes = size_bytes
        self._telemetry.external_loaded_model_bytes = size_bytes
        self._update_peak_locked()
        self._update_pressure_locked()

    def snapshot(self) -> ShardTelemetrySnapshot:
        self._update_pressure_locked()
        snapshot = self._telemetry.snapshot(
            ram_budget_bytes=self.ram_budget_bytes,
            cached_shards=len(self._cache),
            pinned_shards=sum(entry.pins for entry in self._cache.values()),
        )
        if self._telemetry._pressure_started is not None:
            snapshot = snapshot.model_copy(
                update={
                    "ram_pressure_duration_s": (
                        snapshot.ram_pressure_duration_s
                        + perf_counter()
                        - self._telemetry._pressure_started
                    )
                }
            )
        return snapshot

    async def clear(self) -> int:
        async with self._lock:
            removable = [shard_id for shard_id, entry in self._cache.items() if entry.pins == 0]
            for shard_id in removable:
                self._evict_locked(shard_id)
            self._update_peak_locked()
            self._update_pressure_locked()
            return len(removable)

    async def close(self) -> None:
        async with self._lock:
            if self._active_requests:
                raise RuntimeError("cannot close the shard manager with active request leases")
            self._closed = True
            tasks = [flight.task for flight in self._inflight.values()]
            for task in tasks:
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        async with self._lock:
            for shard_id in list(self._cache):
                self._evict_locked(shard_id)
            for token in list(self._reservations):
                self._release_reservation_locked(token)
            self._update_pressure_locked()

    async def _acquire(self, request: ShardLeaseSet, shard_ids: Iterable[str]) -> None:
        requested = tuple(dict.fromkeys(shard_ids))
        expanded = self._expand(request.manifest, requested)
        previous = set(request.leases)
        newly_cached: list[str] = []
        missing: list[str] = []
        reservations: dict[str, str] = {}
        async with self._lock:
            self._ensure_open_locked()
            if not self._refresh_external_locked():
                raise self._reject_locked("external loaded-model RAM is unknown")
            for shard_id in expanded:
                if shard_id in request.leases:
                    continue
                entry = self._cache.get(shard_id)
                if entry is None:
                    missing.append(shard_id)
                    continue
                self._pin_locked(request, shard_id, entry)
                newly_cached.append(shard_id)
                self._telemetry.hits += 1
            additional = sum(
                self._shard_locked(shard_id).size_bytes + self._scratch_overhead_bytes
                for shard_id in missing
            )
            if not self._system_reserve_fits_locked(additional):
                for shard_id in newly_cached:
                    self._unpin_locked(request, shard_id)
                raise self._reject_locked("system free-RAM reserve would be exceeded")
            if not self._evict_for_locked(additional, set(newly_cached)):
                for shard_id in newly_cached:
                    self._unpin_locked(request, shard_id)
                raise self._reject_locked("insufficient evictable RAM for requested shards")
            for shard_id in missing:
                if shard_id not in requested:
                    self._telemetry.dependency_misses += 1
                elif shard_id in self._evicted_ids:
                    self._telemetry.eviction_misses += 1
                else:
                    self._telemetry.cold_misses += 1
                size = self._shard_locked(shard_id).size_bytes + self._scratch_overhead_bytes
                reservations[shard_id] = self._reserve_locked(size)
            self._update_peak_locked()
            self._update_pressure_locked()
        try:
            await asyncio.gather(
                *(
                    self._ensure_loaded(
                        request,
                        self._shard_locked(shard_id),
                        reservations[shard_id],
                    )
                    for shard_id in missing
                )
            )
        except BaseException:
            async with self._lock:
                for shard_id in set(request.leases) - previous:
                    self._unpin_locked(request, shard_id)
            raise

    async def _ensure_loaded(
        self,
        request: ShardLeaseSet | None,
        shard: ShardSpec,
        reservation_token: str,
        *,
        prefetch_token: str | None = None,
        deadline_s: float | None = None,
    ) -> None:
        async with self._lock:
            entry = self._cache.get(shard.id)
            if entry is not None:
                self._release_reservation_locked(reservation_token)
                if request is not None:
                    self._pin_locked(request, shard.id, entry)
                if prefetch_token is not None:
                    self._attach_prefetch_locked(entry, prefetch_token)
                return
            flight = self._inflight.get(shard.id)
            owner = flight is None
            if flight is None:
                task = asyncio.create_task(self._load_and_cache(shard, reservation_token))
                flight = _LoadFlight(task=task, reservation_token=reservation_token)
                self._inflight[shard.id] = flight
            flight.waiters += 1
        try:
            if deadline_s is None:
                await asyncio.shield(flight.task)
            else:
                done, _ = await asyncio.wait({flight.task}, timeout=deadline_s)
                if not done:
                    if owner and flight.waiters == 1:
                        flight.task.cancel()
                        await asyncio.gather(flight.task, return_exceptions=True)
                    raise ShardPrefetchTimeout(f"prefetch deadline expired for {shard.id}")
        except asyncio.CancelledError:
            if owner and flight.waiters == 1 and not flight.task.done():
                flight.task.cancel()
                await asyncio.gather(flight.task, return_exceptions=True)
            raise
        finally:
            async with self._lock:
                flight.waiters -= 1
                if not owner:
                    self._release_reservation_locked(reservation_token)
        async with self._lock:
            entry = self._cache.get(shard.id)
            if entry is None:
                raise ShardLoadError(f"shard {shard.id} disappeared before leasing")
            if request is not None:
                self._pin_locked(request, shard.id, entry)
            if prefetch_token is not None:
                self._attach_prefetch_locked(entry, prefetch_token)

    async def _load_and_cache(self, shard: ShardSpec, reservation_token: str) -> None:
        started = perf_counter()
        stored: StoredShard | None = None
        try:
            async with self._load_slots:
                stored = await self.storage.load(shard)
            async with self._lock:
                if self._closed:
                    raise ShardLoadError("shard manager closed during load")
                self._release_reservation_locked(reservation_token)
                entry = _CacheEntry(shard=shard, stored=stored, last_used=perf_counter())
                self._cache[shard.id] = entry
                self._telemetry.active_shard_bytes += entry.resident_bytes
                self._telemetry.mmap_resident_bytes += stored.mapped_bytes
                self._telemetry.loads += 1
                self._telemetry.load_time_s += perf_counter() - started
                self._telemetry.logical_bytes += shard.size_bytes
                self._telemetry.actual_bytes_read += stored.actual_bytes_read
                self._telemetry.mmap_bytes += stored.mapped_bytes
                self._inflight.pop(shard.id, None)
                self._update_peak_locked()
                self._update_pressure_locked()
        except asyncio.CancelledError:
            stored = None if stored is None else stored
            async with self._lock:
                self._release_reservation_locked(reservation_token)
                self._inflight.pop(shard.id, None)
                self._update_pressure_locked()
            raise
        except Exception:
            async with self._lock:
                self._release_reservation_locked(reservation_token)
                self._inflight.pop(shard.id, None)
                self._telemetry.load_failures += 1
                self._update_pressure_locked()
            raise
        finally:
            if stored is not None and self._cache.get(shard.id) is None:
                stored.close()

    async def _prefetch_one(
        self,
        shard_id: str,
        token: str,
        reservation_token: str | None,
        deadline_s: float,
    ) -> None:
        try:
            if reservation_token is None:
                async with self._lock:
                    entry = self._cache.get(shard_id)
                    if entry is None:
                        raise ShardLoadError(f"prefetched shard {shard_id} is unavailable")
                    self._attach_prefetch_locked(entry, token)
                return
            await self._ensure_loaded(
                None,
                self._shard_locked(shard_id),
                reservation_token,
                prefetch_token=token,
                deadline_s=deadline_s,
            )
        except BaseException:
            async with self._lock:
                self._drop_prefetch_token_locked(token)
            raise

    async def _release_request(self, request: ShardLeaseSet) -> None:
        async with self._lock:
            if request.released:
                return
            for shard_id in list(request.leases):
                self._unpin_locked(request, shard_id)
            self._active_requests.pop(request.request_id, None)
            self._kv_requests[request.manifest.name] -= 1
            if self._kv_requests[request.manifest.name] <= 0:
                self._kv_requests.pop(request.manifest.name, None)
            self._telemetry.reserved_kv_bytes -= request.manifest.kv_profile.fixed_bytes + (
                request.manifest.kv_profile.bytes_per_token or 0
            ) * request.context_tokens
            for tag in request.task_tags:
                self._active_task_counts[tag] -= 1
                if self._active_task_counts[tag] <= 0:
                    self._active_task_counts.pop(tag, None)
            if request.pressure_affected:
                self._telemetry.ram_pressure_requests += 1
            request.released = True
            self._update_peak_locked()
            self._update_pressure_locked()

    def _pin_locked(self, request: ShardLeaseSet, shard_id: str, entry: _CacheEntry) -> None:
        if request.released:
            raise RuntimeError("cannot pin a shard to a released request")
        entry.pins += 1
        entry.last_used = perf_counter()
        request.leases[shard_id] = ShardLease(request, entry)
        if entry.prefetch_tokens:
            if not request.used_prefetch:
                request.used_prefetch = True
                if request.prompt_hash is not None:
                    self._telemetry.request_prefetch_hits += 1
            for token in tuple(entry.prefetch_tokens):
                self._prefetch_tokens.pop(token, None)
                self._telemetry.prefetch_hits += 1
            entry.prefetch_tokens.clear()

    def _unpin_locked(self, request: ShardLeaseSet, shard_id: str) -> None:
        lease = request.leases.pop(shard_id)
        lease.active = False
        entry = self._cache.get(shard_id)
        if entry is None:
            raise RuntimeError(f"pinned shard {shard_id} is missing from cache")
        entry.pins -= 1
        entry.last_used = perf_counter()
        for tag in request.task_tags:
            entry.task_uses[tag] += 1

    def _attach_prefetch_locked(self, entry: _CacheEntry, token: str) -> None:
        if token not in self._prefetch_tokens:
            return
        entry.prefetch_tokens.add(token)
        entry.last_used = perf_counter()

    def _drop_prefetch_token_locked(self, token: str) -> None:
        shard_id = self._prefetch_tokens.pop(token, None)
        if shard_id is None:
            return
        entry = self._cache.get(shard_id)
        if entry is not None:
            entry.prefetch_tokens.discard(token)
        self._telemetry.prefetch_misses += 1

    def _evict_for_locked(self, additional: int, protected: set[str]) -> bool:
        while self._telemetry.accounted_bytes + additional > self.ram_budget_bytes:
            candidates = [
                (shard_id, entry)
                for shard_id, entry in self._cache.items()
                if entry.pins == 0 and entry.shard.evictable and shard_id not in protected
            ]
            if not candidates:
                return False
            preferred_affinity = self._preferred_affinity_locked()

            def eviction_key(
                item: tuple[str, _CacheEntry],
                preferred: set[str] = preferred_affinity,
            ) -> tuple[int, int, float, str]:
                shard_id, entry = item
                affinity = sum(
                    entry.task_uses[tag]
                    for tag in self._active_task_counts
                    if tag in entry.task_uses
                )
                return (shard_id in preferred, affinity, entry.last_used, shard_id)

            shard_id, _ = min(candidates, key=eviction_key)
            self._evict_locked(shard_id)
        return True

    def _preferred_affinity_locked(self) -> set[str]:
        preferred: set[str] = set()
        if not self._affinity_slots:
            return preferred
        for tag in self._active_task_counts:
            ranked = sorted(
                (
                    (entry.task_uses[tag], entry.last_used, shard_id)
                    for shard_id, entry in self._cache.items()
                    if entry.pins == 0 and entry.shard.evictable
                ),
                reverse=True,
            )
            preferred.update(shard_id for _, _, shard_id in ranked[: self._affinity_slots])
        return preferred

    def _evict_locked(self, shard_id: str) -> None:
        entry = self._cache[shard_id]
        if entry.pins:
            self._telemetry.active_lease_evictions += 1
            raise RuntimeError(f"refusing to evict active lease {shard_id}")
        self._cache.pop(shard_id)
        self._telemetry.active_shard_bytes -= entry.resident_bytes
        self._telemetry.mmap_resident_bytes -= entry.stored.mapped_bytes
        entry.stored.close()
        affinity = sum(
            entry.task_uses[tag] for tag in self._active_task_counts if tag in entry.task_uses
        )
        self._telemetry.evictions += 1
        self._telemetry.affinity_evictions += int(affinity > 0)
        self._evicted_ids.add(shard_id)
        if len(self._evicted_ids) > 10_000:
            self._evicted_ids.pop()
        for token in tuple(entry.prefetch_tokens):
            self._drop_prefetch_token_locked(token)
        self._update_pressure_locked()

    def _reserve_locked(self, size: int) -> str:
        token = uuid4().hex
        self._reservations[token] = size
        self._telemetry.scratch_bytes += size
        return token

    def _release_reservation_locked(self, token: str) -> int:
        try:
            size = self._reservations.pop(token)
        except KeyError as exc:
            raise RuntimeError(f"unknown RAM reservation {token}") from exc
        self._telemetry.scratch_bytes -= size
        return size

    def _fits_locked(self, additional: int) -> bool:
        return self._telemetry.accounted_bytes + additional <= self.ram_budget_bytes

    def _system_reserve_fits_locked(self, additional: int) -> bool:
        if additional == 0:
            return True
        try:
            available = self._memory_available_bytes()
        except Exception:
            return False
        return available >= additional + self.min_free_bytes

    def _reject_locked(self, reason: str) -> ShardAdmissionError:
        self._telemetry.rejected_admissions += 1
        return ShardAdmissionError(reason)

    def _shard_locked(self, shard_id: str) -> ShardSpec:
        for manifest in self.catalog.manifests:
            for shard in manifest.shards:
                if shard.id == shard_id:
                    return shard
        raise KeyError(shard_id)

    @staticmethod
    def _expand(manifest: ModelManifest, shard_ids: Iterable[str]) -> tuple[str, ...]:
        by_id = {shard.id: shard for shard in manifest.shards}
        ordered: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(shard_id: str) -> None:
            if shard_id in visited:
                return
            if shard_id in visiting:
                raise ValueError(f"cyclic shard dependency at {shard_id}")
            if shard_id not in by_id:
                raise KeyError(f"unknown shard {shard_id} for {manifest.name}")
            visiting.add(shard_id)
            for dependency in by_id[shard_id].dependencies:
                visit(dependency)
            visiting.remove(shard_id)
            visited.add(shard_id)
            ordered.append(shard_id)

        for shard_id in shard_ids:
            visit(shard_id)
        return tuple(ordered)

    def _refresh_external_locked(self) -> bool:
        if self._external_override_set:
            value = self._external_override_value
        else:
            try:
                value = self._external_model_bytes()
            except Exception:
                value = None
        if value is not None and value < 0:
            value = None
        self._external_loaded_model_bytes = value
        self._telemetry.external_loaded_model_bytes = value
        return value is not None

    def _update_peak_locked(self) -> None:
        self._telemetry.update_peak(self.ram_budget_bytes)

    def _update_pressure_locked(self) -> None:
        now = perf_counter()
        pressured = (
            self._telemetry.external_loaded_model_bytes is not None
            and self._telemetry.accounted_bytes
            >= self.ram_budget_bytes * self._pressure_threshold
        )
        if pressured and self._telemetry._pressure_started is None:
            self._telemetry.ram_pressure_events += 1
            self._telemetry._pressure_started = now
            for request in self._active_requests.values():
                request.pressure_affected = True
        elif not pressured and self._telemetry._pressure_started is not None:
            self._telemetry.ram_pressure_duration_s += now - self._telemetry._pressure_started
            self._telemetry._pressure_started = None

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("shard manager is closed")
