import asyncio
import hashlib
import json
import mmap
from collections.abc import Callable

import pytest

<<<<<<< HEAD
from literesident.models.sharding.manager import (
=======
from qwencpu.models.sharding.manager import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    ModelShardManager,
    ShardAdmissionError,
    ShardRequestPlan,
)
<<<<<<< HEAD
from literesident.models.sharding.manifest import (
=======
from qwencpu.models.sharding.manifest import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    KVCacheProfile,
    ManifestError,
    ModelManifest,
    ShardCatalog,
    ShardSpec,
)
<<<<<<< HEAD
from literesident.models.sharding.storage import (
=======
from qwencpu.models.sharding.storage import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    ByteShardStorage,
    MmapShardStorage,
    ShardStorageError,
    StoredShard,
)

MODEL = "tiny:1b"


def _run(coro):
    asyncio.run(coro)


async def _eventually(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(1.0):
        while not predicate():
            await asyncio.sleep(0)


def _shard(
    shard_id: str,
    *,
    size: int = 4,
    model: str = MODEL,
    dependencies: tuple[str, ...] = (),
    uri: str | None = None,
    **extra,
) -> ShardSpec:
    digest = hashlib.sha256(shard_id.encode("ascii")).hexdigest()
    return ShardSpec(
        id=shard_id,
        model=model,
        kind=extra.pop("kind", "dense_layer"),
        uri=uri or f"blob://sha256:{digest}",
        size_bytes=size,
        dependencies=dependencies,
        **extra,
    )


def _manifest(
    shards: tuple[ShardSpec, ...] = (),
    *,
    name: str = MODEL,
    aliases: tuple[str, ...] = (),
    digest: str | None = None,
    bytes_per_token: int | None = 1,
    fixed_bytes: int = 0,
    context_tokens: int = 8,
    max_concurrency: int = 4,
) -> ModelManifest:
    return ModelManifest(
        name=name,
        aliases=aliases,
        digest=digest,
        architecture="test",
        parameter_count=1,
        quantization="test",
        context_tokens=context_tokens,
        source_size_bytes=1,
        source_uri="memory://tiny",
        provenance="synthetic",
        shards=shards,
        kv_profile=KVCacheProfile(
            model=name,
            context_tokens=context_tokens,
            bytes_per_token=bytes_per_token,
            fixed_bytes=fixed_bytes,
            max_concurrency=max_concurrency,
            source="synthetic",
        ),
    )


def _invalid_manifest(case: str) -> dict:
    raw = _manifest(
        shards=(
            _shard("base"),
            _shard("top", dependencies=("base",)),
        )
    ).model_dump(mode="json")
    if case == "duplicate-id":
        raw["shards"].append(raw["shards"][0])
    elif case == "wrong-model":
        raw["shards"][0]["model"] = "other:1b"
    elif case == "unknown-dependency":
        raw["shards"][1]["dependencies"] = ["missing"]
    elif case == "cycle":
        raw["shards"][0]["dependencies"] = ["top"]
    elif case == "bad-layer-range":
        raw["shards"][0].update(layer_start=5, layer_end=4)
    elif case == "moe-without-expert":
        raw["shards"][0].update(kind="moe_expert", expert_ids=[])
    elif case == "dense-with-expert":
        raw["shards"][0]["expert_ids"] = [0]
    elif case == "kv-model-mismatch":
        raw["kv_profile"]["model"] = "other:1b"
    elif case == "kv-context-overflow":
        raw["kv_profile"]["context_tokens"] = raw["context_tokens"] + 1
    elif case == "extra-field":
        raw["unexpected"] = True
    elif case == "schema-version":
        raw["schema_version"] = 999
    else:
        raise AssertionError(f"unknown invalid-manifest case: {case}")
    return raw


class FakeStorage:
    mode = "bytes"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.cancelled = 0

    async def load(self, shard: ShardSpec) -> StoredShard:
        self.calls.append(shard.id)
        if self.block:
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        payload = (shard.id.encode("ascii") * shard.size_bytes)[: shard.size_bytes]
        return StoredShard(
            data=payload,
            size_bytes=shard.size_bytes,
            actual_bytes_read=shard.size_bytes,
        )


def _manager(
    catalog: ShardCatalog,
    storage: FakeStorage,
    *,
    budget: int,
    **kwargs,
) -> ModelShardManager:
    return ModelShardManager(
        catalog,
        storage,
        ram_budget_bytes=budget,
        memory_available_bytes=lambda: 10**9,
        external_model_bytes=lambda: 0,
        **kwargs,
    )


def _write_blob(tmp_path, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    path = tmp_path / "blobs" / f"sha256-{digest}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"blob://sha256:{digest}"


@pytest.mark.parametrize(
    "case",
    [
        "duplicate-id",
        "wrong-model",
        "unknown-dependency",
        "cycle",
        "bad-layer-range",
        "moe-without-expert",
        "dense-with-expert",
        "kv-model-mismatch",
        "kv-context-overflow",
        "extra-field",
        "schema-version",
    ],
)
def test_manifest_validation_rejects_invalid_shard_and_kv_metadata(case: str) -> None:
    with pytest.raises(ValueError):
        ModelManifest.model_validate(_invalid_manifest(case))


def test_catalog_load_wraps_invalid_manifest(tmp_path) -> None:
    path = tmp_path / "shards.json"
    path.write_text(
        json.dumps(
            {"schema_version": 1, "models": [_invalid_manifest("unknown-dependency")]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="invalid shard manifest"):
        ShardCatalog.load(path)


def test_catalog_normalizes_aliases_and_rejects_every_distinct_collision() -> None:
    digest = "sha256:" + "a" * 64
    first = _manifest(name="tiny:1b", aliases=("tiny", "shared"), digest=digest)
    catalog = ShardCatalog((first,))
    assert catalog.get(" tiny:latest ").name == "tiny:1b"
    assert catalog.get("shared").name == "tiny:1b"
    for collision_digest in (digest, None, "sha256:" + "b" * 64):
        conflicting = _manifest(
            name="conflict:1b",
            aliases=("shared",),
            digest=collision_digest,
        )
        with pytest.raises(ManifestError, match="maps to multiple manifests"):
            ShardCatalog((first, conflicting))
    distinct = _manifest(name="other:1b", digest=digest)
    assert ShardCatalog((first, distinct)).get("other:1b") is distinct


@pytest.mark.parametrize(
    "envelope",
    [
        {"models": []},
        {"schema_version": 2, "models": []},
        {"schema_version": True, "models": []},
        {"schema_version": 1, "models": [], "unexpected": True},
    ],
)
def test_catalog_rejects_unsupported_envelope_versions_and_fields(tmp_path, envelope) -> None:
    path = tmp_path / "shards.json"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ManifestError, match="schema_version|top-level"):
        ShardCatalog.load(path)


def test_unknown_kv_profile_fails_closed() -> None:
    manifest = _manifest(bytes_per_token=None)
    with pytest.raises(ManifestError, match="unknown"):
        manifest.kv_profile.reserved_bytes()

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=100)
        try:
            with pytest.raises(ShardAdmissionError, match="unknown bytes per token"):
                await manager.open_request(ShardRequestPlan(model=MODEL))
            snapshot = manager.snapshot()
            assert snapshot.requests == 0
            assert snapshot.reserved_kv_bytes == 0
            assert snapshot.scratch_bytes == 0
            assert snapshot.rejected_admissions == 1
        finally:
            await manager.close()

    _run(scenario())


def test_exact_budget_admits_kv_and_shard() -> None:
    manifest = _manifest(
        shards=(_shard("a", size=5),),
        bytes_per_token=2,
        fixed_bytes=3,
    )
    kv_bytes = 3 + 2 * 4
    budget = kv_bytes + 5

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=budget)
        try:
            async with manager.request(MODEL, ("a",), context_tokens=4) as request:
                assert request.leases["a"].read() == b"a" * 5
                snapshot = manager.snapshot()
                assert snapshot.accounted_bytes == budget
                assert snapshot.peak_accounted_bytes == budget
                assert snapshot.reserved_kv_bytes == kv_bytes
                assert snapshot.active_shard_bytes == 5
                assert snapshot.scratch_bytes == 0
                assert snapshot.budget_violations == 0
        finally:
            await manager.close()

    _run(scenario())


def test_kv_larger_than_budget_is_rejected_without_a_request() -> None:
    manifest = _manifest(bytes_per_token=2, fixed_bytes=3)
    budget = 3 + 2 * 8 - 1

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=budget)
        try:
            with pytest.raises(ShardAdmissionError, match="exceeds the sharding RAM budget"):
                await manager.open_request(ShardRequestPlan(model=MODEL))
            snapshot = manager.snapshot()
            assert snapshot.requests == 0
            assert snapshot.rejected_admissions == 1
            assert snapshot.accounted_bytes == 0
        finally:
            await manager.close()

    _run(scenario())


def test_shard_that_exceeds_remaining_budget_is_not_loaded() -> None:
    manifest = _manifest(shards=(_shard("a", size=5),), bytes_per_token=2, fixed_bytes=3)
    kv_bytes = 3 + 2 * 8
    budget = kv_bytes + 4

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=budget)
        request = await manager.open_request(ShardRequestPlan(model=MODEL))
        try:
            with pytest.raises(ShardAdmissionError, match="insufficient evictable RAM"):
                await request.acquire(("a",))
            snapshot = manager.snapshot()
            assert storage.calls == []
            assert snapshot.active_shard_bytes == 0
            assert snapshot.scratch_bytes == 0
            assert snapshot.rejected_admissions == 1
            assert snapshot.peak_accounted_bytes <= budget
        finally:
            await request.release()
            await manager.close()

    _run(scenario())


def test_active_lease_is_not_evicted_to_admit_another_shard() -> None:
    manifest = _manifest(
        shards=(_shard("a"), _shard("b")),
        bytes_per_token=1,
        fixed_bytes=0,
    )
    budget = 2 * 8 + 4

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=budget)
        try:
            async with manager.request(MODEL, ("a",), context_tokens=8) as first:
                second = await manager.open_request(ShardRequestPlan(model=MODEL))
                try:
                    with pytest.raises(ShardAdmissionError, match="insufficient evictable RAM"):
                        await second.acquire(("b",))
                    assert first.leases["a"].read() == b"a" * 4
                    snapshot = manager.snapshot()
                    assert snapshot.pinned_shards == 1
                    assert snapshot.active_lease_evictions == 0
                    assert snapshot.evictions == 0
                    assert snapshot.scratch_bytes == 0
                    assert storage.calls == ["a"]
                finally:
                    await second.release()
        finally:
            await manager.close()

    _run(scenario())


def test_completed_leases_enter_lru_and_oldest_is_evicted() -> None:
    manifest = _manifest(shards=tuple(_shard(name) for name in ("a", "b", "c")), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(
            ShardCatalog((manifest,)),
            storage,
            budget=8,
            affinity_slots=0,
        )
        try:
            async with manager.request(MODEL, ("a",)):
                pass
            async with manager.request(MODEL, ("b",)):
                pass
            async with manager.request(MODEL, ("c",)):
                pass
            snapshot = manager.snapshot()
            assert snapshot.cached_shards == 2
            assert snapshot.evictions == 1
            assert snapshot.pinned_shards == 0

            async with manager.request(MODEL, ("a",)):
                pass
            assert storage.calls == ["a", "b", "c", "a"]
        finally:
            await manager.close()

    _run(scenario())


def test_task_affinity_protects_a_completed_lease_from_lru_eviction() -> None:
    manifest = _manifest(shards=tuple(_shard(name) for name in ("a", "b", "c")), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(
            ShardCatalog((manifest,)),
            storage,
            budget=8,
            affinity_slots=1,
        )
        anchor = await manager.open_request(
            ShardRequestPlan(model=MODEL, task_tags=("inference",))
        )
        try:
            async with manager.request(MODEL, ("a",), task_tags=("inference",)):
                pass
            async with manager.request(MODEL, ("b",), task_tags=("batch",)):
                pass
            async with manager.request(MODEL, ("c",), task_tags=("inference",)) as current:
                await current.acquire(("a",))
                assert storage.calls == ["a", "b", "c"]
                assert set(current.leases) == {"a", "c"}
                snapshot = manager.snapshot()
                assert snapshot.hits == 1
                assert snapshot.evictions == 1
        finally:
            await anchor.release()
            await manager.close()

    _run(scenario())


def test_acquire_expands_dependencies_before_the_requested_shard() -> None:
    manifest = _manifest(
        shards=(
            _shard("base", size=1),
            _shard("middle", size=1, dependencies=("base",)),
            _shard("top", size=1, dependencies=("middle", "base")),
        ),
        bytes_per_token=0,
    )

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=3)
        request = await manager.open_request(ShardRequestPlan(model=MODEL))
        try:
            leases = await request.acquire(("top",))
            assert tuple(lease.shard.id for lease in leases) == ("top",)
            assert tuple(request.leases) == ("base", "middle", "top")
            assert storage.calls == ["base", "middle", "top"]
            snapshot = manager.snapshot()
            assert snapshot.dependency_misses == 2
            assert snapshot.cold_misses == 1
        finally:
            await request.release()
            await manager.close()

    _run(scenario())


def test_concurrent_requests_share_one_inflight_load() -> None:
    manifest = _manifest(shards=(_shard("shared"),), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        storage.block = True
        manager = _manager(ShardCatalog((manifest,)), storage, budget=8)
        first_request = await manager.open_request(ShardRequestPlan(model=MODEL))
        second_request = await manager.open_request(ShardRequestPlan(model=MODEL))
        first = asyncio.create_task(first_request.acquire(("shared",)))
        second = asyncio.create_task(second_request.acquire(("shared",)))
        try:
            await asyncio.wait_for(storage.started.wait(), timeout=1.0)
            await _eventually(lambda: manager.snapshot().scratch_bytes == 8)
            await asyncio.sleep(0)
            storage.release.set()
            await asyncio.gather(first, second)

            assert storage.calls == ["shared"]
            assert first_request.leases["shared"].read() == b"shar"
            assert second_request.leases["shared"].read() == b"shar"
            snapshot = manager.snapshot()
            assert snapshot.loads == 1
            assert snapshot.pinned_shards == 2
            assert snapshot.scratch_bytes == 0
        finally:
            storage.release.set()
            await asyncio.gather(first, second, return_exceptions=True)
            await first_request.release()
            await second_request.release()
            await manager.close()

    _run(scenario())


def test_cancelling_prefetch_cancels_load_and_releases_reservation() -> None:
    manifest = _manifest(shards=(_shard("a"),), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        storage.block = True
        manager = _manager(ShardCatalog((manifest,)), storage, budget=4)
        task = asyncio.create_task(manager.prefetch(MODEL, ("a",), deadline_s=1.0))
        try:
            await asyncio.wait_for(storage.started.wait(), timeout=1.0)
            await _eventually(lambda: manager.snapshot().scratch_bytes == 4)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0)

            snapshot = manager.snapshot()
            assert storage.cancelled == 1
            assert snapshot.scratch_bytes == 0
            assert snapshot.active_shard_bytes == 0
            assert snapshot.cached_shards == 0
        finally:
            storage.release.set()
            await asyncio.gather(task, return_exceptions=True)
            await manager.close()

    _run(scenario())


def test_byte_storage_reads_only_the_declared_range(tmp_path) -> None:
    uri = _write_blob(tmp_path, b"abcPAYLOADtail")
    shard = _shard("range", size=7, uri=uri).model_copy(
        update={"offset_bytes": 3, "source_digest": uri.removeprefix("blob://")}
    )
    storage = ByteShardStorage(tmp_path, chunk_bytes=2)

    stored = asyncio.run(storage.load(shard))
    try:
        assert stored.read() == b"PAYLOAD"
        assert stored.read(1, 3) == b"AYL"
        assert stored.actual_bytes_read == 7
        with pytest.raises(ValueError, match="outside the shard"):
            stored.read(-1)
        with pytest.raises(ValueError, match="outside the shard"):
            stored.read(6, 2)
    finally:
        stored.close()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("unsupported", "unsupported shard URI"),
        ("malformed", "invalid blob digest"),
        ("digest-mismatch", "URI and source digest disagree"),
        ("past-eof", "extends beyond its source blob"),
    ],
)
def test_byte_storage_rejects_invalid_or_out_of_range_sources(
    tmp_path,
    case: str,
    message: str,
) -> None:
    uri = _write_blob(tmp_path, b"abcdef")
    shard = _shard("range", size=2, uri=uri).model_copy(update={"offset_bytes": 1})
    if case == "unsupported":
        shard = shard.model_copy(update={"uri": "file:///not-a-blob"})
    elif case == "malformed":
        shard = shard.model_copy(update={"uri": "blob://not-a-digest"})
    elif case == "digest-mismatch":
        shard = shard.model_copy(
            update={
                "uri": "blob://sha256:" + "f" * 64,
                "source_digest": uri.removeprefix("blob://"),
            }
        )
    elif case == "past-eof":
        shard = shard.model_copy(update={"offset_bytes": 5})

    storage = ByteShardStorage(tmp_path)
    with pytest.raises(ShardStorageError, match=message):
        asyncio.run(storage.load(shard))


def test_mmap_reads_shard_after_its_alignment_prefix(tmp_path) -> None:
    prefix = b"P" * 17
    payload = b"shard"
    uri = _write_blob(tmp_path, prefix + payload + b"tail")
    assert 17 % mmap.ALLOCATIONGRANULARITY
    shard = _shard("mapped", size=len(payload), uri=uri).model_copy(
        update={"offset_bytes": len(prefix), "source_digest": uri.removeprefix("blob://")}
    )
    storage = MmapShardStorage(tmp_path)

    stored = asyncio.run(storage.load(shard))
    try:
        assert stored.data_offset == len(prefix)
        assert stored.read() == payload
        assert stored.read(1, 3) == b"har"
        assert stored.actual_bytes_read == 0
        assert stored.mapped_bytes == len(payload)
    finally:
        stored.close()


def test_earlier_layer_planner_prefetches_the_next_shard() -> None:
    manifest = _manifest(
        shards=(_shard("a"), _shard("b", dependencies=("a",))),
        bytes_per_token=0,
    )

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=8)
        try:
            async with manager.request(MODEL, ("a",)):
                pass

            async def planner(model, completed):
                assert model == MODEL
                assert completed == ("a",)
                return ("b",)

            result = await manager.prefetch_after_layer(MODEL, ("a",), planner)
            assert result.accepted
            assert result.completed == ("a", "b")
            async with manager.request(MODEL, ("b",)) as request:
                assert request.used_prefetch
                assert storage.calls == ["a", "b"]
        finally:
            await manager.close()

    _run(scenario())


def test_typed_prefix_prefetch_is_consumed_and_precision_is_recorded() -> None:
    manifest = _manifest(shards=(_shard("a"),), bytes_per_token=0)
    prompt = "typed prompt"
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=4)
        try:
            manager.register_route(MODEL, prompt[:5], ("a",))
            result = await manager.prefetch_for_prompt(MODEL, prompt)
            assert result.accepted
            assert result.completed == ("a",)
            assert not result.timed_out
            assert storage.calls == ["a"]
            assert manager.snapshot().prefetch_precision == 0.0

            plan = ShardRequestPlan(model=MODEL, shard_ids=("a",), prompt_hash=prompt_hash)
            async with manager.request(plan) as request:
                assert request.used_prefetch
                assert storage.calls == ["a"]
                snapshot = manager.snapshot()
                assert snapshot.prefetch_attempts == 1
                assert snapshot.prefetch_hits == 1
                assert snapshot.prefetch_precision == 1.0
                assert snapshot.request_prefetch_hits == 1
                assert snapshot.request_prefetch_hit_rate == 1.0

            missing = await manager.prefetch_for_prompt(MODEL, "unregistered")
            assert not missing.accepted
            assert missing.reason == "no typed-prefix route"
        finally:
            await manager.close()

    _run(scenario())


def test_longest_matching_typed_prefix_wins_without_storing_prompt_text():
    manifest = _manifest(shards=(_shard("a"), _shard("b")), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=8)
        try:
            manager.register_route(MODEL, "same", ("a",))
            manager.register_route(MODEL, "same prefix", ("b",))
            result = await manager.prefetch_for_prompt(MODEL, "same prefix extended")
            assert result.accepted
            assert result.requested == ("b",)
            assert storage.calls == ["b"]
            assert all(
                "same prefix" not in repr(key) and "same prefix extended" not in repr(key)
                for key in manager._prefix_routes
            )
            with pytest.raises(ValueError, match="cannot be empty"):
                manager.register_route(MODEL, "", ("a",))
        finally:
            await manager.close()

    _run(scenario())


def test_zero_context_is_rejected_instead_of_using_the_model_default():
    manifest = _manifest(bytes_per_token=0)

    async def scenario() -> None:
        manager = _manager(ShardCatalog((manifest,)), FakeStorage(), budget=8)
        try:
            with pytest.raises(ShardAdmissionError, match="context_tokens must be positive"):
                await manager.open_request(ShardRequestPlan(model=MODEL, context_tokens=0))
            assert manager.snapshot().requests == 0
        finally:
            await manager.close()

    _run(scenario())


def test_typed_prefetch_preserves_admission_and_pressure_headroom():
    manifest = _manifest(
        shards=(_shard("a", size=4), _shard("b", size=4)),
        bytes_per_token=1,
        fixed_bytes=0,
        context_tokens=8,
    )

    async def scenario() -> None:
        storage = FakeStorage()
        manager = ModelShardManager(
            ShardCatalog((manifest,)),
            storage,
            ram_budget_bytes=15,
            memory_available_bytes=lambda: 10**9,
            pressure_threshold=0.85,
        )
        try:
            manager.register_route(MODEL, "headroom prompt", ("a",))
            result = await manager.prefetch_for_prompt(
                MODEL, "headroom prompt", context_tokens=8
            )
            assert result.accepted
            assert manager.snapshot().accounted_bytes == 4

            async with manager.request(
                ShardRequestPlan(model=MODEL, shard_ids=("a",), context_tokens=8)
            ):
                assert manager.snapshot().accounted_bytes == 12
                assert manager.snapshot().ram_pressure_requests == 0

            second = await manager.prefetch(MODEL, ("b",), context_tokens=8)
            assert second.accepted
            assert manager.snapshot().cached_shards == 1
            async with manager.request(
                ShardRequestPlan(model=MODEL, shard_ids=("b",), context_tokens=8)
            ):
                assert manager.snapshot().accounted_bytes == 12
                assert manager.snapshot().ram_pressure_requests == 0
        finally:
            await manager.close()

    _run(scenario())


def test_prefetch_deadline_cancels_load_and_leaves_no_scratch_reservation() -> None:
    manifest = _manifest(shards=(_shard("a"),), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        storage.block = True
        manager = _manager(ShardCatalog((manifest,)), storage, budget=4)
        try:
            result = await manager.prefetch(MODEL, ("a",), deadline_s=0.05)
            await asyncio.sleep(0)
            assert result.accepted
            assert result.timed_out
            assert result.completed == ()
            assert storage.cancelled == 1
            snapshot = manager.snapshot()
            assert snapshot.scratch_bytes == 0
            assert snapshot.active_shard_bytes == 0
            assert snapshot.cached_shards == 0
            assert snapshot.prefetch_misses == 1
        finally:
            storage.release.set()
            await manager.close()

    _run(scenario())


def test_telemetry_peak_never_exceeds_budget_during_load_and_eviction() -> None:
    manifest = _manifest(
        shards=(_shard("a"), _shard("b")),
        bytes_per_token=1,
        fixed_bytes=0,
    )
    budget = 12

    async def scenario() -> None:
        storage = FakeStorage()
        manager = ModelShardManager(
            ShardCatalog((manifest,)),
            storage,
            ram_budget_bytes=budget,
            memory_available_bytes=lambda: 10**9,
            external_model_bytes=lambda: 2,
            scratch_overhead_bytes=2,
        )
        try:
            manager.set_external_model_bytes(2)
            for shard_id in ("a", "b"):
                async with manager.request(MODEL, (shard_id,), context_tokens=4):
                    snapshot = manager.snapshot()
                    assert snapshot.peak_accounted_bytes <= budget
                    assert snapshot.budget_violations == 0
                    assert snapshot.accounted_bytes == (
                        snapshot.active_shard_bytes
                        + snapshot.mmap_resident_bytes
                        + snapshot.reserved_kv_bytes
                        + snapshot.scratch_bytes
                        + snapshot.external_loaded_model_bytes
                    )
                assert manager.snapshot().peak_accounted_bytes <= budget
            snapshot = manager.snapshot()
            assert snapshot.peak_accounted_bytes == budget
            assert snapshot.evictions == 1
            assert snapshot.budget_violations == 0
        finally:
            await manager.close()

    _run(scenario())


def test_close_fails_while_request_leases_are_active() -> None:
    manifest = _manifest(shards=(_shard("a"),), bytes_per_token=0)

    async def scenario() -> None:
        storage = FakeStorage()
        manager = _manager(ShardCatalog((manifest,)), storage, budget=4)
        request = await manager.open_request(ShardRequestPlan(model=MODEL, shard_ids=("a",)))
        try:
            with pytest.raises(RuntimeError, match="active request leases"):
                await manager.close()
            assert request.leases["a"].active
            assert request.leases["a"].read() == b"a" * 4
        finally:
            await request.release()
        await manager.close()
        with pytest.raises(RuntimeError, match="manager is closed"):
            await manager.open_request(ShardRequestPlan(model=MODEL))

    _run(scenario())
