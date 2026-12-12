# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Deterministic, prompt-free simulation on top of the real shard manager.

The blobs in this module are small deterministic byte files, not GGUF weights and not
model inference.  Expert selection is explicitly hypothetical.  Capability checks cover
only shard-plan integrity, blob integrity, and completion of the synthetic token schedule.
"""

from __future__ import annotations

import asyncio
import hashlib
import tempfile
from collections.abc import AsyncGenerator, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Literal

from literesident.models.sharding.manager import ModelShardManager, ShardRequestPlan
from literesident.models.sharding.manifest import (
    KVCacheProfile,
    ModelManifest,
    ShardCatalog,
    ShardKind,
    ShardSpec,
)
from literesident.models.sharding.storage import (
    ByteShardStorage,
    MmapShardStorage,
    ShardStorage,
)

MIB = 1024**2
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_CONTEXT_TOKENS = 64
DEFAULT_TOKEN_INTERVAL_MS = 1.0
STRATEGIES = (
    "full_ram",
    "mmap",
    "expert_ssd",
    "semantic_prefetch",
    "resident_retrieval",
)
CAPABILITY_CHECKS = (
    "requested_shards_leased",
    "blob_digests_match",
    "hypothetical_expert_plan_followed",
    "all_shard_outputs_delivered",
    "correct_synthetic_completion",
    "prompt_free_trace",
)
CAPABILITY_SCOPE = (
    "projected SYSTEM capability: shard-plan integrity, blob integrity, complete "
    "shard-output delivery, and correct synthetic completion; not model quality"
)


@dataclass(frozen=True)
class _Blueprint:
    key: str
    kind: ShardKind
    size_bytes: int
    dependencies: tuple[str, ...]
    residency: Literal["resident", "stream", "on_demand", "prefetch"]
    evictable: bool
    task_tags: tuple[str, ...]
    layer: int | None = None
    expert_id: int | None = None
    adapter_task: str | None = None


def _write_synthetic_blob(path: Path, shard_id: str, size_bytes: int) -> str:
    """Write reproducible bytes and return the digest of the file actually written."""
    pattern = hashlib.sha256(shard_id.encode("utf-8")).digest()
    block = pattern * 4096
    digest = hashlib.sha256()
    remaining = size_bytes
    with path.open("wb") as stream:
        while remaining:
            chunk = block[: min(remaining, len(block))]
            stream.write(chunk)
            digest.update(chunk)
            remaining -= len(chunk)
    return f"sha256:{digest.hexdigest()}"


@dataclass
class SyntheticCorpus:
    """A real temporary file corpus and a synthetic manifest for one base manifest."""

    base_manifest: ModelManifest
    manifest: ModelManifest
    catalog: ShardCatalog
    root: Path
    _temporary: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)

    @classmethod
    def create(
        cls,
        catalog: ShardCatalog,
        model: str = DEFAULT_MODEL,
        *,
        root: str | Path | None = None,
        expert_count: int = 24,
    ) -> SyntheticCorpus:
        """Resolve ``model`` through ``catalog`` and write a 12.375 MiB corpus.

        A supplied root is left in place on close.  Without one, a TemporaryDirectory
        owns the files and removes them when the context exits.
        """
        if not 16 <= expert_count <= 32:
            raise ValueError("expert_count must be between 16 and 32")
        base = catalog.get(model)
        if base.kv_profile.bytes_per_token is None:
            raise ValueError(f"{base.name} has no KV bytes/token profile")

        temporary: tempfile.TemporaryDirectory[str] | None = None
        if root is None:
            temporary = tempfile.TemporaryDirectory(prefix="literesident-shards-")
            corpus_root = Path(temporary.name)
        else:
            corpus_root = Path(root).resolve()
        corpus_root.mkdir(parents=True, exist_ok=True)
        blobs_root = corpus_root / "blobs"
        blobs_root.mkdir(parents=True, exist_ok=True)

        name = base.name
        core_id = f"{name}:synthetic:dense:core:0"
        dense_ids = tuple(
            f"{name}:synthetic:dense:layer:{layer}:0" for layer in range(4)
        )

        blueprints: list[_Blueprint] = [
            _Blueprint(
                key="dense:core",
                kind="dense_layer",
                size_bytes=2 * MIB,
                dependencies=(),
                residency="resident",
                evictable=False,
                task_tags=("inference",),
            )
        ]
        for layer in range(len(dense_ids)):
            dependencies = (core_id,) if layer == 0 else (dense_ids[layer - 1],)
            blueprints.append(
                _Blueprint(
                    key=f"dense:layer:{layer}",
                    kind="dense_layer",
                    size_bytes=512 * 1024,
                    dependencies=dependencies,
                    residency="resident",
                    evictable=False,
                    task_tags=("inference",),
                    layer=layer,
                )
            )
        for expert in range(expert_count):
            blueprints.append(
                _Blueprint(
                    key=f"moe_expert:{expert}",
                    kind="moe_expert",
                    size_bytes=256 * 1024,
                    dependencies=(core_id, dense_ids[-1]),
                    residency="on_demand",
                    evictable=True,
                    task_tags=("inference",),
                    expert_id=expert,
                )
            )
        for task in ("code", "math", "writing"):
            blueprints.append(
                _Blueprint(
                    key=f"adapter:{task}",
                    kind="adapter",
                    size_bytes=128 * 1024,
                    dependencies=(core_id,),
                    residency="on_demand",
                    evictable=True,
                    task_tags=("inference", task),
                    adapter_task=task,
                )
            )
        for index in range(4):
            blueprints.append(
                _Blueprint(
                    key=f"knowledge_index:{index}",
                    kind="knowledge_index",
                    size_bytes=512 * 1024,
                    dependencies=(core_id,),
                    residency="prefetch",
                    evictable=True,
                    task_tags=("inference", "retrieval"),
                )
            )

        shards: list[ShardSpec] = []
        try:
            for number, blueprint in enumerate(blueprints):
                shard_id = f"{name}:synthetic:{blueprint.key}:0"
                pending = blobs_root / f"pending-{number}.bin"
                source_digest = _write_synthetic_blob(
                    pending, shard_id, blueprint.size_bytes
                )
                final_path = blobs_root / f"sha256-{source_digest.removeprefix('sha256:')}"
                pending.replace(final_path)
                metadata: dict[str, Any] = {
                    "synthetic": True,
                    "hypothetical": True,
                    "projected": True,
                    "is_gguf": False,
                    "format": "deterministic-synthetic-bytes",
                    "base_model": name,
                    "expert_routing_observed": False,
                }
                if blueprint.kind == "moe_expert":
                    metadata["routing"] = "hypothetical"
                if blueprint.adapter_task is not None:
                    metadata["adapter_task"] = blueprint.adapter_task
                shards.append(
                    ShardSpec(
                        id=shard_id,
                        model=name,
                        kind=blueprint.kind,
                        uri=f"blob://{source_digest}",
                        size_bytes=blueprint.size_bytes,
                        source_digest=source_digest,
                        layer_start=blueprint.layer,
                        layer_end=blueprint.layer,
                        expert_ids=(
                            (blueprint.expert_id,)
                            if blueprint.expert_id is not None
                            else ()
                        ),
                        dependencies=blueprint.dependencies,
                        residency=blueprint.residency,
                        evictable=blueprint.evictable,
                        task_tags=blueprint.task_tags,
                        tensor_count=1,
                        provenance="synthetic",
                        metadata=metadata,
                    )
                )

            total_bytes = sum(shard.size_bytes for shard in shards)
            installed_names = tuple(
                sorted(
                    {
                        str(value)
                        for value in base.metadata.get(
                            "installed_names", (name, *base.aliases)
                        )
                    }
                )
            )
            manifest_digest = hashlib.sha256(
                "\0".join(
                    (
                        str(base.digest or ""),
                        name,
                        *(shard.source_digest or "" for shard in shards),
                    )
                ).encode("utf-8")
            ).hexdigest()
            kv_profile: KVCacheProfile = base.kv_profile.model_copy(
                update={"model": name, "source": "synthetic"}
            )
            manifest = ModelManifest(
                name=name,
                aliases=base.aliases,
                digest=f"sha256:{manifest_digest}",
                architecture=base.architecture,
                parameter_count=base.parameter_count,
                quantization=base.quantization,
                context_tokens=kv_profile.context_tokens,
                source_size_bytes=total_bytes,
                source_uri=f"synthetic://{name}",
                source_digest=f"sha256:{manifest_digest}",
                provenance="synthetic",
                shards=tuple(shards),
                kv_profile=kv_profile,
                metadata={
                    "synthetic": True,
                    "hypothetical": True,
                    "projected": True,
                    "expert_routing_observed": False,
                    "base_model": name,
                    "base_manifest_digest": base.digest,
                    "base_source_size_bytes": base.source_size_bytes,
                    "parameter_count": base.parameter_count,
                    "parameter_count_source": "base manifest metadata, not synthetic weights",
                    "quantization": base.quantization,
                    "architecture": base.architecture,
                    "kv_bytes_per_token": base.kv_profile.bytes_per_token,
                    "kv_source": "base manifest bytes/token with synthetic provenance",
                    "installed_names": list(installed_names),
                    "inventory_entry_count": len(installed_names),
                    "synthetic_file_count": len(shards),
                    "synthetic_file_bytes": total_bytes,
                    "capability_scope": CAPABILITY_SCOPE,
                },
            )
        except BaseException:
            if temporary is not None:
                temporary.cleanup()
            raise
        return cls(
            base_manifest=base,
            manifest=manifest,
            catalog=ShardCatalog((manifest,)),
            root=corpus_root,
            _temporary=temporary,
        )

    @property
    def shards_by_id(self) -> dict[str, ShardSpec]:
        return {shard.id: shard for shard in self.manifest.shards}

    @property
    def dense_ids(self) -> tuple[str, ...]:
        return tuple(
            shard.id for shard in self.manifest.shards if shard.kind == "dense_layer"
        )

    @property
    def dense_core_id(self) -> str:
        return self.dense_ids[0]

    @property
    def experts(self) -> tuple[ShardSpec, ...]:
        return tuple(
            shard for shard in self.manifest.shards if shard.kind == "moe_expert"
        )

    @property
    def expert_shard_by_id(self) -> dict[int, str]:
        return {shard.expert_ids[0]: shard.id for shard in self.experts}

    @property
    def adapters(self) -> tuple[ShardSpec, ...]:
        return tuple(shard for shard in self.manifest.shards if shard.kind == "adapter")

    @property
    def adapter_for_task(self) -> dict[str, str]:
        return {
            str(shard.metadata["adapter_task"]): shard.id
            for shard in self.adapters
            if "adapter_task" in shard.metadata
        }

    @property
    def knowledge_indexes(self) -> tuple[ShardSpec, ...]:
        return tuple(
            shard for shard in self.manifest.shards if shard.kind == "knowledge_index"
        )

    @property
    def total_file_bytes(self) -> int:
        return sum(shard.size_bytes for shard in self.manifest.shards)

    def storage(self, mode: Literal["bytes", "mmap"] = "bytes") -> ShardStorage:
        if mode == "bytes":
            return ByteShardStorage(self.root)
        if mode == "mmap":
            return MmapShardStorage(self.root)
        raise ValueError(f"unknown storage mode: {mode}")

    def close(self) -> None:
        if not self._closed:
            if self._temporary is not None:
                self._temporary.cleanup()
            self._closed = True

    def __enter__(self) -> SyntheticCorpus:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> SyntheticCorpus:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class HypotheticalRoute:
    """A deterministic route with no prompt text attached."""

    prompt_hash: str
    route_digest: str
    seed: int
    task_tags: tuple[str, ...]
    required_expert_ids: tuple[int, ...]
    expert_shard_ids: tuple[str, ...]
    adapter_shard_id: str | None
    index_shard_id: str | None
    selected_shard_ids: tuple[str, ...]
    hypothetical: bool = True
    synthetic: bool = True
    projected: bool = True
    expert_routing_observed: bool = False

    @property
    def required_shard_ids(self) -> tuple[str, ...]:
        return self.selected_shard_ids

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_shard_ids"] = list(self.required_shard_ids)
        return data


class HypotheticalRouter:
    """Select two experts from SHA256(seed + ':' + prompt), never from a model."""

    def __init__(self, corpus: SyntheticCorpus, seed: int = 7) -> None:
        self.corpus = corpus
        self.seed = seed

    def route(
        self, prompt: str, task_tags: tuple[str, ...] = ("inference",)
    ) -> HypotheticalRoute:
        digest = hashlib.sha256(f"{self.seed}:{prompt}".encode()).digest()
        tags = tuple(
            dict.fromkeys(
                ("inference", *(tag.strip().lower() for tag in task_tags if tag.strip()))
            )
        )
        experts = self.corpus.experts
        first = int.from_bytes(digest[:16], "big") % len(experts)
        second_offset = int.from_bytes(digest[16:], "big") % (len(experts) - 1)
        second = second_offset + int(second_offset >= first)
        required_experts = tuple(sorted((first, second)))
        expert_shards = tuple(
            self.corpus.expert_shard_by_id[expert] for expert in required_experts
        )

        adapter_id = next(
            (
                self.corpus.adapter_for_task[task]
                for task in tags
                if task in self.corpus.adapter_for_task
            ),
            None,
        )
        index_id = None
        if "retrieval" in tags:
            indexes = self.corpus.knowledge_indexes
            index_id = indexes[digest[-1] % len(indexes)].id
        selected = tuple(
            dict.fromkeys(
                shard_id
                for shard_id in (
                    *expert_shards,
                    adapter_id,
                    index_id,
                )
                if shard_id is not None
            )
        )
        return HypotheticalRoute(
            prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            route_digest=digest.hex(),
            seed=self.seed,
            task_tags=tags,
            required_expert_ids=required_experts,
            expert_shard_ids=expert_shards,
            adapter_shard_id=adapter_id,
            index_shard_id=index_id,
            selected_shard_ids=selected,
        )


@dataclass(frozen=True)
class ShardOutput:
    shard_id: str
    kind: ShardKind
    sequence: int
    bytes_read: int
    digest: str | None
    expected_digest: str | None
    verified: bool
    synthetic: bool = True
    hypothetical: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SimulationTrace:
    strategy: str
    model: str
    prompt_hash: str
    seed: int
    required_expert_ids: tuple[int, ...]
    loaded_expert_ids: tuple[int, ...]
    avoided_expert_ids: tuple[int, ...]
    selected_shard_ids: tuple[str, ...]
    loaded_shard_ids: tuple[str, ...]
    shard_digests: dict[str, str]
    shard_outputs: tuple[ShardOutput, ...]
    latency_s: float
    tokens: int
    tokens_per_second: float
    token_interval_ms: float
    bytes_hashed: int
    capability_checks: dict[str, bool]
    capability_score: float
    correct_completion: bool
    pressure_affected: bool
    used_prefetch: bool
    hypothetical: bool = True
    projected: bool = True
    simulated: bool = True
    expert_routing_observed: bool = False

    @property
    def actually_loaded_expert_ids(self) -> tuple[int, ...]:
        return self.loaded_expert_ids

    @property
    def all_shard_outputs_delivered(self) -> bool:
        return (
            tuple(output.shard_id for output in self.shard_outputs) == self.loaded_shard_ids
            and tuple(output.sequence for output in self.shard_outputs)
            == tuple(range(1, len(self.shard_outputs) + 1))
            and sum(output.bytes_read for output in self.shard_outputs) == self.bytes_hashed
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["all_shard_outputs_delivered"] = self.all_shard_outputs_delivered
        data["actually_loaded_expert_ids"] = list(self.loaded_expert_ids)
        data["required_expert_ids"] = list(self.required_expert_ids)
        data["loaded_expert_ids"] = list(self.loaded_expert_ids)
        data["avoided_expert_ids"] = list(self.avoided_expert_ids)
        data["selected_shard_ids"] = list(self.selected_shard_ids)
        data["loaded_shard_ids"] = list(self.loaded_shard_ids)
        data["shard_outputs"] = [output.to_dict() for output in self.shard_outputs]
        return data


class SimulationExecutor:
    """Acquire real leases, hash real bytes, and run a synthetic token schedule."""

    def __init__(
        self,
        corpus: SyntheticCorpus,
        manager: ModelShardManager | None = None,
        *,
        context_tokens: int = DEFAULT_CONTEXT_TOKENS,
        token_interval_ms: float = DEFAULT_TOKEN_INTERVAL_MS,
    ) -> None:
        if context_tokens < 1:
            raise ValueError("context_tokens must be positive")
        if token_interval_ms < 0:
            raise ValueError("token_interval_ms cannot be negative")
        if context_tokens > corpus.manifest.context_tokens:
            raise ValueError(
                f"context {context_tokens} exceeds {corpus.manifest.name}'s "
                f"{corpus.manifest.context_tokens} limit"
            )
        self.corpus = corpus
        self.manager = manager
        self.context_tokens = context_tokens
        self.token_interval_ms = token_interval_ms

    async def stream(
        self,
        route: HypotheticalRoute,
        *,
        strategy: str,
        selected_shard_ids: tuple[str, ...] | None = None,
        avoided_expert_ids: tuple[int, ...] = (),
        manager: ModelShardManager | None = None,
    ) -> AsyncGenerator[ShardOutput | SimulationTrace, None]:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy: {strategy}")
        active_manager = manager or self.manager
        if active_manager is None:
            raise ValueError("a ModelShardManager is required")
        selected = tuple(
            dict.fromkeys(
                selected_shard_ids
                if selected_shard_ids is not None
                else (*self.corpus.dense_ids, *route.selected_shard_ids)
            )
        )
        avoided = tuple(sorted(set(avoided_expert_ids)))
        started = perf_counter()
        async with active_manager.request(
            ShardRequestPlan(
                model=self.corpus.manifest.name,
                task_tags=route.task_tags,
                context_tokens=self.context_tokens,
                prompt_hash=route.prompt_hash,
            )
        ) as request:
            await request.acquire(selected)
            loaded_shard_ids = tuple(request.leases)
            loaded_experts = tuple(
                sorted(
                    {
                        expert
                        for shard_id in loaded_shard_ids
                        for expert in self.corpus.shards_by_id[shard_id].expert_ids
                    }
                )
            )
            shard_digests: dict[str, str] = {}
            shard_outputs: list[ShardOutput] = []
            bytes_hashed = 0
            blob_integrity = True
            for shard_id, lease in request.leases.items():
                shard = self.corpus.shards_by_id[shard_id]
                error = None
                try:
                    payload = lease.read()
                    actual = f"sha256:{hashlib.sha256(payload).hexdigest()}"
                except Exception as exc:
                    payload = b""
                    actual = None
                    error = f"{type(exc).__name__}: {exc}"
                bytes_hashed += len(payload)
                verified = actual is not None and actual == shard.source_digest
                if actual is not None:
                    shard_digests[shard_id] = actual
                blob_integrity = blob_integrity and verified
                output = ShardOutput(
                    shard_id=shard_id,
                    kind=shard.kind,
                    sequence=len(shard_outputs) + 1,
                    bytes_read=len(payload),
                    digest=actual,
                    expected_digest=shard.source_digest,
                    verified=verified,
                    error=error,
                )
                shard_outputs.append(output)
                yield output

            outputs_complete = (
                tuple(output.shard_id for output in shard_outputs) == loaded_shard_ids
                and tuple(output.sequence for output in shard_outputs)
                == tuple(range(1, len(shard_outputs) + 1))
                and sum(output.bytes_read for output in shard_outputs) == bytes_hashed
            )
            plan_integrity = set(selected).issubset(request.leases)
            if strategy == "resident_retrieval":
                expert_plan_integrity = (
                    set(avoided) == set(route.required_expert_ids)
                    and set(loaded_experts).isdisjoint(route.required_expert_ids)
                )
            else:
                expert_plan_integrity = (
                    set(route.required_expert_ids).issubset(loaded_experts)
                    and not avoided
                )

            if self.token_interval_ms:
                await asyncio.sleep(self.token_interval_ms * self.context_tokens / 1000)
            latency_s = perf_counter() - started
            tokens_per_second = (
                self.context_tokens / latency_s if latency_s > 0 else 0.0
            )
            active_manager.record_generation(
                request,
                latency_s=latency_s,
                tokens_per_second=tokens_per_second,
            )
            correct_completion = (
                plan_integrity
                and blob_integrity
                and expert_plan_integrity
                and outputs_complete
            )
            checks = {
                "requested_shards_leased": plan_integrity,
                "blob_digests_match": blob_integrity,
                "hypothetical_expert_plan_followed": expert_plan_integrity,
                "all_shard_outputs_delivered": outputs_complete,
                "correct_synthetic_completion": correct_completion,
                "prompt_free_trace": True,
            }
            score = sum(checks.values()) / len(checks)
            pressure_affected = request.pressure_affected
            used_prefetch = request.used_prefetch

        yield SimulationTrace(
            strategy=strategy,
            model=self.corpus.manifest.name,
            prompt_hash=route.prompt_hash,
            seed=route.seed,
            required_expert_ids=route.required_expert_ids,
            loaded_expert_ids=loaded_experts,
            avoided_expert_ids=avoided,
            selected_shard_ids=selected,
            loaded_shard_ids=loaded_shard_ids,
            shard_digests=shard_digests,
            shard_outputs=tuple(shard_outputs),
            latency_s=latency_s,
            tokens=self.context_tokens,
            tokens_per_second=tokens_per_second,
            token_interval_ms=self.token_interval_ms,
            bytes_hashed=bytes_hashed,
            capability_checks=checks,
            capability_score=score,
            correct_completion=correct_completion,
            pressure_affected=pressure_affected,
            used_prefetch=used_prefetch,
        )

    async def execute(
        self,
        route: HypotheticalRoute,
        *,
        strategy: str,
        selected_shard_ids: tuple[str, ...] | None = None,
        avoided_expert_ids: tuple[int, ...] = (),
        manager: ModelShardManager | None = None,
        on_shard_output: Callable[[ShardOutput], None] | None = None,
    ) -> SimulationTrace:
        completion: SimulationTrace | None = None
        outputs: list[ShardOutput] = []
        stream = self.stream(
            route,
            strategy=strategy,
            selected_shard_ids=selected_shard_ids,
            avoided_expert_ids=avoided_expert_ids,
            manager=manager,
        )
        try:
            async for event in stream:
                if isinstance(event, ShardOutput):
                    if completion is not None:
                        raise RuntimeError(
                            "simulation emitted a shard output after completion"
                        )
                    outputs.append(event)
                    if on_shard_output is not None:
                        on_shard_output(event)
                elif isinstance(event, SimulationTrace):
                    if completion is not None:
                        raise RuntimeError("simulation emitted more than one completion")
                    completion = event
                else:
                    raise RuntimeError(
                        f"simulation emitted an unexpected event: {type(event).__name__}"
                    )
        finally:
            await stream.aclose()
        if completion is None:
            raise RuntimeError("simulation ended without a completion")
        if tuple(outputs) != completion.shard_outputs:
            raise RuntimeError("simulation completion does not match the delivered shard outputs")
        if not completion.all_shard_outputs_delivered:
            raise RuntimeError(
                f"simulation delivered {len(outputs)} of "
                f"{len(completion.loaded_shard_ids)} leased shard outputs"
            )
        return completion

    async def run(
        self,
        route: HypotheticalRoute,
        *,
        strategy: str,
        selected_shard_ids: tuple[str, ...] | None = None,
        avoided_expert_ids: tuple[int, ...] = (),
        manager: ModelShardManager | None = None,
        on_shard_output: Callable[[ShardOutput], None] | None = None,
    ) -> SimulationTrace:
        """Alias for :meth:`execute` for callers that prefer run terminology."""
        return await self.execute(
            route,
            strategy=strategy,
            selected_shard_ids=selected_shard_ids,
            avoided_expert_ids=avoided_expert_ids,
            manager=manager,
            on_shard_output=on_shard_output,
        )
