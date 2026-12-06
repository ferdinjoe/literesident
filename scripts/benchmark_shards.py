"""Benchmark five shard strategies with a deterministic synthetic small-model corpus.

No strategy contacts a model backend.  ``--live-small`` is the sole opt-in path that
uses Ollama, and it records one CPU-only qwen3.5:4b trace without claiming that expert
routing was observed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

<<<<<<< HEAD
from literesident.config import ConfigError, Settings, load_settings
from literesident.models.base import BackendError, GenerationRequest
from literesident.models.ollama import OllamaBackend
from literesident.models.sharding.manager import ModelShardManager, ShardRequestPlan
from literesident.models.sharding.manifest import ManifestError, ModelManifest, ShardCatalog
from literesident.models.sharding.simulation import (
=======
from qwencpu.config import ConfigError, Settings, load_settings
from qwencpu.models.base import BackendError, GenerationRequest
from qwencpu.models.ollama import OllamaBackend
from qwencpu.models.sharding.manager import ModelShardManager, ShardRequestPlan
from qwencpu.models.sharding.manifest import ManifestError, ModelManifest, ShardCatalog
from qwencpu.models.sharding.simulation import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    CAPABILITY_CHECKS,
    CAPABILITY_SCOPE,
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TOKEN_INTERVAL_MS,
    MIB,
    STRATEGIES,
    HypotheticalRoute,
    HypotheticalRouter,
    ShardOutput,
    SimulationExecutor,
    SyntheticCorpus,
)

GIB = 1024**3


@dataclass(frozen=True)
class SuiteCase:
    case_id: str
    task_tags: tuple[str, ...]
    prompt: str
    description: str


CAPABILITY_SUITE = (
    SuiteCase(
        "retrieval-admission",
        ("retrieval",),
        "Retrieve the synthetic cache-admission index entry and verify its shard digest.",
        "projected retrieval-plan completion",
    ),
    SuiteCase(
        "code-adapter",
        ("code",),
        "Apply the hypothetical code adapter and complete the synthetic checksum routine.",
        "projected adapter-plan completion",
    ),
    SuiteCase(
        "math-adapter",
        ("math",),
        "Apply the hypothetical math adapter and verify the synthetic byte total.",
        "projected adapter-plan completion",
    ),
    SuiteCase(
        "dense-inference",
        ("inference",),
        "Complete the synthetic dense plan with two hypothetical expert shards.",
        "projected dense/expert-plan completion",
    ),
    SuiteCase(
        "retrieval-code",
        ("retrieval", "code"),
        "Use the synthetic retrieval index and hypothetical code adapter together.",
        "projected combined-plan completion",
    ),
    SuiteCase(
        "multilingual-inference",
        ("inference", "multilingual"),
        "Complete the synthetic multilingual inference plan without a task adapter.",
        "projected multilingual-plan completion",
    ),
    SuiteCase(
        "long-context",
        ("inference", "long_context"),
        "Complete the synthetic context schedule and verify every leased shard.",
        "projected context-plan completion",
    ),
    SuiteCase(
        "writing-retrieval",
        ("writing", "retrieval"),
        "Use the synthetic writing adapter and retrieval index in one shard plan.",
        "projected combined-plan completion",
    ),
)


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def _ordered_union(groups: list[tuple[str, ...]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(shard_id for group in groups for shard_id in group))


def _installed_names(manifest: ModelManifest) -> tuple[str, ...]:
    values = manifest.metadata.get("installed_names")
    if not isinstance(values, list):
        values = [manifest.name, *manifest.aliases]
    return tuple(sorted({str(value) for value in values}))


def _unique_manifests(catalog: ShardCatalog) -> tuple[ModelManifest, ...]:
    unique: list[ModelManifest] = []
    seen: set[str] = set()
    for manifest in catalog.manifests:
        key = manifest.digest or f"name:{manifest.name}"
        if key not in seen:
            seen.add(key)
            unique.append(manifest)
    return tuple(unique)


def _inventory_report(catalog: ShardCatalog, manifest_path: Path) -> dict[str, Any]:
    groups = [
        {
            "manifest": manifest.name,
            "digest": manifest.digest,
            "aliases": list(manifest.aliases),
            "installed_names": list(_installed_names(manifest)),
            "shard_count": len(manifest.shards),
        }
        for manifest in catalog.manifests
    ]
    installed_names = sorted(
        {name for manifest in catalog.manifests for name in _installed_names(manifest)}
    )
    return {
        "manifest_path": str(manifest_path.resolve()),
        "manifest_count": len(catalog.manifests),
        "unique_manifest_count": len(_unique_manifests(catalog)),
        "installed_name_count": len(installed_names),
        "installed_names": installed_names,
        "groups": groups,
    }


def _suite_requests(
    router: HypotheticalRouter, repeats: int
) -> list[tuple[SuiteCase, str, HypotheticalRoute]]:
    requests: list[tuple[SuiteCase, str, HypotheticalRoute]] = []
    for index in range(repeats):
        case = CAPABILITY_SUITE[index % len(CAPABILITY_SUITE)]
        route = router.route(case.prompt, case.task_tags)
        requests.append((case, case.prompt, route))
    return requests


def _suite_required_shards(
    corpus: SyntheticCorpus, routes: list[HypotheticalRoute]
) -> tuple[str, ...]:
    return _ordered_union(
        [
            corpus.dense_ids,
            *(route.selected_shard_ids for route in routes),
        ]
    )


def _ram_budget(
    corpus: SyntheticCorpus,
    required_shards: tuple[str, ...],
    *,
    context_tokens: int,
    pressure_threshold: float,
) -> int:
    by_id = corpus.shards_by_id
    union_bytes = sum(by_id[shard_id].size_bytes for shard_id in required_shards)
    profile = corpus.manifest.kv_profile
    if profile.bytes_per_token is None:
        raise ValueError(f"{corpus.manifest.name} has no KV bytes/token profile")
    kv_bytes = profile.fixed_bytes + profile.bytes_per_token * context_tokens
    # One MiB of headroom keeps the full-RAM baseline below the configured pressure line.
    return math.ceil((union_bytes + kv_bytes + MIB) / pressure_threshold)


async def _preload(
    manager: ModelShardManager,
    corpus: SyntheticCorpus,
    shard_ids: tuple[str, ...],
    *,
    context_tokens: int,
) -> None:
    prompt_hash = hashlib.sha256(b"synthetic-shard-preload").hexdigest()
    async with manager.request(
        ShardRequestPlan(
            model=corpus.manifest.name,
            task_tags=("benchmark-preload",),
            context_tokens=context_tokens,
            prompt_hash=prompt_hash,
        )
    ) as request:
        await request.acquire(shard_ids)


def _selected_shards(
    strategy: str, corpus: SyntheticCorpus, route: HypotheticalRoute
) -> tuple[str, ...]:
    if strategy == "resident_retrieval":
        return tuple(
            dict.fromkeys(
                (
                    corpus.dense_core_id,
                    *((route.index_shard_id,) if route.index_shard_id else ()),
                )
            )
        )
    return _ordered_union([corpus.dense_ids, route.selected_shard_ids])


def _strategy_report(
    *,
    strategy: str,
    corpus: SyntheticCorpus,
    settings: Settings,
    context_tokens: int,
    budget_bytes: int,
    preload_shards: tuple[str, ...],
    preload_latency_s: float,
    records: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    snapshot: Any,
    request_count: int,
) -> dict[str, Any]:
    latencies = [record["latency_s"] for record in records if "latency_s" in record]
    total_tokens = sum(record.get("tokens", 0) for record in records)
    total_latency = sum(latencies)
    peak_gib = snapshot.peak_accounted_bytes / GIB
    passed_checks = sum(
        sum(record["capability_checks"].values())
        for record in records
        if "capability_checks" in record
    )
    expected_checks = request_count * len(CAPABILITY_CHECKS)
    capability_score = passed_checks / expected_checks if expected_checks else 0.0
    expected_shard_outputs = sum(
        len(record.get("loaded_shard_ids", ())) for record in records
    )
    incomplete_responses = sum(
        not record.get("all_shard_outputs_delivered", False) for record in records
    )
    misses = (
        snapshot.cold_misses + snapshot.eviction_misses + snapshot.dependency_misses
    )
    avoided_experts = sorted(
        {
            expert
            for record in records
            for expert in record.get("avoided_expert_ids", ())
        }
    )
    request_errors = [error for error in errors if "request_number" in error]
    return {
        "strategy": strategy,
        "projected": True,
        "synthetic": True,
        "hypothetical": True,
        "expert_routing_observed": False,
        "storage_mode": "mmap" if strategy == "mmap" else "bytes",
        "expected_requests": request_count,
        "attempted_requests": len(records) + len(request_errors),
        "measured_requests": len(records),
        "failed_requests": len(request_errors),
        "completed_responses": len(records),
        "expected_shard_outputs": expected_shard_outputs,
        "shard_output_count": sum(
            len(record.get("shard_outputs", ())) for record in records
        ),
        "incomplete_responses": incomplete_responses,
        "all_responses_complete": (
            len(records) == request_count and incomplete_responses == 0
        ),
        "p50_latency_ms": (
            _percentile(latencies, 0.50) * 1000
            if _percentile(latencies, 0.50) is not None
            else None
        ),
        "p95_latency_ms": (
            _percentile(latencies, 0.95) * 1000
            if _percentile(latencies, 0.95) is not None
            else None
        ),
        "mean_latency_ms": (total_latency / len(latencies) * 1000) if latencies else None,
        "tokens": total_tokens,
        "tokens_per_second": (total_tokens / total_latency) if total_latency else None,
        "peak_accounted_gib": peak_gib,
        "ram_budget_gib": budget_bytes / GIB,
        "bytes_read": snapshot.actual_bytes_read,
        "logical_bytes_loaded": snapshot.logical_bytes,
        "mmap_bytes": snapshot.mmap_bytes,
        "application_bytes_hashed": sum(
            record.get("bytes_hashed", 0) for record in records
        ),
        "cache_metrics": {
            "hits": snapshot.hits,
            "cold_misses": snapshot.cold_misses,
            "eviction_misses": snapshot.eviction_misses,
            "dependency_misses": snapshot.dependency_misses,
            "loads": snapshot.loads,
            "load_failures": snapshot.load_failures,
            "evictions": snapshot.evictions,
            "affinity_evictions": snapshot.affinity_evictions,
            "hit_rate": snapshot.hits / (snapshot.hits + misses)
            if snapshot.hits + misses
            else None,
        },
        "prefetch_metrics": {
            "attempts": snapshot.prefetch_attempts,
            "hits": snapshot.prefetch_hits,
            "misses": snapshot.prefetch_misses,
            "precision": snapshot.prefetch_precision,
            "request_hits": snapshot.request_prefetch_hits,
            "requests_with_prefetch": snapshot.requests_with_prefetch,
            "request_hit_rate": snapshot.request_prefetch_hit_rate,
            "latency_s": sum(record.get("prefetch_latency_s", 0.0) for record in records),
        },
        "pressure_request_rate": snapshot.ram_pressure_request_rate,
        "ram_pressure_events": snapshot.ram_pressure_events,
        "capability_score": capability_score,
        "capability_per_gib": capability_score / peak_gib if peak_gib else None,
        "capability_scope": CAPABILITY_SCOPE,
        "correct_completions": sum(
            bool(record.get("correct_completion")) for record in records
        ),
        "avoided_hypothetical_expert_ids": avoided_experts,
        "avoided_hypothetical_expert_requests": sum(
            bool(record.get("avoided_expert_ids")) for record in records
        ),
        "rejected_admissions": snapshot.rejected_admissions,
        "budget_violations": snapshot.budget_violations,
        "active_lease_evictions": snapshot.active_lease_evictions,
        "preload_shard_ids": list(preload_shards),
        "preload_latency_s": preload_latency_s,
        "manager_telemetry": snapshot.model_dump(mode="json"),
        "errors": errors,
        "traces": records,
    }


async def _run_strategy(
    *,
    strategy: str,
    corpus: SyntheticCorpus,
    settings: Settings,
    context_tokens: int,
    token_interval_ms: float,
    budget_bytes: int,
    suite_shards: tuple[str, ...],
    requests: list[tuple[SuiteCase, str, HypotheticalRoute]],
    show_shard_outputs: bool = False,
) -> dict[str, Any]:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    if strategy in ("full_ram", "mmap"):
        preload_shards = suite_shards
    elif strategy in ("expert_ssd", "semantic_prefetch"):
        preload_shards = corpus.dense_ids
    else:
        preload_shards = (corpus.dense_core_id,)

    storage = corpus.storage("mmap" if strategy == "mmap" else "bytes")
    manager = ModelShardManager(
        corpus.catalog,
        storage,
        ram_budget_bytes=budget_bytes,
        min_free_bytes=0,
        memory_available_bytes=lambda: budget_bytes,
        external_model_bytes=lambda: 0,
        max_concurrent_loads=settings.sharding.max_concurrent_loads,
        scratch_overhead_bytes=0,
        pressure_threshold=settings.sharding.pressure_threshold,
        affinity_slots=settings.sharding.affinity_slots,
        prefetch_max_bytes=int(settings.sharding.prefetch_max_mib * MIB),
        prefetch_deadline_s=settings.sharding.prefetch_deadline_s,
    )
    executor = SimulationExecutor(
        corpus,
        manager,
        context_tokens=context_tokens,
        token_interval_ms=token_interval_ms,
    )
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    preload_latency_s = 0.0
    if strategy == "semantic_prefetch":
        try:
            for _, prompt, route in requests:
                manager.register_route(
                    corpus.manifest.name, prompt[:16], route.selected_shard_ids
                )
        except Exception as exc:
            errors.append(
                {
                    "stage": "setup",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
    started = perf_counter()
    try:
        await _preload(
            manager,
            corpus,
            preload_shards,
            context_tokens=context_tokens,
        )
    except Exception as exc:
        errors.append(
            {
                "stage": "preload",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )
    finally:
        preload_latency_s = perf_counter() - started

    for request_number, (case, prompt, route) in enumerate(requests, start=1):
        started = perf_counter()
        prefetch_result = None
        prefetch_latency_s = 0.0
        prefetch_task = None
        if strategy == "semantic_prefetch":
            prefetch_started = perf_counter()
            prefetch_task = asyncio.create_task(
                manager.prefetch_for_prompt(
                    corpus.manifest.name,
                    prompt,
                    task_tags=route.task_tags,
                    deadline_s=settings.sharding.prefetch_deadline_s,
                    context_tokens=context_tokens,
                )
            )
            await asyncio.sleep(0)
        selected = _selected_shards(strategy, corpus, route)
        avoided = (
            route.required_expert_ids
            if strategy == "resident_retrieval"
            else ()
        )
        if show_shard_outputs:
            print(
                f"\nShard stream: {corpus.manifest.name} / {strategy} / "
                f"response {request_number} ({case.case_id})",
                flush=True,
            )
        try:
            try:
                trace = await executor.execute(
                    route,
                    strategy=strategy,
                    selected_shard_ids=selected,
                    avoided_expert_ids=avoided,
                    on_shard_output=(
                        _print_live_shard_output if show_shard_outputs else None
                    ),
                )
            finally:
                if prefetch_task is not None:
                    try:
                        prefetch_result = await prefetch_task
                    finally:
                        prefetch_latency_s = perf_counter() - prefetch_started
        except Exception as exc:
            errors.append(
                {
                    "stage": case.case_id,
                    "request_number": request_number,
                    "case_id": case.case_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
            if show_shard_outputs:
                print(
                    f"  response {request_number}: ERROR "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            continue
        if show_shard_outputs:
            delivery = (
                "all shard outputs delivered"
                if trace.all_shard_outputs_delivered
                else "INCOMPLETE shard output delivery"
            )
            completion = "correct" if trace.correct_completion else "incorrect"
            print(
                f"    {delivery} ({len(trace.shard_outputs)}/"
                f"{len(trace.loaded_shard_ids)}); completion: {completion}; "
                f"tokens={trace.tokens}; capability={trace.capability_score:.3f}",
                flush=True,
            )
        latency_s = perf_counter() - started
        record = trace.to_dict()
        record["request_number"] = request_number
        record["case_id"] = case.case_id
        record["task_tags"] = list(case.task_tags)
        record["executor_latency_s"] = trace.latency_s
        record["latency_s"] = latency_s
        record["tokens_per_second"] = (
            trace.tokens / latency_s if latency_s > 0 else None
        )
        record["prefetch_latency_s"] = prefetch_latency_s
        record["prefetch"] = (
            {
                "accepted": prefetch_result.accepted,
                "requested": list(prefetch_result.requested),
                "completed": list(prefetch_result.completed),
                "timed_out": prefetch_result.timed_out,
                "reason": prefetch_result.reason,
            }
            if prefetch_result is not None
            else None
        )
        records.append(record)
    snapshot = manager.snapshot()
    await manager.close()

    return _strategy_report(
        strategy=strategy,
        corpus=corpus,
        settings=settings,
        context_tokens=context_tokens,
        budget_bytes=budget_bytes,
        preload_shards=preload_shards,
        preload_latency_s=preload_latency_s,
        records=records,
        errors=errors,
        snapshot=snapshot,
        request_count=len(requests),
    )


def _success_gate(
    strategies: dict[str, dict[str, Any]], *, max_p95_ms: float
) -> dict[str, Any]:
    baseline = strategies["full_ram"]
    baseline_efficiency = baseline["capability_per_gib"] or 0.0
    threshold = baseline_efficiency * 1.25
    for report in strategies.values():
        efficiency = report["capability_per_gib"]
        report["efficiency_ratio_vs_full_ram"] = (
            efficiency / baseline_efficiency
            if efficiency is not None and baseline_efficiency
            else None
        )

    efficient = [
        report
        for strategy, report in strategies.items()
        if strategy != "full_ram"
        and report["capability_per_gib"] is not None
        and report["capability_per_gib"] >= threshold
        and report["capability_score"] >= baseline["capability_score"]
        and not report["errors"]
    ]
    p95_candidates = [
        report
        for report in efficient
        if report["p95_latency_ms"] is not None
        and report["p95_latency_ms"] <= max_p95_ms
    ]
    selected = (
        max(
            p95_candidates,
            key=lambda report: (
                report["capability_per_gib"],
                -report["p95_latency_ms"],
            ),
        )
        if p95_candidates
        else None
    )
    reports = list(strategies.values())
    prefetch_reports = [
        report
        for report in reports
        if report["prefetch_metrics"]["attempts"] > 0
    ]
    checks = {
        "capability_per_gib_at_least_1_25x_full_ram": bool(efficient),
        "p95_at_most_max_ms": selected is not None,
        "zero_budget_violations": all(
            report["budget_violations"] == 0 for report in reports
        ),
        "zero_active_lease_evictions": all(
            report["active_lease_evictions"] == 0 for report in reports
        ),
        "prefetch_precision_at_least_0_60_when_applicable": all(
            report["prefetch_metrics"]["precision"] is not None
            and report["prefetch_metrics"]["precision"] >= 0.60
            for report in prefetch_reports
        ),
        "pressure_request_rate_below_0_05": (
            selected is not None
            and selected["pressure_request_rate"] is not None
            and selected["pressure_request_rate"] < 0.05
        ),
        "all_requests_attempted": all(
            report["attempted_requests"] == report["expected_requests"]
            for report in reports
        ),
        "all_responses_complete": all(
            report["all_responses_complete"] for report in reports
        ),
        "zero_strategy_errors": all(not report["errors"] for report in reports),
    }
    return {
        "projected": True,
        "passed": all(checks.values()),
        "selected_strategy": selected["strategy"] if selected else None,
        "baseline_strategy": "full_ram",
        "baseline_capability_per_gib": baseline_efficiency,
        "required_capability_per_gib": threshold,
        "max_p95_ms": max_p95_ms,
        "efficient_strategies": [report["strategy"] for report in efficient],
        "checks": checks,
    }


async def _run_model(
    catalog: ShardCatalog,
    base: ModelManifest,
    settings: Settings,
    *,
    repeats: int,
    context_tokens: int,
    seed: int,
    token_interval_ms: float,
    max_p95_ms: float,
    show_shard_outputs: bool = False,
) -> dict[str, Any]:
    with SyntheticCorpus.create(catalog, base.name) as corpus:
        router = HypotheticalRouter(corpus, seed=seed)
        requests = _suite_requests(router, repeats)
        routes = [route for _, _, route in requests]
        suite_shards = _suite_required_shards(corpus, routes)
        budget_bytes = _ram_budget(
            corpus,
            suite_shards,
            context_tokens=context_tokens,
            pressure_threshold=settings.sharding.pressure_threshold,
        )
        by_id = corpus.shards_by_id
        profile = corpus.manifest.kv_profile
        if profile.bytes_per_token is None:
            raise ValueError(f"{corpus.manifest.name} has no KV bytes/token profile")
        kv_bytes = profile.fixed_bytes + profile.bytes_per_token * context_tokens
        dense_bytes = sum(by_id[shard_id].size_bytes for shard_id in corpus.dense_ids)
        largest_route_bytes = max(
            sum(by_id[shard_id].size_bytes for shard_id in route.selected_shard_ids)
            for route in routes
        )
        streaming_budget_bytes = math.ceil(
            (dense_bytes + largest_route_bytes + kv_bytes + MIB)
            / settings.sharding.pressure_threshold
        )
        strategies: dict[str, dict[str, Any]] = {}
        for strategy in STRATEGIES:
            strategy_budget = (
                budget_bytes if strategy in ("full_ram", "mmap") else streaming_budget_bytes
            )
            strategies[strategy] = await _run_strategy(
                strategy=strategy,
                corpus=corpus,
                settings=settings,
                context_tokens=context_tokens,
                token_interval_ms=token_interval_ms,
                budget_bytes=strategy_budget,
                suite_shards=suite_shards,
                requests=requests,
                show_shard_outputs=show_shard_outputs,
            )
        gate = _success_gate(strategies, max_p95_ms=max_p95_ms)
        return {
            "model": corpus.manifest.name,
            "projected": True,
            "synthetic": True,
            "expert_routing_observed": False,
            "inventory_group": {
                "manifest": base.name,
                "digest": base.digest,
                "aliases": list(base.aliases),
                "installed_names": list(_installed_names(base)),
            },
            "base_metadata": {
                "architecture": base.architecture,
                "parameter_count": base.parameter_count,
                "quantization": base.quantization,
                "kv_bytes_per_token": base.kv_profile.bytes_per_token,
                "base_source_size_bytes": base.source_size_bytes,
            },
            "synthetic_corpus": {
                "root_type": "temporary-files",
                "file_count": len(corpus.manifest.shards),
                "total_file_bytes": corpus.total_file_bytes,
                "total_file_mib": corpus.total_file_bytes / MIB,
                "dense_shards": len(corpus.dense_ids),
                "expert_shards": len(corpus.experts),
                "adapter_shards": len(corpus.adapters),
                "knowledge_index_shards": len(corpus.knowledge_indexes),
                "all_shards_hypothetical": True,
                "expert_routing_observed": False,
            },
            "fixed_capability_suite": [
                {
                    "case_id": case.case_id,
                    "task_tags": list(case.task_tags),
                    "description": case.description,
                }
                for case in CAPABILITY_SUITE
            ],
            "suite_required_shard_ids": list(suite_shards),
            "strategies": strategies,
            "success_gate": gate,
        }


async def _record_live_small(
    args: argparse.Namespace, settings: Settings
) -> dict[str, Any]:
    """Record one real CPU-only trace; this function is never called without the flag."""
    prompt = "Reply with exactly sixteen short tokens about verifying a file checksum."
    request = GenerationRequest(
        model="qwen3.5:4b",
        prompt=prompt,
        max_tokens=16,
        context_tokens=args.context,
        num_gpu=0,
        num_thread=settings.hardware.cpu_threads,
        temperature=0.0,
        thinking=False,
    )
    backend = OllamaBackend(settings.backends.ollama)
    final_stats = None
    async for event in backend.stream(request):
        if event.done:
            final_stats = event.stats
    if final_stats is None:
        raise BackendError("Ollama finished without generation statistics")
    return {
        "projected": False,
        "synthetic": False,
        "measured": True,
        "model": "qwen3.5:4b",
        "backend": final_stats.backend,
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "seed": args.seed,
        "num_gpu": 0,
        "context_tokens": args.context,
        "latency_s": final_stats.total_latency_s,
        "prompt_tokens": final_stats.prompt_tokens,
        "completion_tokens": final_stats.completion_tokens,
        "tokens_per_second": final_stats.tokens_per_second,
        "backend_tokens_per_second": final_stats.backend_tokens_per_second,
        "token_counts": final_stats.token_counts,
        "expert_routing_observed": False,
        "routing_note": "Ollama chat statistics do not expose per-token expert IDs",
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings()
    max_p95_ms = (
        settings.sharding.max_p95_latency_s * 1000
        if args.max_p95_ms is None
        else args.max_p95_ms
    )
    if max_p95_ms <= 0:
        raise ValueError("max p95 latency must be positive")
    catalog = ShardCatalog.load(args.manifest)
    unique = _unique_manifests(catalog)
    selected = unique if args.all_models else (catalog.get(args.model),)
    model_reports: list[dict[str, Any]] = []
    for base in selected:
        model_reports.append(
            await _run_model(
                catalog,
                base,
                settings,
                repeats=args.repeats,
                context_tokens=args.context,
                seed=args.seed,
                token_interval_ms=args.token_interval_ms,
                max_p95_ms=max_p95_ms,
                show_shard_outputs=getattr(args, "show_shard_outputs", False),
            )
        )
    live_trace = await _record_live_small(args, settings) if args.live_small else None
    return {
        "schema_version": 1,
        "benchmark": "synthetic_shard_simulation",
        "projected": True,
        "synthetic": True,
        "expert_routing_observed": False,
        "capability_scope": CAPABILITY_SCOPE,
        "parameters": {
            "manifest": str(args.manifest.resolve()),
            "model": args.model,
            "all_models": args.all_models,
            "repeats": args.repeats,
            "context": args.context,
            "seed": args.seed,
            "max_p95_ms": max_p95_ms,
            "token_interval_ms": args.token_interval_ms,
            "live_small": args.live_small,
            "configured_ram_budget_gb": settings.sharding.ram_budget_gb,
            "pressure_threshold": settings.sharding.pressure_threshold,
        },
        "inventory": _inventory_report(catalog, args.manifest),
        "models": model_reports,
        "live_small_trace": live_trace,
        "success_gate": {
            "projected": True,
            "passed": all(report["success_gate"]["passed"] for report in model_reports),
            "model_count": len(model_reports),
            "models_passed": sum(
                report["success_gate"]["passed"] for report in model_reports
            ),
        },
    }


def _print_shard_output_line(output: dict[str, Any], *, indent: str = "    ") -> None:
    if output.get("error"):
        status = "ERROR"
    else:
        status = "verified" if output["verified"] else "MISMATCH"
    print(
        f"{indent}{output['sequence']:02d} {status:<8} "
        f"{output['kind']:<16} {output['bytes_read']:>9} B "
        f"{output['shard_id']}",
        flush=True,
    )
    detail = output.get("error") or output.get("digest") or "no digest"
    print(f"{indent}       {detail}", flush=True)


def _print_live_shard_output(output: ShardOutput) -> None:
    _print_shard_output_line(output.to_dict(), indent="  ")


def _print_shard_outputs(report: dict[str, Any]) -> None:
    for model in report["models"]:
        for strategy in STRATEGIES:
            result = model["strategies"][strategy]
            print(f"\nShard outputs: {model['model']} / {strategy}")
            for error in result["errors"]:
                if "request_number" not in error:
                    print(f"  {error['stage']}: ERROR {error['message']}")
            responses = [
                (record["request_number"], record)
                for record in result["traces"]
            ]
            responses.extend(
                (error["request_number"], error)
                for error in result["errors"]
                if "request_number" in error
            )
            for request_number, response in sorted(responses, key=lambda item: item[0]):
                if "shard_outputs" not in response:
                    print(
                        f"  response {request_number}: ERROR "
                        f"{response['error_type']}: {response['message']}"
                    )
                    continue
                complete = response.get(
                    "all_shard_outputs_delivered",
                    len(response["shard_outputs"]) == len(response["loaded_shard_ids"]),
                )
                delivery = "complete" if complete else "INCOMPLETE"
                print(
                    f"  response {request_number} ({response['case_id']}): "
                    f"{len(response['shard_outputs'])} of "
                    f"{len(response['loaded_shard_ids'])} shard outputs; {delivery}"
                )
                for output in response["shard_outputs"]:
                    _print_shard_output_line(output)
                completion = "correct" if response["correct_completion"] else "incorrect"
                print(
                    f"    completion: {completion}; "
                    f"tokens={response['tokens']}; "
                    f"capability={response['capability_score']:.3f}"
                )


def _print_summary(report: dict[str, Any], *, show_shard_outputs: bool = False) -> None:
    inventory = report["inventory"]
    print(
        "Projected synthetic SYSTEM capability (not model quality); "
        "expert routing is hypothetical and unobserved."
    )
    print(
        f"Inventory: {inventory['installed_name_count']} installed names, "
        f"{inventory['manifest_count']} manifests "
        f"({inventory['unique_manifest_count']} unique)"
    )
    for model in report["models"]:
        print(f"\nModel: {model['model']}")
        print("strategy              p50 ms    p95 ms   tokens/s    peak GiB   cap/GiB")
        for strategy in STRATEGIES:
            result = model["strategies"][strategy]
            p50 = result["p50_latency_ms"]
            p95 = result["p95_latency_ms"]
            throughput = result["tokens_per_second"]
            efficiency = result["capability_per_gib"]
            print(
                f"{strategy:<20} "
                f"{p50 if p50 is not None else float('nan'):8.2f} "
                f"{p95 if p95 is not None else float('nan'):8.2f} "
                f"{throughput if throughput is not None else float('nan'):10.1f} "
                f"{result['peak_accounted_gib']:11.6f} "
                f"{efficiency if efficiency is not None else float('nan'):9.4f}"
            )
        gate = model["success_gate"]
        print(
            f"Gate: {'PASS' if gate['passed'] else 'FAIL'} "
            f"(selected: {gate['selected_strategy'] or 'none'})"
        )
    print(f"\nOverall gate: {'PASS' if report['success_gate']['passed'] else 'FAIL'}")
    if show_shard_outputs:
        _print_shard_outputs(report)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("config/shard_manifest.yaml")
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT_TOKENS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        help="override sharding.max_p95_latency_s from settings",
    )
    parser.add_argument(
        "--token-interval-ms", type=float, default=DEFAULT_TOKEN_INTERVAL_MS
    )
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--live-small", action="store_true")
    parser.add_argument(
        "--show-shard-outputs",
        action="store_true",
        help="stream every per-shard result immediately and verify final delivery",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.context < 1:
        parser.error("--repeats and --context must be positive")
    if args.max_p95_ms is not None and args.max_p95_ms <= 0:
        parser.error("--max-p95-ms must be positive")
    if args.token_interval_ms < 0:
        parser.error("--token-interval-ms cannot be negative")
    if args.live_small and (args.all_models or args.model != DEFAULT_MODEL):
        parser.error("--live-small requires qwen3.5:4b and cannot be combined with --all-models")
    if args.show_shard_outputs and args.json:
        parser.error("--show-shard-outputs cannot be combined with --json")
    try:
        report = asyncio.run(run(args))
    except (ConfigError, ManifestError, BackendError, OSError, ValueError) as exc:
        parser.exit(1, f"benchmark_shards: {exc}\n")

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            parser.exit(1, f"benchmark_shards: cannot write output: {exc}\n")
    if args.json:
        print(rendered)
    else:
        _print_summary(report)
    return 0 if report["success_gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
