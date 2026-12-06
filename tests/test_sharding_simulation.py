import asyncio
import hashlib
import json
import re
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import pytest

<<<<<<< HEAD
from literesident.models.sharding import (
=======
from qwencpu.models.sharding import (
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    ByteShardStorage,
    HypotheticalRouter,
    ModelShardManager,
    ShardAdmissionError,
    ShardCatalog,
    ShardLease,
    ShardOutput,
    ShardRequestPlan,
    SimulationExecutor,
    SimulationTrace,
    SyntheticCorpus,
)
from scripts.benchmark_shards import STRATEGIES, _print_shard_outputs, _success_gate, run

ROOT = Path(__file__).resolve().parents[1]


def _catalog():
    return ShardCatalog.load(ROOT / "config" / "shard_manifest.yaml")


def test_synthetic_corpus_writes_real_digest_addressed_files(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        assert corpus.total_file_bytes == 12_976_128
        assert len(corpus.experts) == 24
        assert len(corpus.adapters) == 3
        assert len(corpus.knowledge_indexes) == 4
        assert corpus.dense_core_id in corpus.dense_ids
        for shard in corpus.manifest.shards:
            assert shard.provenance == "synthetic"
            assert shard.metadata["hypothetical"] is True
            assert shard.metadata["expert_routing_observed"] is False
            path = corpus.root / "blobs" / f"sha256-{shard.source_digest.removeprefix('sha256:')}"
            assert path.stat().st_size == shard.size_bytes
            assert hashlib.sha256(path.read_bytes()).hexdigest() == shard.source_digest[7:]


def test_hypothetical_router_is_deterministic_and_selects_distinct_experts(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        router = HypotheticalRouter(corpus, seed=7)
        first = router.route("same prompt", ("code",))
        second = router.route("same prompt", ("code",))
        assert first == second
        assert len(set(first.required_expert_ids)) == 2
        assert first.hypothetical is True
        assert first.expert_routing_observed is False
        assert first.adapter_shard_id == corpus.adapter_for_task["code"]
        assert "same prompt" not in json.dumps(first.to_dict())


def test_simulation_executor_hashes_real_shards_and_records_telemetry(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        router = HypotheticalRouter(corpus, seed=7)
        route = router.route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                trace = await executor.execute(route, strategy="expert_ssd")
                assert trace.capability_score == 1.0
                assert trace.correct_completion is True
                assert set(trace.required_expert_ids).issubset(trace.loaded_expert_ids)
                assert trace.hypothetical is True
                assert trace.expert_routing_observed is False
                snapshot = manager.snapshot()
                assert snapshot.loads > 0
                assert snapshot.actual_bytes_read == trace.bytes_hashed
                assert snapshot.p95_latency_s is not None
                assert snapshot.budget_violations == 0
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_stream_emits_every_shard_before_one_completion(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("retrieval", "code"))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                events = [
                    event
                    async for event in executor.stream(route, strategy="expert_ssd")
                ]
                completion = events[-1]
                outputs = events[:-1]
                assert isinstance(completion, SimulationTrace)
                assert all(isinstance(output, ShardOutput) for output in outputs)
                assert len(outputs) > 1
                assert tuple(outputs) == completion.shard_outputs
                assert [output.shard_id for output in outputs] == list(
                    completion.loaded_shard_ids
                )
                assert [output.sequence for output in outputs] == list(
                    range(1, len(outputs) + 1)
                )
                assert all(output.verified for output in outputs)
                assert sum(output.bytes_read for output in outputs) == completion.bytes_hashed
                assert completion.correct_completion is True
                assert completion.all_shard_outputs_delivered is True
                assert completion.to_dict()["all_shard_outputs_delivered"] is True
                assert "checksum" not in json.dumps(completion.to_dict())
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_stream_finishes_all_outputs_after_a_shard_mismatch(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        damaged = corpus.shards_by_id[corpus.dense_core_id]
        path = corpus.root / "blobs" / f"sha256-{damaged.source_digest[7:]}"
        with path.open("r+b") as stream:
            first = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0] ^ 0xFF]))
        route = HypotheticalRouter(corpus).route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                events = [
                    event
                    async for event in executor.stream(route, strategy="expert_ssd")
                ]
                completion = events[-1]
                outputs = events[:-1]
                assert isinstance(completion, SimulationTrace)
                assert len(outputs) == len(completion.loaded_shard_ids) > 1
                assert [output.shard_id for output in outputs] == list(
                    completion.loaded_shard_ids
                )
                assert sum(not output.verified for output in outputs) == 1
                assert completion.capability_checks["blob_digests_match"] is False
                assert completion.correct_completion is False
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_stream_continues_after_shard_read_failure(tmp_path, monkeypatch):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("retrieval", "code"))
        failed_id = route.selected_shard_ids[0]
        original_read = ShardLease.read

        def fail_one_shard(lease, offset=0, size=None):
            if lease.shard.id == failed_id:
                raise OSError("synthetic shard read failure")
            return original_read(lease, offset, size)

        monkeypatch.setattr(ShardLease, "read", fail_one_shard)
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                events = [
                    event
                    async for event in executor.stream(route, strategy="expert_ssd")
                ]
                completion = events[-1]
                outputs = events[:-1]
                assert isinstance(completion, SimulationTrace)
                assert sum(isinstance(event, SimulationTrace) for event in events) == 1
                assert len(outputs) == len(completion.loaded_shard_ids) > 1
                assert tuple(output.shard_id for output in outputs) == (
                    completion.loaded_shard_ids
                )
                assert [output.sequence for output in outputs] == list(
                    range(1, len(outputs) + 1)
                )
                failed = next(output for output in outputs if output.shard_id == failed_id)
                assert failed.verified is False
                assert failed.digest is None
                assert failed.bytes_read == 0
                assert failed.error == "OSError: synthetic shard read failure"
                assert sum(not output.verified for output in outputs) == 1
                assert any(
                    output.sequence > failed.sequence and output.verified
                    for output in outputs
                )
                assert sum(output.bytes_read for output in outputs) == (
                    completion.bytes_hashed
                )
                assert completion.all_shard_outputs_delivered is True
                assert completion.capability_checks["all_shard_outputs_delivered"] is True
                assert completion.capability_checks["blob_digests_match"] is False
                assert completion.correct_completion is False
                assert completion.capability_score == pytest.approx(4 / 6)
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_execute_rejects_truncated_stream(tmp_path, monkeypatch):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                trace = await executor.execute(route, strategy="expert_ssd")

                async def truncated_stream(*_args, **_kwargs):
                    yield trace.shard_outputs[0]

                monkeypatch.setattr(executor, "stream", truncated_stream)
                with pytest.raises(RuntimeError, match="ended without a completion"):
                    await executor.execute(route, strategy="expert_ssd")
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_execute_releases_leases_when_output_callback_fails(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        def fail_output(_output):
            raise RuntimeError("consumer stopped")

        async def scenario():
            try:
                with pytest.raises(RuntimeError, match="consumer stopped"):
                    await executor.execute(
                        route,
                        strategy="expert_ssd",
                        on_shard_output=fail_output,
                    )
                snapshot = manager.snapshot()
                assert not manager._active_requests
                assert snapshot.reserved_kv_bytes == 0
                assert snapshot.scratch_bytes == 0
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_simulation_execute_rejects_incomplete_completion(tmp_path, monkeypatch):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                trace = await executor.execute(route, strategy="expert_ssd")
                incomplete = replace(trace, shard_outputs=trace.shard_outputs[:-1])
                assert incomplete.all_shard_outputs_delivered is False

                async def incomplete_stream(*_args, **_kwargs):
                    for output in incomplete.shard_outputs:
                        yield output
                    yield incomplete

                monkeypatch.setattr(executor, "stream", incomplete_stream)
                with pytest.raises(
                    RuntimeError,
                    match=r"simulation delivered \d+ of \d+ leased shard outputs",
                ):
                    await executor.execute(route, strategy="expert_ssd")
            finally:
                await manager.close()

        asyncio.run(scenario())


@pytest.mark.parametrize(
    ("violation", "message"),
    [
        (
            "after_completion",
            "simulation emitted a shard output after completion",
        ),
        (
            "duplicate_completion",
            "simulation emitted more than one completion",
        ),
    ],
)
def test_simulation_execute_rejects_invalid_event_order(
    tmp_path, monkeypatch, violation, message
):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("checksum", ("code",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)

        async def scenario():
            try:
                trace = await executor.execute(route, strategy="expert_ssd")

                async def invalid_stream(*_args, **_kwargs):
                    yield trace
                    if violation == "after_completion":
                        yield trace.shard_outputs[0]
                    else:
                        yield trace

                monkeypatch.setattr(executor, "stream", invalid_stream)
                with pytest.raises(RuntimeError, match=message):
                    await executor.execute(route, strategy="expert_ssd")
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_resident_retrieval_records_avoided_hypothetical_experts(tmp_path):
    with SyntheticCorpus.create(_catalog(), root=tmp_path) as corpus:
        route = HypotheticalRouter(corpus).route("retrieve", ("retrieval",))
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=32 * 1024 * 1024,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )
        executor = SimulationExecutor(corpus, manager, context_tokens=8, token_interval_ms=0)
        selected = (corpus.dense_core_id, route.index_shard_id)

        async def scenario():
            try:
                trace = await executor.execute(
                    route,
                    strategy="resident_retrieval",
                    selected_shard_ids=selected,
                    avoided_expert_ids=route.required_expert_ids,
                )
                assert trace.loaded_expert_ids == ()
                assert set(trace.avoided_expert_ids) == set(trace.required_expert_ids)
                assert trace.capability_score == 1.0
            finally:
                await manager.close()

        asyncio.run(scenario())


def test_benchmark_covers_five_strategies_and_all_inventory_names():
    args = Namespace(
        manifest=ROOT / "config" / "shard_manifest.yaml",
        model="qwen3.5:4b",
        all_models=False,
        repeats=2,
        context=8,
        seed=7,
        max_p95_ms=30_000,
        token_interval_ms=0,
        live_small=False,
    )

    report = asyncio.run(run(args))

<<<<<<< HEAD
<<<<<<< HEAD
    assert report["inventory"]["installed_name_count"] == 14
    assert report["inventory"]["manifest_count"] == 13
=======
    assert report["inventory"]["installed_name_count"] == 8
    assert report["inventory"]["manifest_count"] == 7
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    assert report["inventory"]["installed_name_count"] == 16
    assert report["inventory"]["manifest_count"] == 15
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    assert report["live_small_trace"] is None
    model = report["models"][0]
    assert tuple(model["strategies"]) == STRATEGIES
    for strategy in STRATEGIES:
        result = model["strategies"][strategy]
        assert result["errors"] == []
        assert result["expected_requests"] == 2
        assert result["attempted_requests"] == 2
        assert result["measured_requests"] == 2
        assert result["completed_responses"] == 2
        assert result["expected_shard_outputs"] == sum(
            len(trace["loaded_shard_ids"]) for trace in result["traces"]
        )
        assert result["shard_output_count"] == result["expected_shard_outputs"]
        assert result["incomplete_responses"] == 0
        assert result["all_responses_complete"] is True
        assert result["capability_score"] == 1.0
        assert result["budget_violations"] == 0
        assert result["active_lease_evictions"] == 0
        assert result["p95_latency_ms"] is not None
    prefetch = model["strategies"]["semantic_prefetch"]["prefetch_metrics"]
    assert prefetch["precision"] == 1.0
    assert prefetch["request_hit_rate"] == 1.0
    assert model["strategies"]["mmap"]["bytes_read"] == 0
    assert model["strategies"]["resident_retrieval"]["avoided_hypothetical_expert_requests"] == 2
    strict_gate = _success_gate(model["strategies"], max_p95_ms=1e-9)
    assert strict_gate["passed"] is False
    assert strict_gate["checks"]["p95_at_most_max_ms"] is False
    assert strict_gate["checks"]["zero_strategy_errors"] is True

    incomplete_strategies = {
        **model["strategies"],
        "expert_ssd": {
            **model["strategies"]["expert_ssd"],
            "all_responses_complete": False,
        },
    }
    incomplete_gate = _success_gate(incomplete_strategies, max_p95_ms=30_000)
    assert incomplete_gate["checks"]["all_responses_complete"] is False
    assert incomplete_gate["passed"] is False


def test_benchmark_streams_each_shard_before_final_completion(capsys):
    args = Namespace(
        manifest=ROOT / "config" / "shard_manifest.yaml",
        model="qwen3.5:4b",
        all_models=False,
        repeats=1,
        context=8,
        seed=7,
        max_p95_ms=30_000,
        token_interval_ms=0,
        live_small=False,
        show_shard_outputs=True,
    )

    report = asyncio.run(run(args))

    rendered = capsys.readouterr().out
    assert rendered.count("Shard stream:") == len(STRATEGIES)
    for strategy in STRATEGIES:
        heading = f"Shard stream: qwen3.5:4b / {strategy} / response 1"
        start = rendered.index(heading)
        end = rendered.find("\nShard stream:", start + len(heading))
        section = rendered[start : end if end >= 0 else None]
        result = report["models"][0]["strategies"][strategy]
        assert len(re.findall(r"(?m)^  \d{2} verified\s", section)) == result[
            "shard_output_count"
        ]
        assert section.count("all shard outputs delivered (") == 1
        assert section.index("01 verified") < section.index("all shard outputs delivered")


def test_benchmark_continues_with_later_responses_after_a_request_failure(
    monkeypatch, capsys
):
    original_execute = SimulationExecutor.execute
    calls: dict[str, int] = {}

    async def fail_first(self, route, *, strategy, **kwargs):
        calls[strategy] = calls.get(strategy, 0) + 1
        if calls[strategy] == 1:
            raise RuntimeError("synthetic request failure")
        return await original_execute(self, route, strategy=strategy, **kwargs)

    monkeypatch.setattr(SimulationExecutor, "execute", fail_first)
    args = Namespace(
        manifest=ROOT / "config" / "shard_manifest.yaml",
        model="qwen3.5:4b",
        all_models=False,
        repeats=2,
        context=8,
        seed=7,
        max_p95_ms=30_000,
        token_interval_ms=0,
        live_small=False,
    )

    report = asyncio.run(run(args))

    model = report["models"][0]
    for strategy in STRATEGIES:
        result = model["strategies"][strategy]
        assert result["expected_requests"] == 2
        assert result["attempted_requests"] == 2
        assert result["measured_requests"] == 1
        assert result["failed_requests"] == 1
        assert result["errors"][0]["request_number"] == 1
        assert result["errors"][0]["case_id"] == "retrieval-admission"
        assert result["traces"][0]["request_number"] == 2
        assert result["shard_output_count"] == len(
            result["traces"][0]["loaded_shard_ids"]
        )
    assert model["success_gate"]["checks"]["all_requests_attempted"] is True
    assert model["success_gate"]["checks"]["all_responses_complete"] is False
    assert model["success_gate"]["checks"]["zero_strategy_errors"] is False

    _print_shard_outputs(report)
    rendered = capsys.readouterr().out
    assert rendered.count(
        "response 1: ERROR RuntimeError: synthetic request failure"
    ) == len(STRATEGIES)
    assert rendered.count("response 2 (code-adapter):") == len(STRATEGIES)
    assert rendered.index("response 1: ERROR") < rendered.index("response 2 (code-adapter):")


def test_benchmark_uses_configured_p95_when_cli_override_is_absent(settings, monkeypatch):
    settings.sharding.max_p95_latency_s = 1e-12
    monkeypatch.setattr("scripts.benchmark_shards.load_settings", lambda: settings)
    args = Namespace(
        manifest=ROOT / "config" / "shard_manifest.yaml",
        model="qwen3.5:4b",
        all_models=False,
        repeats=1,
        context=8,
        seed=7,
        max_p95_ms=None,
        token_interval_ms=0,
        live_small=False,
    )

    report = asyncio.run(run(args))

    assert report["parameters"]["max_p95_ms"] == pytest.approx(1e-9)
    assert report["success_gate"]["passed"] is False
    assert report["models"][0]["success_gate"]["checks"]["p95_at_most_max_ms"] is False
    assert report["models"][0]["success_gate"]["checks"]["zero_strategy_errors"] is True


def test_request_plan_acquire_failure_releases_kv_reservation(tmp_path):
    corpus = SyntheticCorpus.create(_catalog(), root=tmp_path)
    try:
        kv_bytes = corpus.manifest.kv_profile.bytes_per_token * 8
        manager = ModelShardManager(
            corpus.catalog,
            ByteShardStorage(corpus.root),
            ram_budget_bytes=kv_bytes,
            memory_available_bytes=lambda: 64 * 1024 * 1024,
        )

        async def scenario():
            try:
                with pytest.raises(ShardAdmissionError, match="insufficient evictable RAM"):
                    await manager.open_request(
                        ShardRequestPlan(
                            model=corpus.manifest.name,
                            shard_ids=(corpus.dense_core_id,),
                            context_tokens=8,
                        )
                    )
                snapshot = manager.snapshot()
                assert snapshot.requests == 1
                assert snapshot.reserved_kv_bytes == 0
                assert snapshot.scratch_bytes == 0
                assert not manager._active_requests
            finally:
                await manager.close()

        asyncio.run(scenario())
    finally:
        corpus.close()
