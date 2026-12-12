# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import asyncio
import csv
import itertools
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from literesident.config import BYTES_PER_GB, PerformanceContextSettings, Settings
from literesident.memory.rolling_memory import (
    ConservativeTokenCounter,
    RetrievedChunk,
    TranscriptStore,
)
from literesident.models.base import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    GenerationStats,
)
from literesident.models.ollama import _chat_payload as ollama_payload
from literesident.models.openai_compat import _chat_payload as openai_payload
from literesident.models.openai_compat import _SseStreamParser
from literesident.models.registry import ModelRegistry, ModelSpec
from literesident.performance import (
    BenchmarkPrompt,
    BenchmarkRun,
    BottleneckKind,
    CacheProbeResult,
    CacheState,
    ContextOptimizer,
    ContextPolicy,
    PairedConfig,
    ResourceSampler,
    SamplerSummary,
    ShardSnapshot,
    aggregate_runs,
    assess_bottleneck,
    classify_cache_state,
    compress_chunk,
    compress_chunks,
    override_spec,
    paired_difference,
    plan_document,
    plan_paired_runs,
    probe_cache,
    run_benchmark,
    run_paired_benchmark,
    segment_document,
    stream_shard_paths,
)
from literesident.performance import sampler as sampler_module
from literesident.performance.benchmark import BenchmarkReport, BottleneckInputs


def run(coro):
    return asyncio.run(coro)


def test_performance_defaults(settings):
    perf = settings.performance
    assert perf.benchmark.repeats == 5
    assert perf.benchmark.warmup_runs == 1
    assert perf.benchmark.max_tokens == 128
    assert perf.benchmark.seed == 42
    assert perf.context.context_tokens == 4096
    assert perf.context.output_reserve_tokens == 1024
    assert perf.context.memory_digest_tokens == 300
    assert perf.context.retrieval_tokens == 600
    assert perf.context.recent_transcript_tokens == 800
    assert perf.context.document_segment_tokens == 1200
    assert perf.context.max_retrieved_chunks == 5


def test_performance_context_allocations_must_fit():
    with pytest.raises(ValidationError):
        PerformanceContextSettings(
            context_tokens=4096,
            output_reserve_tokens=1024,
            memory_digest_tokens=2000,
            retrieval_tokens=600,
            recent_transcript_tokens=800,
        )
    with pytest.raises(ValidationError):
        PerformanceContextSettings(context_tokens=4096, output_reserve_tokens=4096)


def test_performance_context_cannot_exceed_resident(settings):
    raw = settings.model_dump(mode="python")
    raw["performance"]["context"]["context_tokens"] = settings.resident_model.context_tokens + 1
    raw["performance"]["context"]["output_reserve_tokens"] = 1024
    with pytest.raises(ValidationError):
        Settings.model_validate(raw)


def test_policy_uses_hard_caps(settings):
    policy = ContextPolicy.from_settings(settings.performance.context)
    assert policy.prompt_budget_tokens == 3072
    rolling = policy.as_rolling_settings()
    assert rolling.digest_token_limit == 300
    assert rolling.retrieval_token_limit == 600
    assert rolling.recent_window_tokens == 800


def _inputs(**overrides):
    values = {
        "context_tokens": 4096,
        "output_reserve_tokens": 1024,
        "prompt_tokens": 1000,
        "generated_tokens": 128,
        "prompt_tokens_per_second": 100.0,
        "decode_tokens_per_second": 2.5,
        "time_to_first_token_s": 20.0,
        "cpu_utilization_percent": 80.0,
        "peak_cpu_utilization_percent": 95.0,
        "frequency_drop_fraction": 0.0,
        "thermal_sensor_available": False,
        "read_bytes_per_generated_token": 1024.0,
        "shard_hit_rate": 0.9,
        "speculative_enabled": False,
        "speculative_acceptance_rate": None,
    }
    values.update(overrides)
    return BottleneckInputs(**values)


def test_bottleneck_thermal_first():
    result = assess_bottleneck(_inputs(frequency_drop_fraction=0.25))
    assert result.primary == BottleneckKind.THERMAL_THROTTLING
    assert "temperature" in " ".join(result.recommendations).casefold()


def test_bottleneck_ssd_reads():
    result = assess_bottleneck(_inputs(read_bytes_per_generated_token=128 * 2**20))
    assert result.primary == BottleneckKind.SSD_SHARD_IO


def test_bottleneck_speculative_overhead():
    result = assess_bottleneck(
        _inputs(speculative_enabled=True, speculative_acceptance_rate=0.2)
    )
    assert result.primary == BottleneckKind.SPECULATIVE_OVERHEAD


def test_bottleneck_context_pressure():
    result = assess_bottleneck(_inputs(prompt_tokens=3800, decode_tokens_per_second=2.5))
    assert result.primary == BottleneckKind.CONTEXT_KV
    assert "optimizer" in " ".join(result.recommendations)


def test_bottleneck_shard_window_smaller_than_stream():
    result = assess_bottleneck(
        _inputs(
            shard_window_bytes=512 * 2**20,
            stream_bytes=8_807_383_040,
            decode_tokens_per_second=0.2,
        )
    )
    assert result.primary == BottleneckKind.SHARD_WINDOW_THRASH
    assert "shard_window_mib" in " ".join(result.recommendations)
    assert any("does not cover" in item for item in result.evidence)


def test_bottleneck_covered_window_falls_through_to_bandwidth():
    result = assess_bottleneck(
        _inputs(
            shard_window_bytes=9216 * 2**20,
            stream_bytes=8_807_383_040,
            cpu_utilization_percent=90.0,
        )
    )
    assert result.primary == BottleneckKind.MEMORY_BANDWIDTH


def test_bottleneck_memory_bandwidth_and_no_storage_substitute():
    result = assess_bottleneck(_inputs(cpu_utilization_percent=90.0))
    assert result.primary == BottleneckKind.MEMORY_BANDWIDTH
    text = " ".join(result.recommendations)
    assert "do not expect a ram disk" in text.casefold()
    assert "smaller or lower-bit model" in text.casefold()


def test_bottleneck_memory_bandwidth_accepts_half_busy_decode():
    result = assess_bottleneck(
        _inputs(cpu_utilization_percent=49.3, peak_cpu_utilization_percent=70.1)
    )
    assert result.primary == BottleneckKind.MEMORY_BANDWIDTH


def test_bottleneck_low_cpu_without_peak_stays_insufficient():
    result = assess_bottleneck(
        _inputs(cpu_utilization_percent=30.0, peak_cpu_utilization_percent=35.0)
    )
    assert result.primary == BottleneckKind.INSUFFICIENT_EVIDENCE


def test_bottleneck_cpu_compute():
    result = assess_bottleneck(
        _inputs(prompt_tokens_per_second=3.0, decode_tokens_per_second=2.5)
    )
    assert result.primary == BottleneckKind.CPU_COMPUTE


def test_bottleneck_insufficient_evidence():
    result = assess_bottleneck(
        _inputs(
            prompt_tokens_per_second=None,
            decode_tokens_per_second=None,
            cpu_utilization_percent=None,
            frequency_drop_fraction=None,
            read_bytes_per_generated_token=None,
            shard_hit_rate=None,
        )
    )
    assert result.primary == BottleneckKind.INSUFFICIENT_EVIDENCE
    assert result.confidence == "low"


def test_bottleneck_reports_processor_performance_evidence():
    result = assess_bottleneck(
        _inputs(
            mean_processor_performance_percent=72.0,
            min_processor_performance_percent=68.0,
        )
    )
    assert any("of nominal clock (min 68%)" in item for item in result.evidence)


def test_shard_snapshot_delta_and_prefetch_unavailable():
    assert ShardSnapshot.from_status({"runtime_attached": False}) is None
    before = ShardSnapshot.from_status(
        {
            "runtime_attached": True,
            "stream_shards": 65,
            "stream_bytes": 10,
            "window_bytes": 20,
            "hits": 10,
            "misses": 10,
            "maps": 4,
            "unmaps": 2,
            "peak_mapped_bytes": 30,
        }
    )
    after = ShardSnapshot.from_status(
        {
            "runtime_attached": True,
            "stream_shards": 65,
            "stream_bytes": 10,
            "window_bytes": 20,
            "hits": 18,
            "misses": 12,
            "maps": 7,
            "unmaps": 5,
            "peak_mapped_bytes": 30,
        }
    )
    delta = after.delta(before)
    assert delta.hits == 8 and delta.misses == 2
    assert delta.hit_rate == pytest.approx(0.8)
    assert delta.maps == 3
    assert delta.prefetch_accuracy is None


def _stats(**overrides):
    values = dict(
        model="test-model",
        backend="llama_cpp_sharded",
        prompt_tokens=1000,
        completion_tokens=128,
        token_counts="backend",
        time_to_first_token_s=20.0,
        total_latency_s=70.0,
        tokens_per_second=2.5,
        backend_tokens_per_second=2.5,
        prompt_tokens_per_second=100.0,
        peak_backend_rss_gb=9.0,
        peak_cpu_percent=90.0,
    )
    values.update(overrides)
    return GenerationStats(**values)


def _summary(**overrides):
    values = dict(
        duration_s=70.0,
        sample_count=4,
        mean_cpu_percent=80.0,
        peak_cpu_percent=95.0,
        per_core_mean_percent=(80.0, 70.0),
        per_core_peak_percent=(99.0, 95.0),
        mean_frequency_mhz=2300.0,
        min_frequency_mhz=2290.0,
        max_frequency_mhz=2300.0,
        frequency_drop_fraction=0.0,
        thermal_sensor_available=False,
        peak_backend_rss_gb=9.2,
        min_available_ram_gb=12.0,
        mean_available_ram_gb=13.0,
        process_read_bytes=512 * 1024,
        process_write_bytes=1024,
        read_bytes_per_generated_token=4096.0,
    )
    values.update(overrides)
    return SamplerSummary(**values)


def _run(prompt_name="explain", repeat=0, decode=2.5):
    return BenchmarkRun(
        prompt_name=prompt_name,
        repeat=repeat,
        text_sha256="a" * 64,
        text_chars=500,
        finish_reason=FinishReason.STOP,
        stats=_stats(backend_tokens_per_second=decode, tokens_per_second=decode),
        sampler=_summary(),
        decode_tokens_per_second=decode,
    )


def test_aggregate_runs_reports_mean_and_stdev():
    runs = [_run(repeat=index, decode=value) for index, value in enumerate([2.0, 2.5, 3.0])]
    item = aggregate_runs(runs)
    assert item.runs == 3
    assert item.decode_tokens_per_second_mean == pytest.approx(2.5)
    assert item.decode_tokens_per_second_median == pytest.approx(2.5)
    assert item.decode_tokens_per_second_stdev is not None
    assert item.peak_backend_rss_gb_max == pytest.approx(9.2)


def _report(runs):
    prompts = (BenchmarkPrompt(name="explain", prompt="Explain it."),)
    overall = aggregate_runs(runs)
    return BenchmarkReport(
        created_at="2026-11-29T00:00:00+00:00",
        model="test-model",
        backend="llama_cpp_sharded",
        cpu_threads=16,
        context_tokens=4096,
        output_reserve_tokens=1024,
        temperature=0.0,
        seed=42,
        repeats=len(runs),
        warmup_runs=1,
        max_tokens=128,
        prompts=prompts,
        runs=tuple(runs),
        aggregates={"explain": overall},
        overall=overall,
        bottleneck=assess_bottleneck(_inputs()),
        notes=("KV-cache bytes are not reported.",),
    )


def test_report_csv_markdown_and_json(tmp_path):
    report = _report([_run(repeat=0), _run(repeat=1, decode=2.7)])
    report.write_csv(tmp_path / "runs.csv")
    report.write_markdown(tmp_path / "report.md")
    with (tmp_path / "runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["decode_tokens_per_second"] == "2.5"
    assert rows[0]["shard_hit_rate"] == ""
    assert rows[0]["kv_cache_bytes"] == ""
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Decode throughput by prompt" in markdown
    assert "Bottleneck" in markdown
    assert "KV-cache bytes" in markdown
    payload = json.loads(report.to_json())
    assert payload["overall"]["runs"] == 2


def test_seed_reaches_both_backend_payloads():
    request = GenerationRequest(model="m", prompt="p", seed=7)
    from literesident.config import OpenAiCompatEndpointSettings

    assert (
        openai_payload(
            request,
            OpenAiCompatEndpointSettings(base_url="http://127.0.0.1:8080/v1"),
        )["seed"]
        == 7
    )
    assert ollama_payload(request)["options"]["seed"] == 7
    assert "seed" not in ollama_payload(GenerationRequest(model="m", prompt="p"))["options"]


def test_llama_prompt_timings_are_parsed():
    parser = _SseStreamParser("http://127.0.0.1:8080/v1")
    parser.feed(
        'data: {"timings": {"prompt_per_second": 123.5, "predicted_per_second": 4.25}}'
    )
    assert parser.prompt_tokens_per_second == pytest.approx(123.5)
    assert parser.backend_tokens_per_second == pytest.approx(4.25)


class FakeResident:
    def __init__(self):
        self.calls = []
        self.hits = 100
        self.closed = False
        self.preloaded = False

    async def preload(self):
        self.preloaded = True
        return {"loaded": True}

    async def shard_status(self):
        self.hits += 5
        return {
            "runtime_attached": True,
            "stream_shards": 65,
            "stream_bytes": 1000,
            "window_bytes": 512 * 1024 * 1024,
            "hits": self.hits,
            "misses": 5,
        }

    async def generate(self, prompt, *, max_tokens=None, temperature=None, seed=None):
        self.calls.append((prompt, max_tokens, temperature, seed))
        return GenerationResult(
            text=f"answer to {prompt}",
            finish_reason=FinishReason.STOP,
            stats=_stats(completion_tokens=16),
        )

    async def close(self):
        self.closed = True


class FakeSampler:
    def __init__(self, names, interval):
        self.names = names
        self.interval = interval

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def summary(self, generated_tokens=None):
        return _summary(
            read_bytes_per_generated_token=(
                512 * 1024 / generated_tokens if generated_tokens else None
            )
        )


def test_run_benchmark_orchestrates_runs_and_artifacts(settings, tmp_path):
    resident = FakeResident()
    prompts = (
        BenchmarkPrompt(name="one", prompt="First prompt", max_tokens=8),
        BenchmarkPrompt(name="two", prompt="Second prompt", max_tokens=16),
    )
    report = run(
        run_benchmark(
            settings,
            resident,
            prompts=prompts,
            repeats=2,
            warmup=1,
            max_tokens=32,
            seed=42,
            temperature=0.0,
            sampler_factory=FakeSampler,
            output_dir=tmp_path,
        )
    )
    assert resident.preloaded is True
    assert resident.closed is True
    assert len(report.runs) == 4
    assert len(resident.calls) == 6
    assert all(call[2] == 0.0 and call[3] == 42 for call in resident.calls)
    assert resident.calls[0][1] == 8
    assert report.runs[0].shard is not None
    assert report.runs[0].shard.hit_rate == pytest.approx(1.0)
    assert report.runs[0].kv_cache_bytes is None
    assert report.runs[0].speculative_acceptance_rate is None
    for name in ("runs.csv", "report.md", "report.json", "outputs.json"):
        assert (tmp_path / name).is_file()


class _NoClock:
    def read(self):
        return None

    def close(self):
        pass


class _CyclicClock:
    def __init__(self, values):
        self._values = itertools.cycle(values)

    def read(self):
        return next(self._values)

    def close(self):
        pass


def test_sampler_summary_tracks_per_core_and_io(monkeypatch):
    import literesident.performance.sampler as sampler_module

    rows = [
        {
            "pid": 10,
            "ppid": 1,
            "name": "llama-server.exe",
            "memory_info": SimpleNamespace(rss=8 * 2**30),
        },
        {"pid": 11, "ppid": 10, "name": "child.exe", "memory_info": SimpleNamespace(rss=2**30)},
    ]
    calls = {"count": 0}

    class FakeProcess:
        def __init__(self, pid):
            self.pid = pid

        def io_counters(self):
            calls["count"] += 1
            return SimpleNamespace(
                read_bytes=calls["count"] * 1000,
                write_bytes=calls["count"] * 10,
            )

    def fake_cpu_percent(interval=None, percpu=False):
        if percpu:
            return [50.0, 25.0]
        return 37.5

    monkeypatch.setattr(
        sampler_module.psutil,
        "process_iter",
        lambda *a, **k: [SimpleNamespace(info=row) for row in rows],
    )
    monkeypatch.setattr(sampler_module.psutil, "Process", FakeProcess)
    monkeypatch.setattr(sampler_module.psutil, "cpu_percent", fake_cpu_percent)
    monkeypatch.setattr(
        sampler_module.psutil,
        "cpu_freq",
        lambda percpu=False: SimpleNamespace(current=2300.0, max=2500.0),
    )
    monkeypatch.setattr(
        sampler_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=12 * 2**30, total=32 * 2**30),
    )
    monkeypatch.setattr(
        sampler_module.psutil, "sensors_temperatures", lambda: {}, raising=False
    )

    async def scenario():
        sampler = ResourceSampler(("llama-server",), 0, clock=_NoClock())
        async with sampler:
            pass
        return sampler.summary(generated_tokens=10)

    summary = run(scenario())
    assert summary.sample_count == 2
    assert summary.mean_cpu_percent == pytest.approx(37.5)
    assert summary.peak_cpu_percent == pytest.approx(37.5)
    assert summary.per_core_mean_percent == pytest.approx((50.0, 25.0))
    assert summary.peak_backend_rss_gb == pytest.approx(9.0)
    assert summary.min_available_ram_gb == pytest.approx(12.0)
    assert summary.frequency_drop_fraction == 0.0
    assert summary.frequency_source == "psutil"
    assert summary.mean_processor_performance_percent is None
    assert summary.thermal_sensor_available is False
    assert summary.process_read_bytes is not None
    assert summary.read_bytes_per_generated_token == pytest.approx(
        summary.process_read_bytes / 10
    )
    assert any("whole-device" in note for note in summary.notes)


def test_sampler_reports_processor_performance_without_a_drop(monkeypatch):
    monkeypatch.setattr(sampler_module.psutil, "process_iter", lambda *a, **k: [])
    monkeypatch.setattr(
        sampler_module.psutil,
        "cpu_percent",
        lambda interval=None, percpu=False: [40.0, 20.0] if percpu else 30.0,
    )
    monkeypatch.setattr(
        sampler_module.psutil,
        "cpu_freq",
        lambda percpu=False: SimpleNamespace(current=2300.0, max=2500.0),
    )
    monkeypatch.setattr(
        sampler_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=10 * 2**30, total=32 * 2**30),
    )
    monkeypatch.setattr(
        sampler_module.psutil, "sensors_temperatures", lambda: {}, raising=False
    )

    async def scenario():
        sampler = ResourceSampler(("llama-server",), 5, clock=_CyclicClock((120.0, 96.0, 72.0)))
        async with sampler:
            await asyncio.sleep(0.05)
        return sampler.summary(generated_tokens=1)

    summary = run(scenario())
    assert summary.frequency_source == "psutil"
    assert summary.frequency_drop_fraction == 0.0
    assert summary.min_processor_performance_percent == 72.0
    assert summary.mean_processor_performance_percent is not None
    assert any("not as a drop" in note for note in summary.notes)


def _store_with_history(tmp_path):
    store = TranscriptStore(tmp_path / "transcripts")
    for index in range(20):
        store.append(
            "session-1",
            role="user" if index % 2 == 0 else "assistant",
            type="message",
            text=f"Turn {index}. We decided option {index} because the deadline is fixed. "
            + "Context evidence sentence. " * 30,
        )
    return store


def test_context_optimizer_bounds_every_section(tmp_path, settings):
    store = _store_with_history(tmp_path)
    total_tokens = sum(entry.token_count or 0 for entry in store.iter_session("session-1"))
    optimizer = ContextOptimizer(store, ContextPolicy.from_settings(settings.performance.context))
    optimized = run(
        optimizer.prepare(
            "session-1",
            "Summarize the decisions and the deadline.",
            system_prompt="You are a terse assistant.",
        )
    )
    assert optimized.fits()
    assert optimized.prompt_tokens <= 3072
    assert optimized.content_tokens["memory_digest"] <= 300
    assert optimized.content_tokens["retrieved_evidence"] <= 600
    assert optimized.content_tokens["recent_transcript"] <= 800
    assert optimized.compactions >= 1
    assert optimized.built.prompt
    assert "Context evidence sentence" in "".join(
        section.text for section in optimized.built.sections
    )
    assert optimized.prompt_tokens < total_tokens
    assert 0 < len(optimized.recent_entry_ids) < 20


def test_compress_chunk_is_query_aware_and_bounded():
    counter = ConservativeTokenCounter()
    text = (
        "Alpha beta gamma delta. "
        "Memory bandwidth limits decode throughput. "
        + "Unrelated filler sentence here. " * 40
    )
    chunk = RetrievedChunk(
        source_id="s1",
        session_id="session-1",
        text=text,
        token_count=counter.count(text),
    )
    compressed = compress_chunk(
        chunk, query="memory bandwidth", token_limit=20, token_counter=counter
    )
    assert compressed.token_count <= 20
    assert compressed.metadata["compressed"] is True
    assert "bandwidth" in compressed.text.casefold()
    assert len(compressed.text) < len(text)


def test_compress_chunks_caps_count_and_tokens():
    counter = ConservativeTokenCounter()
    chunks = tuple(
        RetrievedChunk(
            source_id=f"s{index}",
            session_id="session-1",
            text="Evidence sentence about throughput. " * 40,
            token_count=counter.count("Evidence sentence about throughput. " * 40),
            score=1.0 - index / 10,
        )
        for index in range(8)
    )
    compressed, original, used = compress_chunks(
        chunks,
        query="throughput",
        token_limit=60,
        max_chunks=5,
        token_counter=counter,
    )
    assert len(compressed) <= 5
    assert used <= 60
    assert used == sum(item.token_count for item in compressed)
    assert original > used


def test_segment_document_splits_long_text():
    counter = ConservativeTokenCounter()
    text = "\n\n".join("Paragraph with several factual words. " * 60 for _ in range(8))
    segments = segment_document(text, 300, counter)
    assert len(segments) > 1
    assert all(segment.token_count <= 300 for segment in segments)
    assert [segment.index for segment in segments] == list(range(len(segments)))
    assert " ".join(segment.text for segment in segments)


def test_plan_document_builds_one_bounded_request_per_segment(settings):
    counter = ConservativeTokenCounter()
    policy = ContextPolicy.from_settings(settings.performance.context)
    text = "\n\n".join("Long document paragraph with facts. " * 120 for _ in range(10))
    plan = plan_document(
        text,
        policy,
        session_id="session-1",
        system_prompt="You are a terse assistant.",
        output_format="Write the next section.",
        digest="Earlier decisions remain fixed.",
        token_counter=counter,
    )
    assert len(plan.segments) == len(plan.contexts)
    assert len(plan.contexts) > 1
    for context in plan.contexts:
        assert context.prompt_tokens <= policy.prompt_budget_tokens
        assert context.fits()
    assert plan.total_tokens == sum(segment.token_count for segment in plan.segments)


def test_cache_probe_defaults(settings):
    probe = settings.performance.cache_probe
    assert probe.enabled is True
    assert probe.samples == 4
    assert probe.chunk_mib == 2
    assert probe.cold_threshold_mib_per_s == pytest.approx(450.0)


def _clock(values):
    iterator = iter(values)
    return lambda: next(iterator)


def _manifest(tmp_path, *, files=3, size_mib=2):
    """Write a manifest plus its sidecars; the core shard stays non-streamable."""
    total = files + 1
    core = f"model.gguf-00001-of-{total:05d}.gguf"
    entries = [{"path": core, "size_bytes": 5, "sha256": "a" * 64, "streamable": False}]
    (tmp_path / core).write_bytes(b"core!")
    for index in range(files):
        name = f"model.gguf-{index + 2:05d}-of-{total:05d}.gguf"
        (tmp_path / name).write_bytes(b"\0" * (size_mib * BYTES_PER_GB // 1024))
        entries.append({"path": name, "size_bytes": 1, "sha256": "b" * 64, "streamable": True})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "model": "m", "files": entries}))
    return manifest


def test_classify_cache_state_matches_the_measured_gap():
    # This host measures 40.7 MiB/s cold against ~4,880 MiB/s cached, so the threshold only
    # has to sit between them; both extremes must classify, and no reading must be invented.
    assert classify_cache_state(40.7) is CacheState.COLD
    assert classify_cache_state(4880.5) is CacheState.WARM
    assert classify_cache_state(450.0) is CacheState.WARM
    assert classify_cache_state(None) is CacheState.UNKNOWN
    assert classify_cache_state(0.0) is CacheState.UNKNOWN
    assert classify_cache_state(60.0, 100.0) is CacheState.COLD
    assert classify_cache_state(120.0, 100.0) is CacheState.WARM


def test_stream_shard_paths_skips_the_core_and_unreadable_entries(tmp_path):
    manifest = _manifest(tmp_path)
    paths = stream_shard_paths(manifest)
    assert [path.name for path in paths] == [
        "model.gguf-00002-of-00004.gguf",
        "model.gguf-00003-of-00004.gguf",
        "model.gguf-00004-of-00004.gguf",
    ]
    raw = json.loads(manifest.read_text())
    add = raw["files"].append
    add({"path": "../escape.gguf", "size_bytes": 1, "sha256": "c" * 64, "streamable": True})
    add({"path": "missing.gguf", "size_bytes": 1, "sha256": "d" * 64, "streamable": True})
    add({"path": "stray.gguf", "size_bytes": 1, "sha256": "e" * 64})
    manifest.write_text(json.dumps(raw))
    assert [path.name for path in stream_shard_paths(manifest)] == [
        "model.gguf-00002-of-00004.gguf",
        "model.gguf-00003-of-00004.gguf",
        "model.gguf-00004-of-00004.gguf",
    ]
    assert stream_shard_paths(tmp_path / "absent.json") == []


def test_probe_cache_labels_a_cold_read(tmp_path):
    manifest = _manifest(tmp_path, files=4, size_mib=4)
    # Two 4 MiB sidecar reads in 0.2 s is 40 MiB/s: the cold rate measured off the
    # artifact volume. Only the clock is injected, so these are real file reads.
    result = probe_cache(
        manifest,
        samples=2,
        chunk_mib=4,
        clock=_clock([0.0, 0.2]),
        free_ram=lambda: 11.4,
    )
    assert result.state is CacheState.COLD
    assert result.mib_per_s == pytest.approx(40.0)
    assert result.bytes_read == 8 * 1024 * 1024
    assert result.files_sampled == 2
    assert result.files_available == 4
    assert result.free_ram_gb == pytest.approx(11.4)
    assert any("now in the page cache" in note for note in result.notes)


def test_probe_cache_labels_a_warm_read(tmp_path):
    manifest = _manifest(tmp_path, files=2, size_mib=2)
    # 4 MiB in 0.8 ms is 5,000 MiB/s: the cached rate measured on this host.
    result = probe_cache(
        manifest,
        samples=2,
        chunk_mib=2,
        clock=_clock([0.0, 0.0008]),
        free_ram=lambda: 12.0,
    )
    assert result.state is CacheState.WARM
    assert result.mib_per_s == pytest.approx(5000.0)
    assert result.probe_bytes_mib == pytest.approx(4.0)
    assert any("from RAM" in note for note in result.notes)


def test_probe_cache_labels_read_only_with_a_measured_rate(tmp_path):
    manifest = _manifest(tmp_path, files=3, size_mib=2)
    # Nothing about the timing is faked here: whatever this host really delivered is what
    # the label must follow, and an untimed read may not claim a state.
    result = probe_cache(manifest, samples=3, chunk_mib=2, free_ram=lambda: 12.0)
    assert result.bytes_read == 6 * 1024 * 1024
    assert result.files_sampled == 3
    assert result.files_available == 3
    assert result.state is classify_cache_state(result.mib_per_s)
    assert result.state is not CacheState.UNKNOWN
    # Windows' time.monotonic ticks every 15.6 ms and a cached read is faster than that, so
    # the shipped clock has to be one that actually observes the read.
    assert result.seconds > 0.0
    assert result.probe_bytes_mib == pytest.approx(6.0)


def test_probe_cache_reports_unknown_instead_of_guessing(tmp_path):
    missing = probe_cache(None, free_ram=lambda: None)
    assert missing.state is CacheState.UNKNOWN
    assert missing.mib_per_s is None
    assert missing.files_available == 0
    corrupt = tmp_path / "manifest.json"
    corrupt.write_text("{not json", encoding="utf-8")
    result = probe_cache(corrupt, free_ram=lambda: 1.0)
    assert result.state is CacheState.UNKNOWN
    assert any("no readable streamable sidecars" in note for note in result.notes)


def test_probe_cache_labels_a_read_the_clock_cannot_time(tmp_path):
    manifest = _manifest(tmp_path, files=2, size_mib=2)
    # Windows backs time.monotonic with GetTickCount64 at a 15.6 ms resolution, so a cached
    # 2 MiB read really can span zero ticks. That must label the run as untimed instead of
    # formatting a None rate, which is what crashed the first warm paired run.
    result = probe_cache(manifest, samples=2, chunk_mib=2, clock=_clock([5.0, 5.0]))
    assert result.bytes_read == 4 * 1024 * 1024
    assert result.seconds == 0.0
    assert result.mib_per_s is None
    assert result.state is CacheState.UNKNOWN
    assert any("faster than the clock" in note for note in result.notes)


def test_probe_spread_reaches_into_the_shard_run():
    # 65 shards sampled 4 deep must touch the early, middle and late parts of the run.
    assert stream_shard_paths.__name__ == "stream_shard_paths"
    from literesident.performance.cache_probe import spread_indexes

    assert spread_indexes(65, 4) == (0, 16, 32, 48)
    assert spread_indexes(3, 8) == (0, 1, 2)
    assert spread_indexes(0, 4) == ()


def _probe(state, mib_per_s, free_ram_gb=11.0):
    return CacheProbeResult(
        state=state,
        mib_per_s=mib_per_s,
        seconds=0.2,
        bytes_read=8 * 1024 * 1024,
        chunk_bytes=2 * 1024 * 1024,
        files_sampled=4,
        files_available=65,
        free_ram_gb=free_ram_gb,
    )


def test_run_benchmark_never_averages_across_cache_states(settings, tmp_path):
    sequence = [
        (_probe(CacheState.COLD, 40.0), 1.0),
        (_probe(CacheState.COLD, 41.0), 1.0),
        (_probe(CacheState.WARM, 4800.0), 5.0),
        (_probe(CacheState.WARM, 4880.0), 5.0),
    ]
    index = {"n": 0}

    def factory():
        item = sequence[min(index["n"], len(sequence) - 1)]
        index["n"] += 1
        return item[0]

    class StatefulResident(FakeResident):
        async def generate(self, prompt, *, max_tokens=None, temperature=None, seed=None):
            self.calls.append((prompt, max_tokens, temperature, seed))
            decode = sequence[min(len(self.calls) - 1, len(sequence) - 1)][1]
            return GenerationResult(
                text=f"answer to {prompt}",
                finish_reason=FinishReason.STOP,
                stats=_stats(backend_tokens_per_second=decode, tokens_per_second=decode),
            )

    report = run(
        run_benchmark(
            settings,
            StatefulResident(),
            prompts=(BenchmarkPrompt(name="one", prompt="First prompt"),),
            repeats=4,
            warmup=0,
            max_tokens=32,
            seed=42,
            temperature=0.0,
            sampler_factory=FakeSampler,
            output_dir=tmp_path,
            probe_factory=factory,
        )
    )
    assert [run.cache_state for run in report.runs] == ["cold", "cold", "warm", "warm"]
    assert sorted(report.cache_split) == ["cold", "warm"]
    assert report.cache_split["cold"].decode_tokens_per_second_mean == pytest.approx(1.0)
    assert report.cache_split["warm"].decode_tokens_per_second_mean == pytest.approx(5.0)
    assert report.overall.decode_tokens_per_second_mean == pytest.approx(3.0)
    assert report.overall.cache_states == ("cold", "warm")
    assert report.overall.probe_mib_per_s_mean == pytest.approx(2440.25)
    assert report.cache_probe.state is CacheState.COLD
    assert report.runs[0].free_ram_gib == pytest.approx(11.0)
    assert report.runs[0].cache_probe_mib_per_s == pytest.approx(40.0)
    assert any("Mixed cache states" in note or "span cold, warm" in note for note in report.notes)
    with (tmp_path / "runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["cache_state"] for row in rows] == ["cold", "cold", "warm", "warm"]
    assert rows[0]["cache_probe_mib_per_s"] == "40.0"
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Mixed cache states" in markdown
    assert "## Overall (mixed cache states)" in markdown
    assert "Cache states covered: cold, warm (mixed: not one comparable figure)" in markdown
    assert "### cold runs" in markdown and "### warm runs" in markdown
    payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert payload["cache_split"]["cold"]["runs"] == 2
    assert payload["runs"][0]["cache_state"] == "cold"


def test_run_benchmark_without_a_probe_stays_unlabelled(settings, tmp_path):
    settings.performance.cache_probe.enabled = False
    report = run(
        run_benchmark(
            settings,
            FakeResident(),
            prompts=(BenchmarkPrompt(name="one", prompt="First prompt"),),
            repeats=2,
            warmup=0,
            max_tokens=32,
            seed=42,
            temperature=0.0,
            sampler_factory=FakeSampler,
            output_dir=tmp_path,
        )
    )
    assert all(run.cache_state is None for run in report.runs)
    assert report.cache_split == {}
    assert any("No cache-state probe ran" in note for note in report.notes)
    markdown = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "No measured run carries a cache label" in markdown


def test_paired_plan_alternates_the_config_order():
    configs = (PairedConfig(label="t10"), PairedConfig(label="t16"))
    prompts = (
        BenchmarkPrompt(name="one", prompt="First"),
        BenchmarkPrompt(name="two", prompt="Second"),
    )
    plan = plan_paired_runs(configs, prompts, rounds=2, warmup=1)
    assert len(plan) == 12
    assert [slot.label for slot in plan if slot.round_index == 0] == [
        "t10",
        "t10",
        "t16",
        "t16",
    ]
    assert [slot.label for slot in plan if slot.round_index == 1] == [
        "t16",
        "t16",
        "t10",
        "t10",
    ]
    assert all(slot.warmup for slot in plan if slot.round_index == 0)
    assert not any(slot.warmup for slot in plan if slot.round_index)
    with pytest.raises(ValueError):
        plan_paired_runs((PairedConfig(label="only"),), prompts, rounds=1, warmup=0)


def test_override_spec_validates_and_leaves_the_original_alone():
    spec = ModelSpec(name="m", backend="llama_cpp_sharded", cpu_threads=16)
    updated = override_spec(spec, {"cpu_threads": 10})
    assert updated.cpu_threads == 10
    assert updated.name == "m"
    assert spec.cpu_threads == 16
    with pytest.raises(ValidationError):
        override_spec(spec, {"cpu_threads": 0})
    with pytest.raises(ValidationError):
        override_spec(spec, {"not_a_profile_field": 1})


def _paired_run(label, state, *, decode, ttft=20.0, working_set_gib=None):
    shard = None
    if working_set_gib is not None:
        shard = ShardSnapshot(
            runtime_attached=True,
            stream_bytes=8 * BYTES_PER_GB,
            window_bytes=11 * BYTES_PER_GB,
            peak_working_set_bytes=int(working_set_gib * BYTES_PER_GB),
        )
    return BenchmarkRun(
        prompt_name="one",
        repeat=0,
        text_sha256="a" * 64,
        text_chars=10,
        finish_reason=FinishReason.STOP,
        stats=_stats(
            backend_tokens_per_second=decode,
            tokens_per_second=decode,
            time_to_first_token_s=ttft,
        ),
        sampler=_summary(),
        shard=shard,
        decode_tokens_per_second=decode,
        cache_state=state,
        config_label=label,
    )


def test_paired_difference_orders_by_matched_pairs():
    runs = [
        _paired_run("t10", "warm", decode=5.0),
        _paired_run("t16", "warm", decode=4.0),
        # a cold t16 run has no cold counterpart, so it must be dropped rather than averaged
        _paired_run("t16", "cold", decode=1.0),
    ]
    item = paired_difference(
        runs,
        labels=["t10", "t16"],
        metric="decode_tokens_per_second",
        extract=lambda run: run.decode_tokens_per_second,
        higher_is_better=True,
    )
    assert item.pairs == 1
    assert item.deltas == pytest.approx((1.0,))
    assert item.consistent is True
    assert item.better == "t10"
    assert item.skipped == 1
    assert item.reference_wins == 1 and item.comparison_wins == 0


def test_paired_difference_flips_for_lower_is_better_metrics():
    runs = [
        _paired_run("a", "warm", decode=2.0, ttft=40.0),
        _paired_run("b", "warm", decode=2.0, ttft=10.0),
    ]
    item = paired_difference(
        runs,
        labels=["a", "b"],
        metric="time_to_first_token_s",
        extract=lambda run: run.stats.time_to_first_token_s,
        higher_is_better=False,
    )
    assert item.mean_delta == pytest.approx(30.0)
    assert item.better == "b"
    # The delta is still physically positive, but the win tally follows the metric's direction,
    # so a "wins" column can never point at the config the report calls worse.
    assert item.reference_wins == 0 and item.comparison_wins == 1
    assert item.consistent is True
    assert "b ahead" in item.direction()
    assert item.ties == 0


def test_paired_difference_calls_an_all_tie_no_evidence():
    runs = [
        _paired_run("a", "warm", decode=2.0),
        _paired_run("b", "warm", decode=2.0),
    ]
    item = paired_difference(
        runs,
        labels=["a", "b"],
        metric="decode_tokens_per_second",
        extract=lambda run: run.decode_tokens_per_second,
        higher_is_better=True,
    )
    assert item.pairs == 1
    assert item.ties == 1
    assert item.consistent is False
    assert item.better is None
    assert "tied" in item.direction()


def test_run_paired_benchmark_applies_and_restores_the_profile(settings, tmp_path):
    registry = ModelRegistry(
        {"m": ModelSpec(name="m", backend="llama_cpp_sharded", cpu_threads=16)}
    )
    seen = []

    class PairedResident:
        closed = False

        async def shard_status(self):
            return {
                "runtime_attached": True,
                "stream_shards": 65,
                "stream_bytes": 8 * BYTES_PER_GB,
                "window_bytes": 11 * BYTES_PER_GB,
                "hits": 100,
                "misses": 0,
                "process_peak_working_set_bytes": int(10.2 * BYTES_PER_GB),
                "load_latency_s": 2.1,
                "load_throughput": {
                    "artifact_bytes": 8 * BYTES_PER_GB,
                    "apparent_mib_per_s": 3900.0,
                },
            }

        async def generate(self, prompt, *, max_tokens=None, temperature=None, seed=None):
            threads = registry.get("m").cpu_threads
            seen.append(threads)
            decode = 5.0 if threads == 10 else 1.0
            return GenerationResult(
                text="answer",
                finish_reason=FinishReason.STOP,
                stats=_stats(backend_tokens_per_second=decode, tokens_per_second=decode),
            )

        async def close(self):
            self.closed = True

    resident = PairedResident()
    report = run(
        run_paired_benchmark(
            settings,
            resident,
            registry,
            model_name="m",
            configs=(
                PairedConfig(label="t10", overrides={"cpu_threads": 10}),
                PairedConfig(label="t16", overrides={"cpu_threads": 16}),
            ),
            prompts=(BenchmarkPrompt(name="one", prompt="First"),),
            rounds=2,
            warmup=1,
            max_tokens=32,
            seed=42,
            temperature=0.0,
            sampler_factory=FakeSampler,
            probe_factory=lambda: _probe(CacheState.WARM, 4800.0),
            output_dir=tmp_path,
        )
    )
    assert seen == [10, 16, 16, 10, 10, 16]
    assert registry.get("m").cpu_threads == 16
    assert resident.closed is True
    assert len(report.runs) == 4
    assert [run.config_label for run in report.runs] == ["t16", "t10", "t10", "t16"]
    assert report.per_config["t10"].decode_tokens_per_second_mean == pytest.approx(5.0)
    assert report.per_config["t16"].decode_tokens_per_second_mean == pytest.approx(1.0)
    decode = next(item for item in report.differences if item.metric == "decode_tokens_per_second")
    assert decode.pairs == 2
    assert decode.consistent is True
    assert decode.better == "t10"
    assert decode.mean_delta == pytest.approx(4.0)
    assert report.runs[0].shard.peak_working_set_bytes == int(10.2 * BYTES_PER_GB)
    assert report.runs[0].shard.load_mib_per_s == pytest.approx(3900.0)
    for name in ("paired.csv", "paired.md", "paired.json", "paired_differences.csv"):
        assert (tmp_path / name).is_file()
    with (tmp_path / "paired.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["config_label"] for row in rows] == ["t16", "t10", "t10", "t16"]
    assert rows[0]["peak_working_set_gib"] == "10.2"
    markdown = (tmp_path / "paired.md").read_text(encoding="utf-8")
    assert "Matched-pair differences" in markdown
    assert "t10 (cpu_threads=10)" in markdown
    assert "config/models.yaml is" in markdown
    assert "Better in pairs (t10/t16)" in markdown
    assert "- decode_tokens_per_second: t10 ahead." in markdown


def test_run_paired_benchmark_refuses_an_unregistered_profile(settings):
    registry = ModelRegistry.empty()
    with pytest.raises(ValueError, match="not present in the model registry"):
        run(
            run_paired_benchmark(
                settings,
                FakeResident(),
                registry,
                model_name="missing",
                configs=(PairedConfig(label="a"), PairedConfig(label="b")),
                prompts=(BenchmarkPrompt(name="one", prompt="First"),),
                rounds=1,
                max_tokens=8,
                seed=1,
                temperature=0.0,
            )
        )
