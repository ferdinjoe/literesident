# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""The cross-engine benchmark harness: endpoint adapter, cache label, interleaved pairing.

These tests never open a socket, load a model or start a process. The HTTP layer is a mocked
transport and the engines are fakes that return a fixed rate, so what is under test is the
measurement contract: identical arguments to every endpoint, a cold run never averaged with a
warm one, and an unmeasurable field left empty instead of filled in from the neighbouring engine.
"""

import asyncio
import csv
import hashlib
import json

import httpx
import pytest

from literesident.config import BYTES_PER_GB
from literesident.models.base import FinishReason, GenerationResult, GenerationStats
from literesident.performance import (
    CROSS_ENGINE_PROMPTS,
    BenchmarkPrompt,
    CacheProbeResult,
    CacheState,
    EngineClient,
    EngineTarget,
    ShardSnapshot,
    parse_engine_spec,
    parse_engine_specs,
    probe_paths,
    resolve_cache_paths,
    run_engine_benchmark,
)


def run(coro):
    return asyncio.run(coro)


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


def _clock(values):
    iterator = iter(values)
    return lambda: next(iterator)


def _manifest(tmp_path, *, files=3, size_mib=1):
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


class FakeSampler:
    def __init__(self, names, interval):
        self.names = names
        self.interval = interval

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    def summary(self, generated_tokens=None):
        return FakeSampler._summary(generated_tokens)

    @staticmethod
    def _summary(generated_tokens):
        from literesident.performance.sampler import SamplerSummary

        return SamplerSummary(
            duration_s=70.0,
            sample_count=4,
            mean_cpu_percent=80.0,
            peak_cpu_percent=95.0,
            thermal_sensor_available=False,
            peak_backend_rss_gb=9.2,
            process_read_bytes=512 * 1024,
            read_bytes_per_generated_token=(
                512 * 1024 / generated_tokens if generated_tokens else None
            ),
        )


def _target(label="coli", **overrides):
    values = dict(
        label=label,
        base_url=f"http://{label}.test/v1",
        model="qwen3-coder-q3",
        engine="colibri",
        quantization="UD-Q3_K_XL",
        process_names=("coli",),
    )
    values.update(overrides)
    return EngineTarget(**values)


class FakeEngine:
    """Stands in for an endpoint: returns a fixed rate and records the arguments it was sent."""

    def __init__(self, target, *, decode, text="answer", status=None, rss=None):
        self.target = target
        self.decode = decode
        self.text = text
        self.status = status
        self.calls = []
        self.closed = False
        self.rss = rss

    async def shard_status(self):
        return self.status

    async def generate(self, prompt, *, max_tokens=None, temperature=None, seed=None):
        self.calls.append((prompt, max_tokens, temperature, seed))
        return GenerationResult(
            text=self.text,
            finish_reason=FinishReason.STOP,
            stats=_stats(
                model=self.target.model or "",
                backend=f"engine:{self.target.label}",
                backend_tokens_per_second=self.decode,
                tokens_per_second=self.decode,
                peak_backend_rss_gb=self.rss if self.rss is not None else 9.0,
            ),
        )

    async def close(self):
        self.closed = True


def _benchmark(
    settings,
    tmp_path=None,
    *,
    targets=None,
    probe_factory=None,
    clients=None,
    rounds=2,
    prompts=None,
):
    targets = targets or (_target("coli"), _target("litellm", engine="llama.cpp"))
    return run(
        run_engine_benchmark(
            settings,
            targets,
            prompts=prompts or (BenchmarkPrompt(name="one", prompt="First", max_tokens=64),),
            rounds=rounds,
            warmup=1,
            max_tokens=128,
            seed=42,
            temperature=0.0,
            sampler_factory=FakeSampler,
            probe_factory=probe_factory or (lambda target: _probe(CacheState.WARM, 4800.0)),
            client_factory=lambda target: (clients or {})[target.label],
            output_dir=tmp_path,
        )
    )


def test_parse_engine_spec_keeps_the_url_and_splits_the_options():
    target = parse_engine_spec(
        "coli=http://127.0.0.1:8000/v1,model=qwen3-coder-q3,quant=UD-Q3_K_XL,"
        "process=coli+coli-monitor,cache=D:/coli/a.gguf+D:/coli/b.gguf,status=/shards/status"
    )
    assert target.label == "coli"
    # The label splits at the first "=", so the URL keeps its scheme, colon and port.
    assert target.base_url == "http://127.0.0.1:8000/v1"
    assert target.quantization == "UD-Q3_K_XL"
    assert target.process_names == ("coli", "coli-monitor")
    assert target.cache_paths == ("D:/coli/a.gguf", "D:/coli/b.gguf")
    assert target.status_path == "/shards/status"
    assert target.identity["model"] == "qwen3-coder-q3"
    assert "quantization=UD-Q3_K_XL" in target.describe()


def test_parse_engine_spec_refuses_a_malformed_or_unknown_option():
    with pytest.raises(ValueError, match="must be label=URL"):
        parse_engine_spec("http://127.0.0.1:8000/v1")
    with pytest.raises(ValueError, match="not key=value"):
        parse_engine_spec("coli=http://x.test/v1,bareword")
    with pytest.raises(ValueError, match="unknown engine option"):
        parse_engine_spec("coli=http://x.test/v1,procss=coli")
    with pytest.raises(ValueError, match="base_url must start"):
        parse_engine_spec("coli=ftp://x.test/v1")
    with pytest.raises(ValueError, match="labels must be unique"):
        parse_engine_specs(["a=http://x.test/v1", "a=http://y.test/v1"])


def test_resolve_cache_paths_reads_manifests_directories_and_plain_files(tmp_path):
    manifest = _manifest(tmp_path, files=3)
    resolved = resolve_cache_paths([str(manifest)])
    assert len(resolved) == 3
    assert all(path.name.endswith(".gguf") for path in resolved)
    other = tmp_path / "weights"
    other.mkdir()
    (other / "b.gguf").write_bytes(b"2")
    (other / "a.gguf").write_bytes(b"1")
    (other / "notes.txt").write_text("ignored")
    assert [path.name for path in resolve_cache_paths([str(other)])] == ["a.gguf", "b.gguf"]
    assert resolve_cache_paths([str(tmp_path / "absent.json"), "nonsense.gguf"]) == []


def test_probe_paths_labels_a_foreign_engine_without_a_manifest(tmp_path):
    cold = tmp_path / "model.gguf"
    cold.write_bytes(b"\0" * (4 * BYTES_PER_GB // 1024))
    result = probe_paths(
        [cold],
        samples=1,
        chunk_mib=4,
        clock=_clock([0.0, 0.2]),
        free_ram=lambda: 13.0,
        origin="engine coli weight files",
    )
    assert result.state is CacheState.COLD
    assert result.mib_per_s == pytest.approx(20.0)
    assert result.files_available == 1
    assert any("not cached" in note for note in result.notes)
    warm = probe_paths(
        [cold], samples=1, chunk_mib=4, clock=_clock([0.0, 0.0008]), free_ram=lambda: 13.0
    )
    assert warm.state is CacheState.WARM
    empty = probe_paths([], origin="engine coli weight files")
    assert empty.state is CacheState.UNKNOWN
    assert any("names no readable file" in note for note in empty.notes)


def _sse(chunks):
    body = "\n\n".join(f"data: {json.dumps(chunk)}" for chunk in chunks)
    return body + "\n\ndata: [DONE]\n\n"


def test_engine_client_streams_an_endpoint_reply_into_lite_resident_stats():
    body = _sse(
        [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            {"choices": [{"delta": {"content": "North"}}]},
            {"choices": [{"delta": {"content": " site"}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {
                "usage": {"prompt_tokens": 61, "completion_tokens": 3},
                "timings": {"predicted_per_second": 28.4, "prompt_per_second": 900.0},
            },
        ]
    )
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    client = EngineClient(_target(), transport=httpx.MockTransport(handler))
    result = run(client.generate("Question", max_tokens=320, temperature=0.0, seed=42))
    assert result.text == "North site"
    assert result.reasoning_text == "plan"
    assert result.finish_reason is FinishReason.LENGTH
    assert result.stats.backend == "engine:coli"
    assert result.stats.model == "qwen3-coder-q3"
    assert result.stats.prompt_tokens_per_second == pytest.approx(900.0)
    assert result.stats.backend_tokens_per_second == pytest.approx(28.4)
    # Streaming is what makes TTFT exist at all; the buffered resident path reports none.
    assert result.stats.time_to_first_token_s is not None
    assert seen["model"] == "qwen3-coder-q3"
    assert seen["max_tokens"] == 320
    assert seen["seed"] == 42
    assert seen["stream"] is True


def test_engine_client_reports_no_status_for_an_endpoint_without_one():
    missing = EngineClient(
        _target(status_path="/shards/status"),
        transport=httpx.MockTransport(lambda request: httpx.Response(404, text="no route")),
    )
    assert run(missing.shard_status()) is None
    silent = EngineClient(_target())
    assert run(silent.shard_status()) is None

    def serving(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "runtime_attached": True,
                "stream_shards": 65,
                "stream_bytes": 8 * BYTES_PER_GB,
                "hits": 10,
                "misses": 1,
            },
        )

    client = EngineClient(
        _target(status_path="/shards/status"), transport=httpx.MockTransport(serving)
    )
    payload = run(client.shard_status())
    assert payload["stream_shards"] == 65
    assert ShardSnapshot.from_status(payload).hit_rate == pytest.approx(10 / 11)


def test_run_engine_benchmark_interleaves_and_never_mixes_cache_states(settings, tmp_path):
    engines = {
        "coli": FakeEngine(_target("coli"), decode=28.0, text="coli answer", rss=11.5),
        "litellm": FakeEngine(_target("litellm"), decode=4.0, text="llama answer", rss=14.25),
    }
    order = []

    def probe(target):
        order.append(target.label)
        # One engine measured while still cold: that pair must be dropped, not averaged.
        if len(order) == 3:
            return _probe(CacheState.COLD, 40.0)
        return _probe(CacheState.WARM, 4800.0)

    report = _benchmark(settings, tmp_path, probe_factory=probe, clients=engines)
    assert order[:2] == ["coli", "litellm"]
    assert order[2:4] == ["litellm", "coli"]
    assert [item.config_label for item in report.runs] == ["litellm", "coli", "coli", "litellm"]
    decode = next(item for item in report.differences if item.metric == "decode_tokens_per_second")
    assert decode.pairs == 1
    # The mixed round leaves both of its runs unpaired, and says so in cache-state terms.
    assert decode.skipped == 2
    assert all("cache state" in reason for reason in decode.skip_reasons)
    assert decode.better == "coli"
    assert engines["coli"].closed and engines["litellm"].closed
    # The prompt's own budget wins over the run default, and every engine gets the same triple.
    assert engines["coli"].calls[0][1] == 64
    assert engines["coli"].calls[0][2:] == (0.0, 42)
    by_label = {item.config_label: item for item in report.runs}
    assert by_label["coli"].text_sha256 == hashlib.sha256(b"coli answer").hexdigest()
    assert by_label["coli"].cache_state == "warm"
    with (tmp_path / "paired.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["run_backend"] == "engine:litellm"
    assert rows[0]["config_label"] == "litellm"
    with (tmp_path / "engines.csv").open(encoding="utf-8", newline="") as handle:
        targets = list(csv.DictReader(handle))
    assert [row["label"] for row in targets] == ["coli", "litellm"]
    assert targets[0]["quantization"] == "UD-Q3_K_XL"
    assert targets[0]["process_names"] == "coli"
    markdown = (tmp_path / "paired.md").read_text(encoding="utf-8")
    assert "engine=colibri" in markdown


def test_run_engine_benchmark_compares_the_process_tree_peak(settings):
    engines = {
        "coli": FakeEngine(_target("coli"), decode=28.0, rss=11.5),
        "litellm": FakeEngine(_target("litellm"), decode=4.0, rss=14.25),
    }
    report = _benchmark(settings, clients=engines)
    rss = next(item for item in report.differences if item.metric == "peak_backend_rss_gib")
    assert rss.pairs == 2
    assert rss.higher_is_better is False
    assert rss.better == "coli"
    assert rss.mean_delta == pytest.approx(-2.75)
    assert "peak RSS" in report.as_markdown()


def test_run_engine_benchmark_pairs_every_engine_when_there_are_three(settings):
    engines = {
        "coli": FakeEngine(_target("coli"), decode=28.0),
        "litellm": FakeEngine(_target("litellm"), decode=4.0),
        "mag": FakeEngine(_target("mag"), decode=12.0),
    }
    report = _benchmark(
        settings,
        targets=(_target("coli"), _target("litellm"), _target("mag")),
        clients=engines,
        rounds=1,
    )
    pairs = {(item.reference, item.comparison) for item in report.differences}
    assert pairs == {("coli", "litellm"), ("coli", "mag"), ("litellm", "mag")}
    markdown = report.as_markdown()
    assert "Better in pairs (per row)" in markdown
    assert "coli vs mag" in markdown


def test_run_engine_benchmark_records_what_it_cannot_measure(settings):
    engines = {
        "coli": FakeEngine(_target("coli", process_names=()), decode=28.0),
        "litellm": FakeEngine(_target("litellm"), decode=4.0),
    }
    report = _benchmark(
        settings,
        targets=(_target("coli", process_names=()), _target("litellm")),
        clients=engines,
        rounds=1,
    )
    notes = "\n".join(report.notes)
    assert "coli declares no process name" in notes
    assert "publishes a status document" in notes
    assert "Every measured run was labelled warm." in notes


def test_run_engine_benchmark_leaves_runs_unlabelled_without_a_probe(settings):
    engines = {
        "coli": FakeEngine(_target("coli"), decode=28.0),
        "litellm": FakeEngine(_target("litellm"), decode=4.0),
    }
    report = _benchmark(settings, probe_factory=lambda target: None, clients=engines, rounds=1)
    assert all(item.cache_state is None for item in report.runs)
    decode = next(item for item in report.differences if item.metric == "decode_tokens_per_second")
    # Unlabelled runs share one label, so they still pair - but the report says they claim no state.
    assert decode.pairs == 1
    assert any("no cache label" in note for note in report.notes)


def test_run_engine_benchmark_refuses_a_lone_endpoint(settings):
    engines = {"coli": FakeEngine(_target("coli"), decode=28.0)}
    with pytest.raises(ValueError, match="at least two endpoints"):
        _benchmark(settings, targets=(_target("coli"),), clients=engines)
    with pytest.raises(ValueError, match="labels must be unique"):
        _benchmark(
            settings,
            targets=(_target("coli"), _target("coli")),
            clients={"coli": engines["coli"]},
        )


def test_cross_engine_workloads_are_fixed_and_distinct():
    names = [prompt.name for prompt in CROSS_ENGINE_PROMPTS]
    assert names == ["document_qa", "lesson_plan", "coding", "tamil_english"]
    assert len({prompt.prompt for prompt in CROSS_ENGINE_PROMPTS}) == 4
    assert all(prompt.max_tokens and prompt.max_tokens >= 256 for prompt in CROSS_ENGINE_PROMPTS)
    # The document workload must carry its own context: retrieval is not part of this harness, so
    # a question needing a passage it does not contain would measure nothing.
    assert "PASSAGE" in CROSS_ENGINE_PROMPTS[0].prompt
    assert "1,184 MW" in CROSS_ENGINE_PROMPTS[0].prompt
