# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Run one fixed prompt set against any OpenAI-compatible CPU engine, from the same harness.

Every number LiteResident has published so far was produced by driving ``ResidentModel``
in-process, which measures the LiteResident execution path only. An engine claim such as
"26-30 tokens/s CPU" or "2x faster than Ollama" is a vendor statement about a different
machine, so it cannot be compared against this laptop's 0.886 tokens/s for Qwen3.8-27B or
21.2 tokens/s for Param2 (docs/performance_tuning.md, docs/model_sharding.md). This module gives
one measured basis for all of them: the same prompts, the same seed, the same token budget, the
same cache-state label, pushed over the same wire shape at whatever endpoint the user started.

Two rules survive from the in-process harness and are the reason it exists at all:

* A run is labelled cold or warm by an actual probe of the weight files, and a cold number is
  never averaged with a warm one. On this host the same arguments measured 74.49 and 153.05
  prompt tokens/s at the two ends of one ordered sweep, which is wider than any engine choice.
* Engines are interleaved, round by round, in alternating order, so elapsed-time drift - clock
  state, page-cache warmth, a thermal ramp - lands on every engine in matching positions.

Nothing here downloads a model, installs an engine, or starts a process. A target is an endpoint
that is already listening; telemetry an endpoint does not expose - shard hit rate, load
throughput, window accounting - is reported as unavailable rather than inferred from the
engine's name.
"""

import asyncio
import csv
import hashlib
import itertools
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from literesident.config import OpenAiCompatEndpointSettings
from literesident.models.base import (
    BackendError,
    FinishReason,
    GenerationRequest,
    GenerationResult,
)
from literesident.models.http_utils import bounded_get, open_client
from literesident.models.openai_compat import OpenAiCompatBackend
from literesident.performance.benchmark import (
    BenchmarkPrompt,
    BenchmarkRun,
    ShardSnapshot,
    aggregate_runs,
)
from literesident.performance.cache_probe import (
    CacheProbeResult,
    probe_paths,
    stream_shard_paths,
)
from literesident.performance.paired import (
    PairedConfig,
    PairedReport,
    plan_paired_runs,
    summarize_paired,
)
from literesident.performance.sampler import ResourceSampler

_FROZEN = ConfigDict(extra="forbid", frozen=True)

# The options ``parse_engine_spec`` accepts after the URL. Anything else is an error rather than a
# silently dropped field, because a typo in a benchmark flag produces a plausible-looking wrong run.
_SPEC_KEYS = {
    "model": "model",
    "engine": "engine",
    "quant": "quantization",
    "process": "process_names",
    "cache": "cache_paths",
    "status": "status_path",
}


class EngineTarget(BaseModel):
    """One endpoint to benchmark, plus what the harness needs to label its runs.

    ``cache_paths`` is what the cold/warm probe reads. Point it at a LiteResident runtime shard
    manifest, a directory of GGUFs, or individual weight files; a target with no readable path
    yields unlabelled runs, which the report states instead of assuming warm.

    ``process_names`` is what the resource sampler sums for the process-tree peak working set.
    Matching is by executable name plus descendants, so an engine that spawns children needs only
    the parent name. An empty tuple means RAM is not measured for that target - reported as
    unavailable, never as zero.

    ``status_path`` is read relative to ``base_url``, so a LiteResident endpoint whose base URL
    already ends in ``/v1`` takes ``/shards/status``.
    """

    model_config = _FROZEN

    label: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model: str | None = None
    engine: str = "openai-compatible"
    quantization: str | None = None
    process_names: tuple[str, ...] = ()
    cache_paths: tuple[str, ...] = ()
    status_path: str | None = None
    timeout_seconds: float = Field(900.0, gt=0)
    first_token_timeout_seconds: float = Field(3600.0, gt=0)

    @field_validator("base_url")
    @classmethod
    def base_url_must_be_http(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {value!r}")
        return value

    @property
    def identity(self) -> dict[str, Any]:
        """The per-run provenance fields, in the order the report prints them."""
        return {
            "engine": self.engine,
            "model": self.model or "(endpoint default)",
            "quantization": self.quantization or "(unstated)",
            "base_url": self.base_url,
        }

    def describe(self) -> str:
        return f"{self.label} (" + ", ".join(f"{k}={v}" for k, v in self.identity.items()) + ")"


def parse_engine_spec(spec: str) -> EngineTarget:
    """Parse ``label=URL[,model=ID][,quant=Q][,process=a+b][,cache=p+q][,status=/path]``.

    The label splits at the first ``=`` so the URL keeps its own colon and slashes. Multi-valued
    options use ``+`` because a Windows path may contain a comma but never a plus.
    """
    label, sep, remainder = spec.partition("=")
    label = label.strip()
    if not sep or not label:
        raise ValueError(
            f"engine spec {spec!r} must be label=URL, e.g. "
            "'litellm=http://127.0.0.1:8080/v1,model=qwen3-coder'"
        )
    pieces = [piece.strip() for piece in remainder.split(",") if piece.strip()]
    if not pieces:
        raise ValueError(f"engine spec {spec!r} carries no URL after the label")
    values: dict[str, Any] = {"label": label, "base_url": pieces[0]}
    for piece in pieces[1:]:
        key, eq, raw = piece.partition("=")
        if not eq:
            raise ValueError(f"engine option {piece!r} is not key=value")
        name = _SPEC_KEYS.get(key.strip().casefold())
        if name is None:
            raise ValueError(
                f"unknown engine option {key!r}; supported: " + ", ".join(sorted(_SPEC_KEYS))
            )
        raw = raw.strip()
        if name in ("process_names", "cache_paths"):
            values[name] = tuple(part.strip() for part in raw.split("+") if part.strip())
        else:
            values[name] = raw
    return EngineTarget(**values)


def parse_engine_specs(specs: Sequence[str]) -> tuple[EngineTarget, ...]:
    targets = tuple(parse_engine_spec(spec) for spec in specs)
    labels = [target.label for target in targets]
    if len(set(labels)) != len(labels):
        raise ValueError(f"engine labels must be unique, got {labels}")
    return targets


def resolve_cache_paths(paths: Sequence[str]) -> list[Path]:
    """Expand target cache paths into the files a cold/warm probe can actually read.

    A ``.json`` is read as a LiteResident runtime shard manifest, a directory contributes its
    ``*.gguf`` files, and anything else is taken as itself if it exists. Nothing is created, moved
    or sized; an unreadable path is dropped, and a target that resolves to nothing reports its
    runs as unlabelled rather than claiming a state.
    """
    files: list[Path] = []
    for raw in paths:
        candidate = Path(raw).expanduser()
        if candidate.is_dir():
            files.extend(sorted(part for part in candidate.glob("*.gguf") if part.is_file()))
        elif candidate.suffix.casefold() == ".json":
            files.extend(stream_shard_paths(candidate))
        elif candidate.is_file():
            files.append(candidate)
    return files


class EngineClient:
    """Drives one endpoint through the OpenAI wire format and returns LiteResident stats.

    The shape matches what the paired runner expects of an in-process resident - ``generate``
    plus optional ``shard_status`` and ``close`` - so cross-engine A/B reuses the interleaving,
    the matched-pair arithmetic and the report writer instead of a parallel implementation.

    It streams rather than buffering for one measurable reason: time to first token only exists
    on a stream, and TTFT is where a disk-resident engine and a RAM-resident one differ most.
    """

    def __init__(
        self,
        target: EngineTarget,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        context_tokens: int = 4096,
    ) -> None:
        self.target = target
        self._context_tokens = context_tokens
        self._transport = transport
        self._endpoint = OpenAiCompatEndpointSettings(
            base_url=target.base_url,
            timeout_seconds=target.timeout_seconds,
            first_token_timeout_seconds=target.first_token_timeout_seconds,
            process_names=target.process_names,
        )
        self._backend = OpenAiCompatBackend(
            self._endpoint,
            name=f"engine:{target.label}",
            transport=transport,
            display_name=target.describe(),
        )

    async def generate(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> GenerationResult:
        request = GenerationRequest(
            model=self.target.model or "default",
            prompt=prompt,
            max_tokens=max_tokens or 1,
            temperature=temperature,
            seed=seed,
            context_tokens=self._context_tokens,
        )
        text: list[str] = []
        reasoning: list[str] = []
        finish: FinishReason | None = None
        stats: Any = None
        async for event in self._backend.stream(request):
            if event.text:
                text.append(event.text)
            if event.reasoning_text:
                reasoning.append(event.reasoning_text)
            if event.stats is not None:
                stats = event.stats
            if event.done:
                finish = event.finish_reason
        if stats is None:
            raise BackendError(
                f"{self.target.base_url} produced no completion event for a benchmark run"
            )
        answer = "".join(text)
        return GenerationResult(
            text=answer,
            reasoning_text="".join(reasoning) or None,
            finish_reason=finish or FinishReason.STOP,
            stats=stats.model_copy(update={"model": self.target.model or stats.model}),
        )

    async def shard_status(self) -> dict[str, Any] | None:
        """Read the engine's own status document, or report nothing.

        Only an engine that publishes shard telemetry belongs here. A 404 - which is what a plain
        llama-server, ``coli serve`` or Magnitude endpoint returns - leaves those columns empty for
        this target rather than echoing the neighbouring engine's numbers.
        """
        if self.target.status_path is None:
            return None
        try:
            async with open_client(
                self._endpoint, transport=self._transport
            ) as client:
                response = await bounded_get(client, self.target.status_path)
        except (httpx.HTTPError, BackendError):
            return None
        if response.status_code != 200:
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None

    async def close(self) -> None:
        """Nothing to release: the backend opens one client per call."""


CROSS_ENGINE_PROMPTS: tuple[BenchmarkPrompt, ...] = (
    BenchmarkPrompt(
        name="document_qa",
        prompt=(
            "Answer using only the passage below, and quote the figure you used.\n\n"
            "PASSAGE: The Kaveri grid tie-in study recorded a demand floor of 412 MW between "
            "02:00 and 04:30, a morning ramp of 96 MW per quarter-hour from 06:00, and a "
            "measured peak of 1,184 MW at 20:15. Losses on the 66 kV loop were 3.4 % at the "
            "floor and 6.1 % at the peak. Two 150 MWh battery sites were modelled; the study "
            "recommended the northern site only, because the southern site's cable was rated "
            "for 130 MW against a 142 MW worst-case flow.\n\n"
            "QUESTION: Which battery site does the study recommend, on what numeric grounds, "
            "and what is the loss difference in percentage points between the demand floor and "
            "the peak?"
        ),
        max_tokens=320,
    ),
    BenchmarkPrompt(
        name="lesson_plan",
        prompt=(
            "Write a 40-minute lesson plan for a mixed-ability Grade 9 class on why the same "
            "currency moves in value against another currency. Use these headings exactly: "
            "Learning objective, Prior knowledge, Mini-lecture (8 minutes), Worked example, "
            "Paired activity (12 minutes), Check for understanding, Common misconception. "
            "Give one concrete numbers-based worked example and one misconception a 14-year-old "
            "actually makes."
        ),
        max_tokens=400,
    ),
    BenchmarkPrompt(
        name="coding",
        prompt=(
            "Write a Python function `parse_range(text)` that accepts strings like '1-5', '7' "
            "and '02-11' and returns the inclusive list of integers, raising ValueError on a "
            "reversed range such as '9-3' and on anything non-numeric. Add type hints, then "
            "give four pytest cases that cover the reversed range and the zero-padded input. "
            "No prose outside the code block."
        ),
        max_tokens=320,
    ),
    BenchmarkPrompt(
        name="tamil_english",
        prompt=(
            "Ondu laptop-la local LLM run panrappo 'memory bandwidth' nu enna? Explain in "
            "Tamil written in Tamil script, mixed with English technical terms, how reading the "
            "model weights on every token limits tokens per second even when the CPU is idle. "
            "Give one everyday analogy from a kitchen or a bus stand, then state in one line "
            "when a faster SSD helps and when it does not. Keep it under 180 words."
        ),
        max_tokens=320,
    ),
)


def write_targets_csv(targets: Sequence[EngineTarget], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "label",
        "engine",
        "model",
        "quantization",
        "base_url",
        "status_path",
        "process_names",
        "cache_paths",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for target in targets:
            writer.writerow(
                {
                    "label": target.label,
                    "engine": target.engine,
                    "model": target.model,
                    "quantization": target.quantization,
                    "base_url": target.base_url,
                    "status_path": target.status_path,
                    "process_names": " ".join(target.process_names),
                    "cache_paths": " ".join(target.cache_paths),
                }
            )


def build_probe(
    target: EngineTarget,
    settings: Any,
    probe_factory: Callable[[EngineTarget], CacheProbeResult] | None,
) -> Callable[[], CacheProbeResult] | None:
    """Return a per-run probe for one target, or ``None`` when its state cannot be measured."""
    if probe_factory is not None:
        return lambda: probe_factory(target)
    configured = settings.performance.cache_probe
    if not configured.enabled:
        return None
    files = resolve_cache_paths(target.cache_paths)
    if not files:
        return None
    return lambda: probe_paths(
        files,
        samples=configured.samples,
        chunk_mib=configured.chunk_mib,
        threshold_mib_per_s=configured.cold_threshold_mib_per_s,
        origin=f"engine {target.label} weight files",
    )


async def run_engine_benchmark(
    settings: Any,
    targets: Sequence[EngineTarget],
    *,
    prompts: Sequence[BenchmarkPrompt] = CROSS_ENGINE_PROMPTS,
    rounds: int,
    warmup: int = 1,
    max_tokens: int,
    seed: int,
    temperature: float,
    sampler_factory: Callable[[tuple[str, ...], int], Any] = ResourceSampler,
    probe_factory: Callable[[EngineTarget], CacheProbeResult] | None = None,
    client_factory: Callable[[EngineTarget], Any] | None = None,
    output_dir: Path | None = None,
) -> PairedReport:
    """Interleave ``targets`` over matched (prompt, round) pairs and report the differences.

    The result is the same artifact the profile-tuning A/B writes, with each config label standing
    for one engine. Two labels give one difference table; three or more produce one table per
    unordered pair, so no engine is only ever compared against the first one.
    """
    if len(targets) < 2:
        raise ValueError("cross-engine benchmarking needs at least two endpoints")
    if not prompts:
        raise ValueError("at least one benchmark prompt is required")
    labels = [target.label for target in targets]
    if len(set(labels)) != len(labels):
        raise ValueError(f"engine labels must be unique, got {labels}")
    by_label = {target.label: target for target in targets}
    configs = tuple(
        PairedConfig(label=target.label, overrides=dict(target.identity)) for target in targets
    )
    interval_ms = settings.performance.benchmark.sample_interval_ms
    clients = {
        target.label: (
            client_factory(target) if client_factory is not None else EngineClient(target)
        )
        for target in targets
    }
    probes = {target.label: build_probe(target, settings, probe_factory) for target in targets}
    plan = plan_paired_runs(configs, prompts, rounds=rounds, warmup=warmup)
    runs: list[BenchmarkRun] = []
    first_probe: CacheProbeResult | None = None
    previous: dict[str, ShardSnapshot | None] = {}
    try:
        for slot in plan:
            target = by_label[slot.label]
            client = clients[slot.label]
            status = getattr(client, "shard_status", None)
            before = ShardSnapshot.from_status(await status() if status else None)
            probe = await _run_probe(probes[slot.label])
            prompt = next(item for item in prompts if item.name == slot.prompt_name)
            sampler = sampler_factory(target.process_names, interval_ms)
            async with sampler:
                result = await client.generate(
                    prompt.prompt,
                    max_tokens=prompt.max_tokens or max_tokens,
                    temperature=temperature,
                    seed=seed,
                )
            after = ShardSnapshot.from_status(await status() if status else None)
            summary = sampler.summary(result.stats.completion_tokens)
            if slot.warmup:
                previous[slot.label] = after
                continue
            if first_probe is None:
                first_probe = probe
            delta = (
                after.delta(before or previous.get(slot.label)) if after is not None else None
            )
            previous[slot.label] = after
            stats = result.stats.model_copy(
                update={
                    "peak_backend_rss_gb": _max_optional(
                        result.stats.peak_backend_rss_gb, summary.peak_backend_rss_gb
                    ),
                    "peak_cpu_percent": _max_optional(
                        result.stats.peak_cpu_percent, summary.peak_cpu_percent
                    ),
                }
            )
            runs.append(
                BenchmarkRun(
                    prompt_name=prompt.name,
                    repeat=slot.round_index,
                    text_sha256=hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
                    text_chars=len(result.text),
                    finish_reason=result.finish_reason or FinishReason.STOP,
                    stats=stats,
                    sampler=summary,
                    shard=delta,
                    decode_tokens_per_second=(
                        stats.backend_tokens_per_second
                        if stats.backend_tokens_per_second is not None
                        else stats.tokens_per_second
                    ),
                    cache_state=(str(probe.state) if probe else None),
                    cache_probe_mib_per_s=(probe.mib_per_s if probe else None),
                    cache_probe_seconds=(probe.seconds if probe else None),
                    free_ram_gib=(probe.free_ram_gb if probe else None),
                    config_label=slot.label,
                )
            )
    finally:
        for client in clients.values():
            close = getattr(client, "close", None)
            if close is not None:
                await close()

    differences = tuple(
        item
        for left, right in itertools.combinations(labels, 2)
        for item in summarize_paired(runs, labels=[left, right])
    )
    report = PairedReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=" | ".join(sorted({str(target.model or target.label) for target in targets})),
        backend=" | ".join(sorted({target.engine for target in targets})),
        configs=configs,
        prompts=tuple(prompts),
        rounds=rounds,
        warmup_runs=warmup,
        max_tokens=max_tokens,
        seed=seed,
        temperature=temperature,
        runs=tuple(runs),
        per_config={
            label: aggregate_runs([run for run in runs if run.config_label == label])
            for label in labels
        },
        differences=differences,
        cache_probe=first_probe,
        notes=_engine_notes(targets, runs, first_probe),
    )
    if output_dir is not None:
        report.write(output_dir)
        write_targets_csv(targets, output_dir / "engines.csv")
    return report


async def _run_probe(probe: Callable[[], CacheProbeResult] | None) -> CacheProbeResult | None:
    return await asyncio.to_thread(probe) if probe is not None else None


def _engine_notes(
    targets: Sequence[EngineTarget],
    runs: Sequence[BenchmarkRun],
    probe: CacheProbeResult | None,
) -> tuple[str, ...]:
    states = sorted({str(run.cache_state) for run in runs if run.cache_state})
    notes = [
        "Every target was called over its own OpenAI-compatible HTTP endpoint with the same "
        f"{len({run.prompt_name for run in runs})} prompt(s), one seed and one token budget, so "
        "the comparison is between engines as configured, not between prompt handling.",
        "Order alternates every round, so clock-state drift and page-cache warming affect each "
        "engine in the same position rather than favouring whichever ran last.",
        "Pairs whose two runs carried different cache labels are dropped; on this host a cold "
        "and a warm run differ by more than the engine choice does.",
        "Time to first token is present here because every target is streamed; the in-process "
        "profile A/B buffers and therefore reports none.",
        "Shard hit rate, window accounting and load throughput are filled only for a target that "
        "publishes a status document. An engine without one shows n/a, not the other engine's "
        "numbers.",
    ]
    unlabelled = sum(1 for run in runs if not run.cache_state)
    if unlabelled:
        notes.append(
            f"{unlabelled} of {len(runs)} measured runs carry no cache label because the target "
            "names no weight file this harness can read; those runs claim neither a cold nor a "
            "warm state."
        )
    elif len(states) == 1:
        notes.append(f"Every measured run was labelled {states[0]}.")
    if probe is not None and probe.free_ram_gb is not None:
        notes.append(
            f"Free RAM at the first probe was {probe.free_ram_gb:.2f} GiB, which is what decides "
            "whether an engine that keeps the whole model resident can run here at all."
        )
    for target in targets:
        if not target.process_names:
            notes.append(
                f"{target.label} declares no process name, so its process-tree peak working set "
                "is unmeasured rather than zero."
            )
    return tuple(notes)


def _max_optional(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    return max(values) if values else None
