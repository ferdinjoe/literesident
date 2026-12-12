# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Reproducible five-run baseline for CPU decode throughput.

The harness measures what the runtime reports and keeps every unavailable
measurement visibly ``None``: speculative acceptance (disabled), native prefetch
accuracy (no counter), and KV-cache bytes (no measured bytes-per-token profile)
are never estimated from proxies.

Every measured run is additionally labelled with the page-cache state its shard
bytes were in, because a cold and a warm run of the same arguments differ by more
than any tuning flag on this host. Results are split by that label and never
compared across it.
"""

import asyncio
import csv
import hashlib
import json
import statistics
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from literesident.config import BYTES_PER_GB, Settings
from literesident.models.base import FinishReason, GenerationStats
from literesident.performance.bottleneck import (
    BottleneckAssessment,
    BottleneckInputs,
    assess_bottleneck,
)
from literesident.performance.cache_probe import (
    CacheProbeResult,
    CacheState,
    describe_states,
    probe_cache,
)
from literesident.performance.hardware import HardwareReport
from literesident.performance.sampler import ResourceSampler, SamplerSummary

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class BenchmarkPrompt(BaseModel):
    model_config = _FROZEN

    name: str
    prompt: str
    max_tokens: int | None = None


class ShardSnapshot(BaseModel):
    model_config = _FROZEN

    runtime_attached: bool = False
    stream_shards: int = 0
    stream_bytes: int = 0
    window_bytes: int = 0
    hits: int = 0
    misses: int = 0
    maps: int = 0
    unmaps: int = 0
    evictions: int = 0
    failures: int = 0
    peak_mapped_bytes: int = 0
    hit_rate: float | None = None
    prefetch_accuracy: float | None = None
    # Absolute process sizes, not counters: the loader maps weight pages that never show
    # up in process I/O counters, so the working set is the only RAM signal here.
    working_set_bytes: int = 0
    private_working_set_bytes: int = 0
    peak_working_set_bytes: int = 0
    load_latency_s: float | None = None
    load_mib_per_s: float | None = None
    artifact_bytes: int = 0
    # Recorded so a paired run can say whether the opt-in warm-up pass actually ran for it.
    # A "warm" run whose pass was skipped by the probe and a warm run that read the bytes are the
    # same cache state but different experiments, and only this field tells them apart afterwards.
    warmup_state: str | None = None
    warmup_seconds: float | None = None
    warmup_bytes: int = 0
    warmup_reason: str | None = None
    # The window admission verdict, so a run can be shown - after the fact, in the CSV - to have
    # measured a MoE stream that the window could not hold. That is the 1.89 tokens/s case.
    admission_state: str | None = None
    expert_count: int | None = None
    admission_shortfall_bytes: int = 0
    admission_over_commit_bytes: int = 0

    @classmethod
    def from_status(cls, status: dict[str, Any] | None) -> "ShardSnapshot | None":
        if not status or not status.get("runtime_attached"):
            return None
        hits = int(status.get("hits") or 0)
        misses = int(status.get("misses") or 0)
        total = hits + misses
        load = status.get("load_throughput") or {}
        warmup = status.get("warmup") or {}
        admission = status.get("admission") or {}
        return cls(
            runtime_attached=True,
            stream_shards=int(status.get("stream_shards") or 0),
            stream_bytes=int(status.get("stream_bytes") or 0),
            window_bytes=int(status.get("window_bytes") or 0),
            hits=hits,
            misses=misses,
            maps=int(status.get("maps") or 0),
            unmaps=int(status.get("unmaps") or 0),
            evictions=int(status.get("evictions") or 0),
            failures=int(status.get("failures") or 0),
            peak_mapped_bytes=int(status.get("peak_mapped_bytes") or 0),
            hit_rate=hits / total if total else None,
            working_set_bytes=int(status.get("process_working_set_bytes") or 0),
            private_working_set_bytes=int(status.get("process_private_working_set_bytes") or 0),
            peak_working_set_bytes=int(status.get("process_peak_working_set_bytes") or 0),
            load_latency_s=_optional_float(status.get("load_latency_s")),
            load_mib_per_s=_optional_float(load.get("apparent_mib_per_s")),
            artifact_bytes=int(load.get("artifact_bytes") or 0),
            warmup_state=str(warmup["state"]) if warmup.get("state") else None,
            warmup_seconds=_optional_float(warmup.get("seconds")),
            warmup_bytes=int(warmup.get("bytes_done") or 0),
            warmup_reason=warmup.get("reason") or None,
            admission_state=status.get("admission_state") or None,
            expert_count=admission.get("expert_count"),
            admission_shortfall_bytes=int(admission.get("shortfall_bytes") or 0),
            admission_over_commit_bytes=int(admission.get("over_commit_bytes") or 0),
        )

    def delta(self, previous: "ShardSnapshot | None") -> "ShardSnapshot":
        if previous is None:
            return self
        hits = max(0, self.hits - previous.hits)
        misses = max(0, self.misses - previous.misses)
        total = hits + misses
        return self.model_copy(
            update={
                "hits": hits,
                "misses": misses,
                "maps": max(0, self.maps - previous.maps),
                "unmaps": max(0, self.unmaps - previous.unmaps),
                "evictions": max(0, self.evictions - previous.evictions),
                "failures": max(0, self.failures - previous.failures),
                "hit_rate": hits / total if total else None,
            }
        )


def _optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


class BenchmarkRun(BaseModel):
    model_config = _FROZEN

    prompt_name: str
    repeat: int
    text_sha256: str
    text_chars: int
    finish_reason: FinishReason
    stats: GenerationStats
    sampler: SamplerSummary
    shard: ShardSnapshot | None = None
    decode_tokens_per_second: float | None = None
    kv_cache_bytes: int | None = None
    speculative_acceptance_rate: float | None = None
    cache_state: str | None = None
    cache_probe_mib_per_s: float | None = None
    cache_probe_seconds: float | None = None
    free_ram_gib: float | None = None
    config_label: str | None = None

    @property
    def cache_is_warm(self) -> bool:
        return self.cache_state == str(CacheState.WARM)


class AggregateMetrics(BaseModel):
    model_config = _FROZEN

    runs: int
    decode_tokens_per_second_mean: float | None = None
    decode_tokens_per_second_median: float | None = None
    decode_tokens_per_second_stdev: float | None = None
    prompt_tokens_per_second_mean: float | None = None
    time_to_first_token_s_mean: float | None = None
    total_latency_s_mean: float | None = None
    prompt_tokens_mean: float | None = None
    completion_tokens_mean: float | None = None
    peak_backend_rss_gb_max: float | None = None
    mean_cpu_percent_mean: float | None = None
    peak_cpu_percent_max: float | None = None
    frequency_drop_fraction_mean: float | None = None
    mean_processor_performance_percent: float | None = None
    min_processor_performance_percent: float | None = None
    process_read_bytes_mean: float | None = None
    read_bytes_per_generated_token_mean: float | None = None
    shard_hit_rate_mean: float | None = None
    # More than one state here means the aggregate mixes cold and warm runs and must not
    # be read as a single measurement.
    cache_states: tuple[str, ...] = ()
    probe_mib_per_s_mean: float | None = None
    peak_working_set_gib_max: float | None = None


class BenchmarkReport(BaseModel):
    model_config = _FROZEN

    created_at: str
    model: str
    backend: str
    cpu_threads: int
    context_tokens: int
    output_reserve_tokens: int
    temperature: float
    seed: int
    repeats: int
    warmup_runs: int
    max_tokens: int
    cold_load_latency_s: float | None = None
    prompts: tuple[BenchmarkPrompt, ...]
    runs: tuple[BenchmarkRun, ...]
    aggregates: dict[str, AggregateMetrics]
    overall: AggregateMetrics
    bottleneck: BottleneckAssessment
    hardware: HardwareReport | None = None
    notes: tuple[str, ...] = ()
    # Aggregates per cache state, so a cold run is never compared against a warm one.
    cache_split: dict[str, AggregateMetrics] = Field(default_factory=dict)
    cache_probe: CacheProbeResult | None = None

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "prompt_name",
            "repeat",
            "config_label",
            "cache_state",
            "cache_probe_mib_per_s",
            "cache_probe_seconds",
            "free_ram_gib",
            "finish_reason",
            "decode_tokens_per_second",
            "prompt_tokens_per_second",
            "time_to_first_token_s",
            "total_latency_s",
            "prompt_tokens",
            "completion_tokens",
            "peak_backend_rss_gb",
            "peak_working_set_gib",
            "private_working_set_gib",
            "load_latency_s",
            "load_mib_per_s",
            "warmup_state",
            "warmup_seconds",
            "warmup_bytes",
            "admission_state",
            "admission_shortfall_bytes",
            "admission_over_commit_bytes",
            "expert_count",
            "mean_cpu_percent",
            "peak_cpu_percent",
            "mean_frequency_mhz",
            "min_frequency_mhz",
            "frequency_drop_fraction",
            "frequency_source",
            "mean_processor_performance_percent",
            "min_processor_performance_percent",
            "process_read_bytes",
            "process_write_bytes",
            "read_bytes_per_generated_token",
            "shard_hit_rate",
            "stream_shards",
            "stream_bytes",
            "kv_cache_bytes",
            "speculative_acceptance_rate",
            "text_sha256",
            "text_chars",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for run in self.runs:
                writer.writerow(
                    {
                        "prompt_name": run.prompt_name,
                        "repeat": run.repeat,
                        "config_label": run.config_label,
                        "cache_state": run.cache_state,
                        "cache_probe_mib_per_s": run.cache_probe_mib_per_s,
                        "cache_probe_seconds": run.cache_probe_seconds,
                        "free_ram_gib": run.free_ram_gib,
                        "finish_reason": str(run.finish_reason),
                        "decode_tokens_per_second": run.decode_tokens_per_second,
                        "prompt_tokens_per_second": run.stats.prompt_tokens_per_second,
                        "time_to_first_token_s": run.stats.time_to_first_token_s,
                        "total_latency_s": run.stats.total_latency_s,
                        "prompt_tokens": run.stats.prompt_tokens,
                        "completion_tokens": run.stats.completion_tokens,
                        "peak_backend_rss_gb": run.stats.peak_backend_rss_gb,
                        "peak_working_set_gib": _gib(
                            run.shard.peak_working_set_bytes if run.shard else None
                        ),
                        "private_working_set_gib": _gib(
                            run.shard.private_working_set_bytes if run.shard else None
                        ),
                        "load_latency_s": run.shard.load_latency_s if run.shard else None,
                        "load_mib_per_s": run.shard.load_mib_per_s if run.shard else None,
                        "warmup_state": run.shard.warmup_state if run.shard else None,
                        "warmup_seconds": run.shard.warmup_seconds if run.shard else None,
                        "warmup_bytes": run.shard.warmup_bytes if run.shard else None,
                        "admission_state": run.shard.admission_state if run.shard else None,
                        "admission_shortfall_bytes": (
                            run.shard.admission_shortfall_bytes if run.shard else None
                        ),
                        "admission_over_commit_bytes": (
                            run.shard.admission_over_commit_bytes if run.shard else None
                        ),
                        "expert_count": run.shard.expert_count if run.shard else None,
                        "mean_cpu_percent": run.sampler.mean_cpu_percent,
                        "peak_cpu_percent": run.sampler.peak_cpu_percent,
                        "mean_frequency_mhz": run.sampler.mean_frequency_mhz,
                        "min_frequency_mhz": run.sampler.min_frequency_mhz,
                        "frequency_drop_fraction": run.sampler.frequency_drop_fraction,
                        "frequency_source": run.sampler.frequency_source,
                        "mean_processor_performance_percent": (
                            run.sampler.mean_processor_performance_percent
                        ),
                        "min_processor_performance_percent": (
                            run.sampler.min_processor_performance_percent
                        ),
                        "process_read_bytes": run.sampler.process_read_bytes,
                        "process_write_bytes": run.sampler.process_write_bytes,
                        "read_bytes_per_generated_token": (
                            run.sampler.read_bytes_per_generated_token
                        ),
                        "shard_hit_rate": run.shard.hit_rate if run.shard else None,
                        "stream_shards": run.shard.stream_shards if run.shard else None,
                        "stream_bytes": run.shard.stream_bytes if run.shard else None,
                        "kv_cache_bytes": run.kv_cache_bytes,
                        "speculative_acceptance_rate": run.speculative_acceptance_rate,
                        "text_sha256": run.text_sha256,
                        "text_chars": run.text_chars,
                    }
                )

    def cache_split_lines(self) -> list[str]:
        """Per-cache-state tables, so a cold run is never read against a warm one.

        The host measures 40.7 MiB/s cold against ~4,880 MiB/s cached, which is wider than
        any tuning effect worth looking for, so state is a property of the run rather than
        noise to average away.
        """
        lines: list[str] = []
        probe = self.cache_probe
        if probe is not None:
            lines.append(
                f"- Probe before the first measured run: {probe.state} at "
                f"{_fmt(probe.mib_per_s, 1)} MiB/s, {probe.probe_bytes_mib:.1f} MiB read from "
                f"{probe.files_sampled} of {probe.files_available} sidecars "
                f"(cold threshold {_fmt(probe.threshold_mib_per_s, 0)} MiB/s)"
            )
            if probe.free_ram_gb is not None:
                lines.append(f"- Free RAM at that probe: {_fmt(probe.free_ram_gb, 2)} GiB")
        labelled = [run for run in self.runs if run.cache_state]
        states = sorted({str(run.cache_state) for run in labelled})
        if not labelled:
            lines.append("- No measured run carries a cache label, so state cannot be claimed.")
            return lines
        coverage = describe_states([str(run.cache_state) for run in labelled])
        lines.append(f"- Measured runs labelled: {coverage}")
        if len(states) > 1:
            lines.append(
                "- **Mixed cache states.** The per-prompt table above averages across them; "
                "compare only the per-state blocks below."
            )
        for state in states:
            subset = [run for run in labelled if str(run.cache_state) == state]
            summary = aggregate_runs(subset)
            decode = _mean_stdev(
                summary.decode_tokens_per_second_mean, summary.decode_tokens_per_second_stdev
            )
            lines.extend(
                [
                    "",
                    f"### {state} runs",
                    "",
                    "| Runs | Decode tok/s (mean ± stdev) | Prompt tok/s | TTFT s | "
                    "Latency s | Probe MiB/s | Peak working set GiB |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                    f"| {summary.runs} | {decode} | "
                    f"{_fmt(summary.prompt_tokens_per_second_mean, 1)} | "
                    f"{_fmt(summary.time_to_first_token_s_mean, 2)} | "
                    f"{_fmt(summary.total_latency_s_mean, 1)} | "
                    f"{_fmt(summary.probe_mib_per_s_mean, 1)} | "
                    f"{_fmt(summary.peak_working_set_gib_max, 2)} |",
                ]
            )
            per_prompt = [
                (prompt.name, aggregate_runs([r for r in subset if r.prompt_name == prompt.name]))
                for prompt in self.prompts
                if any(r.prompt_name == prompt.name for r in subset)
            ]
            if len(per_prompt) > 1:
                for name, item in per_prompt:
                    lines.append(
                        f"- {name}: {_fmt(item.decode_tokens_per_second_mean, 3)} decode tok/s, "
                        f"{_fmt(item.prompt_tokens_per_second_mean, 1)} prompt tok/s "
                        f"over {item.runs} run(s)"
                    )
        return lines

    def as_markdown(self) -> str:
        lines = [
            "# LiteResident CPU performance benchmark",
            "",
            f"- Created: {self.created_at}",
            f"- Model: {self.model} via {self.backend}",
            f"- Threads: {self.cpu_threads} | context: {self.context_tokens} tokens "
            f"| output reserve: {self.output_reserve_tokens} tokens",
            f"- Temperature: {self.temperature} | seed: {self.seed}",
            f"- Measured runs per prompt: {self.repeats} (warmup: {self.warmup_runs})",
        ]
        if self.cold_load_latency_s is not None:
            lines.append(f"- Cold load latency: {self.cold_load_latency_s:.2f} s")
        lines.extend(
            [
                "",
                "## Decode throughput by prompt",
                "",
                "| Prompt | Runs | Decode tok/s (mean ± stdev) | Prompt tok/s | "
                "TTFT s | Latency s | Peak RSS GiB | CPU mean % | Hit rate |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for prompt in self.prompts:
            item = self.aggregates.get(prompt.name)
            if item is None:
                continue
            decode = _mean_stdev(
                item.decode_tokens_per_second_mean,
                item.decode_tokens_per_second_stdev,
            )
            lines.append(
                f"| {prompt.name} | {item.runs} | {decode} | "
                f"{_fmt(item.prompt_tokens_per_second_mean, 1)} | "
                f"{_fmt(item.time_to_first_token_s_mean, 2)} | "
                f"{_fmt(item.total_latency_s_mean, 1)} | "
                f"{_fmt(item.peak_backend_rss_gb_max, 2)} | "
                f"{_fmt(item.mean_cpu_percent_mean, 1)} | "
                f"{_pct(item.shard_hit_rate_mean)} |"
            )
        lines.extend(["", "## Cache state", "", *self.cache_split_lines()])
        overall = self.overall
        mixed_cache = len(overall.cache_states) > 1
        decode_summary = _mean_stdev(
            overall.decode_tokens_per_second_mean,
            overall.decode_tokens_per_second_stdev,
        )
        overall_lines = [
            f"- Decode: {decode_summary} tokens/s",
            f"- Prompt processing: {_fmt(overall.prompt_tokens_per_second_mean, 1)} tokens/s",
            f"- TTFT: {_fmt(overall.time_to_first_token_s_mean, 2)} s",
            f"- Peak backend RSS: {_fmt(overall.peak_backend_rss_gb_max, 2)} GiB",
            f"- Mean CPU: {_fmt(overall.mean_cpu_percent_mean, 1)}% "
            f"(peak {_fmt(overall.peak_cpu_percent_max, 1)}%)",
        ]
        if overall.cache_states:
            overall_lines.append(
                f"- Cache states covered: {', '.join(overall.cache_states)}"
                + (" (mixed: not one comparable figure)" if mixed_cache else "")
            )
        if overall.mean_processor_performance_percent is not None:
            overall_lines.append(
                f"- Processor performance: "
                f"{_fmt(overall.mean_processor_performance_percent, 0)}% of nominal "
                f"(min {_fmt(overall.min_processor_performance_percent, 0)}%)"
            )
        overall_lines.extend(
            [
                f"- Observed process reads: {_fmt(overall.process_read_bytes_mean, 0)} bytes "
                f"({_fmt(overall.read_bytes_per_generated_token_mean, 0)} bytes/generated token)",
            ]
        )
        lines.extend(
            [
                "",
                "## Overall" + (" (mixed cache states)" if mixed_cache else ""),
                "",
                *overall_lines,
                "",
                "## Bottleneck",
                "",
                f"- Primary: {self.bottleneck.primary}",
                f"- Confidence: {self.bottleneck.confidence}",
                "- Evidence:",
                *(f"  - {item}" for item in self.bottleneck.evidence),
                "- Recommendations:",
                *(f"  - {item}" for item in self.bottleneck.recommendations),
            ]
        )
        if self.hardware is not None:
            lines.extend(
                [
                    "",
                    "## Hardware",
                    "",
                    self.hardware.as_markdown(),
                ]
            )
        if self.notes:
            lines.extend(["", "## Measurement notes", ""])
            lines.extend(f"- {item}" for item in self.notes)
        return "\n".join(lines) + "\n"

    def write_markdown(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.as_markdown(), encoding="utf-8")


def _mean(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None


def _max(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _min(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _stdev(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.stdev(present) if len(present) >= 2 else None


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _gib(value: float | int | None) -> float | None:
    return None if value is None else value / BYTES_PER_GB


def _mean_stdev(mean: float | None, stdev: float | None) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:.3f} ± {stdev:.3f}" if stdev is not None else f"{mean:.3f}"


def aggregate_runs(runs: Sequence[BenchmarkRun]) -> AggregateMetrics:
    decode = [run.decode_tokens_per_second for run in runs]
    prompt_rate = [run.stats.prompt_tokens_per_second for run in runs]
    ttft = [run.stats.time_to_first_token_s for run in runs]
    latency = [run.stats.total_latency_s for run in runs]
    prompt_tokens = [run.stats.prompt_tokens for run in runs]
    completion_tokens = [run.stats.completion_tokens for run in runs]
    peak_rss = [
        _max([run.stats.peak_backend_rss_gb, run.sampler.peak_backend_rss_gb]) for run in runs
    ]
    cpu_mean = [run.sampler.mean_cpu_percent for run in runs]
    cpu_peak = [run.sampler.peak_cpu_percent for run in runs]
    frequency_drop = [run.sampler.frequency_drop_fraction for run in runs]
    performance = [run.sampler.mean_processor_performance_percent for run in runs]
    performance_min = [run.sampler.min_processor_performance_percent for run in runs]
    read_bytes = [
        float(run.sampler.process_read_bytes)
        if run.sampler.process_read_bytes is not None
        else None
        for run in runs
    ]
    read_per_token = [run.sampler.read_bytes_per_generated_token for run in runs]
    hit_rate = [run.shard.hit_rate for run in runs if run.shard is not None]
    probe_rate = [run.cache_probe_mib_per_s for run in runs]
    peak_working_set = [
        run.shard.peak_working_set_bytes / BYTES_PER_GB
        for run in runs
        if run.shard is not None and run.shard.peak_working_set_bytes
    ]
    present_decode = [value for value in decode if value is not None]
    return AggregateMetrics(
        runs=len(runs),
        decode_tokens_per_second_mean=_mean(decode),
        decode_tokens_per_second_median=(
            statistics.median(present_decode) if present_decode else None
        ),
        decode_tokens_per_second_stdev=_stdev(decode),
        prompt_tokens_per_second_mean=_mean(prompt_rate),
        time_to_first_token_s_mean=_mean(ttft),
        total_latency_s_mean=_mean(latency),
        prompt_tokens_mean=_mean([float(value) for value in prompt_tokens if value is not None]),
        completion_tokens_mean=_mean(
            [float(value) for value in completion_tokens if value is not None]
        ),
        peak_backend_rss_gb_max=_max(peak_rss),
        mean_cpu_percent_mean=_mean(cpu_mean),
        peak_cpu_percent_max=_max(cpu_peak),
        frequency_drop_fraction_mean=_mean(frequency_drop),
        mean_processor_performance_percent=_mean(performance),
        min_processor_performance_percent=_min(performance_min),
        process_read_bytes_mean=_mean(read_bytes),
        read_bytes_per_generated_token_mean=_mean(read_per_token),
        shard_hit_rate_mean=_mean(hit_rate),
        cache_states=tuple(sorted({str(run.cache_state) for run in runs if run.cache_state})),
        probe_mib_per_s_mean=_mean(probe_rate),
        peak_working_set_gib_max=_max(peak_working_set),
    )


def _process_names(settings: Settings) -> tuple[str, ...]:
    names: list[str] = []
    for backend in ("ollama", "llama_cpp", "llama_cpp_sharded"):
        endpoint = getattr(settings.backends, backend)
        names.extend(getattr(endpoint, "process_names", ()) or ())
    return tuple(dict.fromkeys(names))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _model_name(run: BenchmarkRun, default: str) -> str:
    return run.stats.model or default


def _probe_for(
    settings: Settings,
    probe_factory: Callable[[], CacheProbeResult] | None,
    status: dict[str, Any] | None,
) -> Callable[[], CacheProbeResult] | None:
    """Build the per-run cache probe, or ``None`` when it cannot be measured.

    An injected factory always wins so a test can label runs without a disk artifact.
    Otherwise the probe needs the manifest path the live server was built from; a runtime
    that is not attached reports none, and the run stays unlabelled rather than guessed.
    """
    if probe_factory is not None:
        return probe_factory
    configured = settings.performance.cache_probe
    if not configured.enabled:
        return None
    manifest_file = (status or {}).get("manifest_file")
    if not manifest_file:
        return None

    def _probe() -> CacheProbeResult:
        return probe_cache(
            Path(str(manifest_file)),
            samples=configured.samples,
            chunk_mib=configured.chunk_mib,
            threshold_mib_per_s=configured.cold_threshold_mib_per_s,
        )

    return _probe


async def run_benchmark(
    settings: Settings,
    resident: Any,
    *,
    prompts: Sequence[BenchmarkPrompt],
    repeats: int,
    warmup: int,
    max_tokens: int,
    seed: int,
    temperature: float,
    hardware: HardwareReport | None = None,
    sampler_factory: Callable[[tuple[str, ...], int], Any] = ResourceSampler,
    output_dir: Path | None = None,
    probe_factory: Callable[[], CacheProbeResult] | None = None,
    config_label: str | None = None,
) -> BenchmarkReport:
    """Measure ``repeats`` runs per prompt, labelling each with its cache state.

    ``probe_factory`` overrides the built-in sidecar probe; pass a callable returning a
    ``CacheProbeResult`` to test labelling without touching a disk artifact.
    """
    if not prompts:
        raise ValueError("at least one benchmark prompt is required")
    interval_ms = settings.performance.benchmark.sample_interval_ms
    process_names = _process_names(settings)
    shard_status = getattr(resident, "shard_status", None)
    preload = getattr(resident, "preload", None)
    cold_load_latency_s: float | None = None
    first_probe: CacheProbeResult | None = None
    try:
        if preload is not None:
            await preload()
        baseline_status = await shard_status() if shard_status is not None else None
        previous_shard = ShardSnapshot.from_status(baseline_status)
        probe = _probe_for(settings, probe_factory, baseline_status)
        runs: list[BenchmarkRun] = []
        for prompt in prompts:
            prompt_limit = prompt.max_tokens or max_tokens
            for index in range(warmup + repeats):
                before = await shard_status() if shard_status is not None else None
                before_snapshot = ShardSnapshot.from_status(before)
                probe_result = await asyncio.to_thread(probe) if probe is not None else None
                sampler = sampler_factory(process_names, interval_ms)
                async with sampler:
                    result = await resident.generate(
                        prompt.prompt,
                        max_tokens=prompt_limit,
                        temperature=temperature,
                        seed=seed,
                    )
                after = await shard_status() if shard_status is not None else None
                after_snapshot = ShardSnapshot.from_status(after)
                summary = sampler.summary(result.stats.completion_tokens)
                if index < warmup:
                    if cold_load_latency_s is None:
                        cold_load_latency_s = result.stats.load_latency_s
                    previous_shard = after_snapshot
                    continue
                shard_delta = (
                    after_snapshot.delta(before_snapshot or previous_shard)
                    if after_snapshot is not None
                    else None
                )
                previous_shard = after_snapshot
                stats = result.stats.model_copy(
                    update={
                        "peak_backend_rss_gb": _max(
                            [result.stats.peak_backend_rss_gb, summary.peak_backend_rss_gb]
                        ),
                        "peak_cpu_percent": _max(
                            [result.stats.peak_cpu_percent, summary.peak_cpu_percent]
                        ),
                    }
                )
                decode = (
                    stats.backend_tokens_per_second
                    if stats.backend_tokens_per_second is not None
                    else stats.tokens_per_second
                )
                if first_probe is None:
                    first_probe = probe_result
                runs.append(
                    BenchmarkRun(
                        prompt_name=prompt.name,
                        repeat=index - warmup,
                        text_sha256=_sha256(result.text),
                        text_chars=len(result.text),
                        finish_reason=result.finish_reason,
                        stats=stats,
                        sampler=summary,
                        shard=shard_delta,
                        decode_tokens_per_second=decode,
                        kv_cache_bytes=None,
                        speculative_acceptance_rate=None,
                        cache_state=(str(probe_result.state) if probe_result else None),
                        cache_probe_mib_per_s=(
                            probe_result.mib_per_s if probe_result else None
                        ),
                        cache_probe_seconds=(probe_result.seconds if probe_result else None),
                        free_ram_gib=(probe_result.free_ram_gb if probe_result else None),
                        config_label=config_label,
                    )
                )
    finally:
        close = getattr(resident, "close", None)
        if close is not None:
            await close()

    aggregates = {
        prompt.name: aggregate_runs([run for run in runs if run.prompt_name == prompt.name])
        for prompt in prompts
    }
    cache_split = {
        state: aggregate_runs([run for run in runs if str(run.cache_state) == state])
        for state in sorted({str(run.cache_state) for run in runs if run.cache_state})
    }
    overall = aggregate_runs(runs)
    context = settings.performance.context
    shard_identity = next(
        (
            run.shard
            for run in reversed(runs)
            if run.shard is not None and run.shard.stream_bytes > 0
        ),
        None,
    )
    bottleneck = assess_bottleneck(
        BottleneckInputs(
            context_tokens=context.context_tokens,
            output_reserve_tokens=context.output_reserve_tokens,
            prompt_tokens=int(overall.prompt_tokens_mean or 0),
            generated_tokens=int(overall.completion_tokens_mean or 0),
            prompt_tokens_per_second=overall.prompt_tokens_per_second_mean,
            decode_tokens_per_second=overall.decode_tokens_per_second_mean,
            time_to_first_token_s=overall.time_to_first_token_s_mean,
            cpu_utilization_percent=overall.mean_cpu_percent_mean,
            peak_cpu_utilization_percent=overall.peak_cpu_percent_max,
            frequency_drop_fraction=overall.frequency_drop_fraction_mean,
            mean_processor_performance_percent=(
                overall.mean_processor_performance_percent
            ),
            min_processor_performance_percent=overall.min_processor_performance_percent,
            thermal_sensor_available=any(
                run.sampler.thermal_sensor_available for run in runs
            ),
            read_bytes_per_generated_token=(
                overall.read_bytes_per_generated_token_mean
            ),
            shard_hit_rate=overall.shard_hit_rate_mean,
            shard_window_bytes=(
                shard_identity.window_bytes if shard_identity is not None else None
            ),
            stream_bytes=shard_identity.stream_bytes if shard_identity is not None else None,
            speculative_enabled=settings.speculative_decoding.enabled,
            speculative_acceptance_rate=None,
        )
    )
    first_model = _model_name(runs[0], settings.resident_model.model_name) if runs else (
        settings.resident_model.model_name
    )
    first_backend = runs[0].stats.backend if runs else settings.resident_model.backend
    notes = [
        "Decode tokens/s uses the backend's own decode timing when it is reported.",
        "Prompt-processing tokens/s is separate from decode; a high ratio points at "
        "weight-read bandwidth during autoregressive decode, not at slow prompt prefill.",
        "KV-cache bytes and speculative acceptance are not reported by this runtime and are "
        "left unset rather than estimated.",
        "Shard hit rate comes from native mapping counters (hits / (hits + misses)); native "
        "prefetch accuracy has no counter and is left unset.",
        "Process read/write bytes are OS counters for the backend process tree, not whole-device "
        "SSD throughput.",
        "CPU temperature is not exposed on Windows through psutil; throttling is inferred only "
        "from frequency loss.",
        "A RAM disk, an enlarged page file, or a virtual GPU does not add RAM bandwidth or "
        "GPU-class compute.",
    ]
    labelled_states = sorted({str(run.cache_state) for run in runs if run.cache_state})
    if len(labelled_states) > 1:
        notes.append(
            "Measured runs span "
            + ", ".join(labelled_states)
            + " cache states; the Overall block averages across them. Read the cache-state "
            "split before comparing any two configurations.",
        )
    elif labelled_states:
        notes.append(f"Every measured run was labelled {labelled_states[0]}.")
    else:
        notes.append(
            "No cache-state probe ran, so these numbers cannot be attributed to a cold or a "
            "warm page cache.",
        )
    report = BenchmarkReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=first_model,
        backend=first_backend,
        cpu_threads=settings.hardware.cpu_threads,
        context_tokens=context.context_tokens,
        output_reserve_tokens=context.output_reserve_tokens,
        temperature=temperature,
        seed=seed,
        repeats=repeats,
        warmup_runs=warmup,
        max_tokens=max_tokens,
        cold_load_latency_s=cold_load_latency_s,
        prompts=tuple(prompts),
        runs=tuple(runs),
        aggregates=aggregates,
        overall=overall,
        bottleneck=bottleneck,
        hardware=hardware,
        notes=tuple(notes),
        cache_split=cache_split,
        cache_probe=first_probe,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        report.write_csv(output_dir / "runs.csv")
        report.write_markdown(output_dir / "report.md")
        (output_dir / "report.json").write_text(report.to_json() + "\n", encoding="utf-8")
        outputs = {
            prompt.name: [
                {
                    "repeat": run.repeat,
                    "sha256": run.text_sha256,
                    "chars": run.text_chars,
                    "cache_state": run.cache_state,
                    "config_label": run.config_label,
                }
                for run in runs
                if run.prompt_name == prompt.name
            ]
            for prompt in prompts
        }
        (output_dir / "outputs.json").write_text(
            json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report