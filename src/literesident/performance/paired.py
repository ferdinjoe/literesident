# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Alternating A/B benchmarking for tuning that is scoped to the server process.

LiteResident reads a profile's tuning off the live server's command line and restarts the
process when it differs (``ShardedLlamaCppBackend.needs_restart``), so a config switch costs
a reload. An ordered sweep (AAAAA then BBBBB) therefore measures the reload and the page-cache
warm-up as if they were the flag: on this host the same arguments measured 74.49 and 153.05
prompt tokens/s at the two ends of one ordered sweep (docs/model_sharding.md, "CPU tuning
sweep - 2026-12-07"). This runner interleaves instead - A,B in one round, B,A in the next -
so elapsed-time drift lands on both configs in equal measure and in matching positions.

Overrides are applied to the in-memory registry only. ``config/models.yaml`` is never
written, and the original spec is restored when the run finishes or fails.
"""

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
from literesident.models.base import FinishReason, GenerationResult
from literesident.models.registry import ModelRegistry, ModelSpec
from literesident.performance.benchmark import (
    AggregateMetrics,
    BenchmarkPrompt,
    BenchmarkRun,
    ShardSnapshot,
    aggregate_runs,
)
from literesident.performance.cache_probe import CacheProbeResult, probe_cache
from literesident.performance.sampler import ResourceSampler

_FROZEN = ConfigDict(extra="forbid", frozen=True)


class PairedConfig(BaseModel):
    model_config = _FROZEN

    label: str = Field(min_length=1)
    overrides: dict[str, Any] = Field(default_factory=dict)


class PairedSlot(BaseModel):
    """One planned generation: a config, a prompt, and the round it belongs to."""

    model_config = _FROZEN

    label: str
    prompt_name: str
    round_index: int
    position: int
    warmup: bool


def plan_paired_runs(
    configs: Sequence[PairedConfig],
    prompts: Sequence[BenchmarkPrompt],
    *,
    rounds: int,
    warmup: int,
) -> tuple[PairedSlot, ...]:
    """Interleave configs across rounds: A,B in even rounds, B,A in odd ones.

    Every config runs every prompt once per round, so each (prompt, round) is a matched pair
    and each config occupies each position in a round an equal number of times.
    """
    if len(configs) < 2:
        raise ValueError("paired benchmarking needs at least two configs")
    if rounds < 1:
        raise ValueError("paired benchmarking needs at least one measured round")
    if not prompts:
        raise ValueError("at least one benchmark prompt is required")
    plan: list[PairedSlot] = []
    for round_index in range(warmup + rounds):
        ordered = list(configs) if round_index % 2 == 0 else list(reversed(configs))
        for position, config in enumerate(ordered):
            for prompt in prompts:
                plan.append(
                    PairedSlot(
                        label=config.label,
                        prompt_name=prompt.name,
                        round_index=round_index,
                        position=position,
                        warmup=round_index < warmup,
                    )
                )
    return tuple(plan)


def override_spec(spec: ModelSpec, overrides: dict[str, Any]) -> ModelSpec:
    """Return a copy of ``spec`` with ``overrides`` applied and revalidated.

    Validation matters because the usual ``model_copy`` path skips it: an unknown field or a
    zero thread count would otherwise reach a spawn command line.
    """
    merged = spec.model_dump(mode="python")
    merged.update(overrides)
    merged["name"] = spec.name
    return ModelSpec.model_validate(merged)


def _round(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _extract_working_set(run: BenchmarkRun) -> float | None:
    if run.shard is None or not run.shard.peak_working_set_bytes:
        return None
    return run.shard.peak_working_set_bytes / BYTES_PER_GB


def _extract_peak_rss(run: BenchmarkRun) -> float | None:
    """The process-tree peak the sampler and the runtime each reported, whichever is larger.

    A foreign engine has no shard window to report, so RSS is the only RAM figure that exists for
    it; a native run reports both, and the two are independent samples of the same quantity.
    """
    values = [
        value
        for value in (run.stats.peak_backend_rss_gb, run.sampler.peak_backend_rss_gb)
        if value is not None
    ]
    return max(values) if values else None


def _extract_decode(run: BenchmarkRun) -> float | None:
    return run.decode_tokens_per_second


def _extract_prompt_rate(run: BenchmarkRun) -> float | None:
    return run.stats.prompt_tokens_per_second


def _extract_ttft(run: BenchmarkRun) -> float | None:
    return run.stats.time_to_first_token_s


def _extract_latency(run: BenchmarkRun) -> float | None:
    return run.stats.total_latency_s


# name -> (extractor, higher_is_better)
PAIRED_METRICS: dict[str, tuple[Callable[[BenchmarkRun], float | None], bool]] = {
    "decode_tokens_per_second": (_extract_decode, True),
    "prompt_tokens_per_second": (_extract_prompt_rate, True),
    "time_to_first_token_s": (_extract_ttft, False),
    "total_latency_s": (_extract_latency, False),
    "peak_working_set_gib": (_extract_working_set, False),
    "peak_backend_rss_gib": (_extract_peak_rss, False),
}


class PairedPair(BaseModel):
    model_config = _FROZEN

    prompt_name: str
    round_index: int
    cache_state: str | None = None
    values: dict[str, float] = Field(default_factory=dict)
    delta: float = 0.0


class PairedDifference(BaseModel):
    """Matched-pair result for one metric. ``delta`` is always reference minus comparison."""

    model_config = _FROZEN

    metric: str
    reference: str
    comparison: str
    higher_is_better: bool = True
    pairs: int = 0
    deltas: tuple[float, ...] = ()
    rows: tuple[PairedPair, ...] = ()
    mean_delta: float | None = None
    median_delta: float | None = None
    stdev_delta: float | None = None
    spread: float | None = None
    # A "win" is counted in the metric's own direction: for time_to_first_token_s the smaller
    # number wins, so these tallies always agree with ``better``.
    reference_wins: int = 0
    comparison_wins: int = 0
    ties: int = 0
    # Every pair leaned the same way in the metric's own direction: the ordering held in each
    # round, which is the only claim this harness can make from a handful of pairs. An all-tie
    # set is not "consistent", it is no evidence either way.
    consistent: bool = False
    better: str | None = None
    skipped: int = 0
    skip_reasons: tuple[str, ...] = ()

    def direction(self) -> str:
        if not self.pairs or self.mean_delta is None:
            return "no comparable pairs"
        if self.better is None:
            return f"{self.reference} and {self.comparison} tied"
        lead = "ahead" if self.consistent else "ahead on the mean but not in every round"
        return f"{self.better} {lead}"


def paired_difference(
    runs: Sequence[BenchmarkRun],
    *,
    labels: Sequence[str],
    metric: str,
    extract: Callable[[BenchmarkRun], float | None],
    higher_is_better: bool = True,
) -> PairedDifference:
    """Difference two configs over matched (prompt, round) pairs of the same cache state.

    A pair whose runs were labelled with different cache states is dropped rather than kept:
    the cache span on this host is wider than the effects being measured, so such a pair says
    nothing about the config.
    """
    reference, comparison = labels[0], labels[1]
    by_round: dict[tuple[str, int], dict[str, dict[str, BenchmarkRun]]] = {}
    skipped = 0
    reasons: set[str] = set()
    for run in runs:
        if run.config_label not in (reference, comparison):
            continue
        if extract(run) is None:
            skipped += 1
            reasons.add(f"a {run.config_label} run reported no {metric}")
            continue
        state = str(run.cache_state or "unlabelled")
        by_round.setdefault((run.prompt_name, run.repeat), {}).setdefault(
            run.config_label, {}
        )[state] = run
    rows: list[PairedPair] = []
    for (prompt_name, round_index), per_label in sorted(by_round.items()):
        picked = {
            reference: per_label.get(reference, {}),
            comparison: per_label.get(comparison, {}),
        }
        shared = sorted(set(picked[reference]) & set(picked[comparison]))
        for state in shared:
            left = extract(picked[reference][state])
            right = extract(picked[comparison][state])
            rows.append(
                PairedPair(
                    prompt_name=prompt_name,
                    round_index=round_index,
                    cache_state=None if state == "unlabelled" else state,
                    values={reference: left, comparison: right},
                    delta=left - right,
                )
            )
        for label, other in ((reference, comparison), (comparison, reference)):
            for state in sorted(set(picked[label]) - set(picked[other])):
                skipped += 1
                if picked[other]:
                    reasons.add(
                        f"{prompt_name} round {round_index} has no {other} run "
                        f"in the {state} cache state"
                    )
                else:
                    reasons.add(f"{prompt_name} round {round_index} has no {other} run")
    deltas = tuple(row.delta for row in rows)
    mean = statistics.mean(deltas) if deltas else None
    # A win is counted in the metric's own direction, so the pair tally and ``better`` name the
    # same config even for latency metrics where the smaller number is the wanted one.
    advantages = tuple(value if higher_is_better else -value for value in deltas)
    signs = {1 if value > 0 else -1 if value < 0 else 0 for value in advantages}
    better: str | None = None
    if mean is not None and mean != 0:
        ahead = reference if mean > 0 else comparison
        worse = comparison if mean > 0 else reference
        better = ahead if higher_is_better else worse
    return PairedDifference(
        metric=metric,
        reference=reference,
        comparison=comparison,
        higher_is_better=higher_is_better,
        pairs=len(rows),
        deltas=tuple(_round(value) or 0.0 for value in deltas),
        rows=tuple(rows),
        mean_delta=_round(mean),
        median_delta=_round(statistics.median(deltas)) if deltas else None,
        stdev_delta=_round(statistics.stdev(deltas)) if len(deltas) >= 2 else None,
        spread=_round(max(deltas) - min(deltas)) if deltas else None,
        reference_wins=sum(1 for value in advantages if value > 0),
        comparison_wins=sum(1 for value in advantages if value < 0),
        ties=sum(1 for value in advantages if value == 0),
        consistent=bool(advantages) and len(signs) == 1 and 0 not in signs,
        better=better,
        skipped=skipped,
        skip_reasons=tuple(sorted(reasons)),
    )


def summarize_paired(
    runs: Sequence[BenchmarkRun], *, labels: Sequence[str]
) -> tuple[PairedDifference, ...]:
    """Run every built-in metric through :func:`paired_difference`."""
    results: list[PairedDifference] = []
    for name, (extract, higher_is_better) in PAIRED_METRICS.items():
        summary = paired_difference(
            runs,
            labels=labels,
            metric=name,
            extract=extract,
            higher_is_better=higher_is_better,
        )
        if summary.pairs or summary.skipped:
            results.append(summary)
    return tuple(results)


class PairedReport(BaseModel):
    model_config = _FROZEN

    created_at: str
    model: str
    backend: str
    configs: tuple[PairedConfig, ...]
    prompts: tuple[BenchmarkPrompt, ...]
    rounds: int
    warmup_runs: int
    max_tokens: int
    seed: int
    temperature: float
    runs: tuple[BenchmarkRun, ...]
    per_config: dict[str, AggregateMetrics]
    differences: tuple[PairedDifference, ...]
    cache_probe: CacheProbeResult | None = None
    notes: tuple[str, ...] = ()

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)

    def write_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "config_label",
            "run_backend",
            "run_model",
            "prompt_name",
            "round",
            "cache_state",
            "cache_probe_mib_per_s",
            "free_ram_gib",
            "decode_tokens_per_second",
            "prompt_tokens_per_second",
            "time_to_first_token_s",
            "total_latency_s",
            "prompt_tokens",
            "completion_tokens",
            "peak_working_set_gib",
            "load_mib_per_s",
            "warmup_state",
            "warmup_seconds",
            "warmup_bytes",
            "admission_state",
            "shard_hit_rate",
            "mean_cpu_percent",
            "text_sha256",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for run in self.runs:
                writer.writerow(
                    {
                        "config_label": run.config_label,
                        "run_backend": run.stats.backend,
                        "run_model": run.stats.model,
                        "prompt_name": run.prompt_name,
                        "round": run.repeat,
                        "cache_state": run.cache_state,
                        "cache_probe_mib_per_s": run.cache_probe_mib_per_s,
                        "free_ram_gib": run.free_ram_gib,
                        "decode_tokens_per_second": run.decode_tokens_per_second,
                        "prompt_tokens_per_second": run.stats.prompt_tokens_per_second,
                        "time_to_first_token_s": run.stats.time_to_first_token_s,
                        "total_latency_s": run.stats.total_latency_s,
                        "prompt_tokens": run.stats.prompt_tokens,
                        "completion_tokens": run.stats.completion_tokens,
                        "peak_working_set_gib": _round(
                            _extract_working_set(run), digits=3
                        ),
                        "load_mib_per_s": run.shard.load_mib_per_s if run.shard else None,
                        "warmup_state": run.shard.warmup_state if run.shard else None,
                        "warmup_seconds": run.shard.warmup_seconds if run.shard else None,
                        "warmup_bytes": run.shard.warmup_bytes if run.shard else None,
                        "admission_state": run.shard.admission_state if run.shard else None,
                        "shard_hit_rate": run.shard.hit_rate if run.shard else None,
                        "mean_cpu_percent": run.sampler.mean_cpu_percent,
                        "text_sha256": run.text_sha256,
                    }
                )

    def write_differences_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "metric",
            "reference",
            "comparison",
            "higher_is_better",
            "pairs",
            "skipped",
            "mean_delta",
            "median_delta",
            "stdev_delta",
            "spread",
            "reference_wins",
            "comparison_wins",
            "ties",
            "consistent",
            "better",
        ]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for item in self.differences:
                writer.writerow(
                    item.model_dump(
                        mode="json",
                        exclude={"rows", "deltas", "skip_reasons"},
                    )
                )

    def as_markdown(self) -> str:
        lines = [
            "# LiteResident paired A/B benchmark",
            "",
            f"- Created: {self.created_at}",
            f"- Model: {self.model} via {self.backend}",
            f"- Configs: {' | '.join(_describe_config(item) for item in self.configs)}",
            f"- Rounds: {self.rounds} measured, {self.warmup_runs} discarded warm-up; "
            "alternating order each round",
            f"- Temperature: {self.temperature} | seed: {self.seed} | max tokens: "
            f"{self.max_tokens}",
            f"- Measured generations: {len(self.runs)}",
        ]
        if self.cache_probe is not None:
            lines.append(
                f"- Cache probe before the first measured run: {self.cache_probe.state} at "
                f"{_fmt(self.cache_probe.mib_per_s, 1)} MiB/s"
            )
        lines.extend(["", "## Matched-pair differences", ""])
        if not self.differences:
            lines.append("- No comparable pairs were measured.")
        else:
            # A cross-engine run compares every unordered pair, so each row names its own two
            # labels; a two-config A/B has one pair and keeps the compact header.
            many_pairs = len({(item.reference, item.comparison) for item in self.differences}) > 1
            header_pair = (
                "per row" if many_pairs else f"{self.configs[0].label}/{self.configs[1].label}"
            )
            lines.extend(
                [
                    "| Metric | Pairs | Mean delta | Median | Stdev | Spread | Better "
                    f"in pairs ({header_pair}) "
                    "| Consistent | Ahead |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for item in self.differences:
                wins = f"{item.reference_wins}/{item.comparison_wins}"
                if many_pairs:
                    wins = f"{item.reference} vs {item.comparison}: {wins}"
                lines.append(
                    f"| {item.metric} | {item.pairs} | {_fmt(item.mean_delta, 3)} | "
                    f"{_fmt(item.median_delta, 3)} | {_fmt(item.stdev_delta, 3)} | "
                    f"{_fmt(item.spread, 3)} | {wins} | "
                    f"{'yes' if item.consistent else 'no'} | {item.better or 'tie'} |"
                )
            lines.append("")
            lines.append(
                "- Delta sign is each row's `reference` minus its `comparison`, which the "
                "`Better in pairs` column names; a pair whose two runs carried different cache "
                "labels is dropped, not averaged."
            )
            lines.append(
                "- `Better in pairs` counts each metric in its own direction, so a latency "
                "metric credits the smaller number; `Consistent` is yes only when every "
                "comparable pair leaned the same way."
            )
            for item in self.differences:
                if item.pairs:
                    lines.append(f"- {item.metric}: {item.direction()}.")
        lines.extend(["", "## Per-config means", ""])
        for config in self.configs:
            item = self.per_config.get(config.label)
            if item is None:
                continue
            lines.append(
                f"- {config.label}: decode {_fmt(item.decode_tokens_per_second_mean, 3)} "
                f"± {_fmt(item.decode_tokens_per_second_stdev, 3)} tok/s, "
                f"prefill {_fmt(item.prompt_tokens_per_second_mean, 1)} tok/s, "
                f"TTFT {_fmt(item.time_to_first_token_s_mean, 2)} s, "
                f"peak RSS {_fmt(item.peak_backend_rss_gb_max, 2)} GiB, "
                f"runs {item.runs}, states {', '.join(item.cache_states) or 'unlabelled'}"
            )
        lines.extend(["", "## Per-round pairs", ""])
        decode_rows = next(
            (item for item in self.differences if item.metric == "decode_tokens_per_second"),
            None,
        )
        if decode_rows is None:
            lines.append("- No comparable decode pairs were measured.")
        else:
            for row in decode_rows.rows:
                shown = ", ".join(
                    f"{label}={value:.3f}" for label, value in row.values.items()
                )
                lines.append(
                    f"- {row.prompt_name} round {row.round_index}: {shown} "
                    f"(delta {row.delta:+.3f}, {row.cache_state or 'unlabelled'})"
                )
        if self.notes:
            lines.extend(["", "## Measurement notes", ""])
            lines.extend(f"- {note}" for note in self.notes)
        return "\n".join(lines) + "\n"

    def write(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.write_csv(output_dir / "paired.csv")
        self.write_differences_csv(output_dir / "paired_differences.csv")
        (output_dir / "paired.md").write_text(self.as_markdown(), encoding="utf-8")
        (output_dir / "paired.json").write_text(self.to_json() + "\n", encoding="utf-8")


def _fmt(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _describe_config(config: PairedConfig) -> str:
    if not config.overrides:
        return f"{config.label} (profile default)"
    parts = ", ".join(f"{key}={value}" for key, value in sorted(config.overrides.items()))
    return f"{config.label} ({parts})"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def run_paired_benchmark(
    settings: Settings,
    resident: Any,
    registry: ModelRegistry,
    *,
    model_name: str,
    configs: Sequence[PairedConfig],
    prompts: Sequence[BenchmarkPrompt],
    rounds: int,
    warmup: int = 1,
    max_tokens: int,
    seed: int,
    temperature: float,
    sampler_factory: Callable[[tuple[str, ...], int], Any] = ResourceSampler,
    probe_factory: Callable[[], CacheProbeResult] | None = None,
    output_dir: Path | None = None,
) -> PairedReport:
    """Measure interleaved A/B rounds by overriding the profile spec in memory."""
    if len(configs) < 2:
        raise ValueError("paired benchmarking needs at least two configs")
    spec = registry.get(model_name)
    if spec is None:
        raise ValueError(f"model {model_name!r} is not present in the model registry")
    labels = [config.label for config in configs]
    if len(set(labels)) != len(labels):
        raise ValueError("paired config labels must be unique")
    configured = settings.performance.cache_probe
    interval_ms = settings.performance.benchmark.sample_interval_ms
    process_names = tuple(
        dict.fromkeys(
            name
            for backend in ("ollama", "llama_cpp", "llama_cpp_sharded")
            for name in (getattr(getattr(settings.backends, backend), "process_names", ()) or ())
        )
    )
    plan = plan_paired_runs(configs, prompts, rounds=rounds, warmup=warmup)
    by_label = {config.label: config for config in configs}
    runs: list[BenchmarkRun] = []
    first_probe: CacheProbeResult | None = None
    previous: dict[str, ShardSnapshot | None] = {}
    shard_status = getattr(resident, "shard_status", None)
    manifest_file: Path | None = None
    try:
        for slot in plan:
            registry.set_spec(model_name, override_spec(spec, by_label[slot.label].overrides))
            before = await shard_status() if shard_status is not None else None
            before_snapshot = ShardSnapshot.from_status(before)
            if manifest_file is None and before:
                recorded = before.get("manifest_file")
                manifest_file = Path(str(recorded)) if recorded else None
            probe: CacheProbeResult | None = None
            if probe_factory is not None:
                probe = probe_factory()
            elif configured.enabled and manifest_file is not None:
                probe = probe_cache(
                    manifest_file,
                    samples=configured.samples,
                    chunk_mib=configured.chunk_mib,
                    threshold_mib_per_s=configured.cold_threshold_mib_per_s,
                )
            prompt = next(item for item in prompts if item.name == slot.prompt_name)
            sampler = sampler_factory(process_names, interval_ms)
            async with sampler:
                result: GenerationResult = await resident.generate(
                    prompt.prompt,
                    max_tokens=prompt.max_tokens or max_tokens,
                    temperature=temperature,
                    seed=seed,
                )
            after = await shard_status() if shard_status is not None else None
            after_snapshot = ShardSnapshot.from_status(after)
            summary = sampler.summary(result.stats.completion_tokens)
            if slot.warmup:
                previous[slot.label] = after_snapshot
                continue
            if first_probe is None:
                first_probe = probe
            delta = (
                after_snapshot.delta(before_snapshot or previous.get(slot.label))
                if after_snapshot is not None
                else None
            )
            previous[slot.label] = after_snapshot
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
                    text_sha256=_sha256(result.text),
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
        registry.set_spec(model_name, spec)
        close = getattr(resident, "close", None)
        if close is not None:
            await close()

    per_config = {
        config.label: aggregate_runs([run for run in runs if run.config_label == config.label])
        for config in configs
    }
    notes = [
        "Configs were applied to the in-memory registry only; config/models.yaml is "
        "unchanged and the profile spec is restored afterwards.",
        "Each config switch restarts the native server, so the discarded warm-up round exists "
        "to absorb that reload and any page-cache warming.",
        "Order alternates per round, so a monotone drift in clock state or cache warmth "
        "cannot favour one config.",
        "Pairs whose two runs carried different cache labels are dropped; the cache span on "
        "this host (40.7 vs ~4,880 MiB/s) is wider than the effects measured here.",
    ]
    if not first_probe:
        notes.append("No cache probe ran, so these runs are unlabelled rather than assumed warm.")
    report = PairedReport(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        model=spec.name,
        backend=str(settings.resident_model.backend),
        configs=tuple(configs),
        prompts=tuple(prompts),
        rounds=rounds,
        warmup_runs=warmup,
        max_tokens=max_tokens,
        seed=seed,
        temperature=temperature,
        runs=tuple(runs),
        per_config=per_config,
        differences=summarize_paired(runs, labels=labels),
        cache_probe=first_probe,
        notes=tuple(notes),
    )
    if output_dir is not None:
        report.write(output_dir)
    return report


def _max_optional(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    return max(values) if values else None
