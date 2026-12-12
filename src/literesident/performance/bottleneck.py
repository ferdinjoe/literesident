# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Evidence-based bottleneck classification for CPU-only decoding."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class BottleneckKind(StrEnum):
    CONTEXT_KV = "context_kv"
    MEMORY_BANDWIDTH = "memory_bandwidth"
    SHARD_WINDOW_THRASH = "shard_window_thrash"
    CPU_COMPUTE = "cpu_compute"
    SSD_SHARD_IO = "ssd_shard_io"
    SPECULATIVE_OVERHEAD = "speculative_overhead"
    THERMAL_THROTTLING = "thermal_throttling"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class BottleneckInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    context_tokens: int = Field(gt=0)
    output_reserve_tokens: int = Field(gt=0)
    prompt_tokens: int = Field(ge=0)
    generated_tokens: int = Field(ge=0)
    prompt_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    time_to_first_token_s: float | None = None
    cpu_utilization_percent: float | None = None
    peak_cpu_utilization_percent: float | None = None
    frequency_drop_fraction: float | None = None
    mean_processor_performance_percent: float | None = None
    min_processor_performance_percent: float | None = None
    thermal_sensor_available: bool = False
    read_bytes_per_generated_token: float | None = None
    shard_hit_rate: float | None = None
    shard_window_bytes: int | None = Field(None, ge=0)
    stream_bytes: int | None = Field(None, ge=0)
    speculative_enabled: bool = False
    speculative_acceptance_rate: float | None = None


class BottleneckAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    primary: BottleneckKind
    confidence: str
    evidence: tuple[str, ...]
    recommendations: tuple[str, ...]


def assess_bottleneck(values: BottleneckInputs) -> BottleneckAssessment:
    prompt_budget = values.context_tokens - values.output_reserve_tokens
    context_pressure = values.prompt_tokens / prompt_budget if prompt_budget else 0.0
    cpu = values.cpu_utilization_percent
    decode = values.decode_tokens_per_second
    prompt_rate = values.prompt_tokens_per_second
    intensity_ratio = (
        prompt_rate / decode if prompt_rate is not None and decode not in (None, 0) else None
    )
    read_per_token = values.read_bytes_per_generated_token
    evidence: list[str] = [
        f"prompt={values.prompt_tokens} tokens of a {prompt_budget}-token prompt budget "
        f"({context_pressure:.1%})",
    ]
    if decode is not None:
        evidence.append(f"decode={decode:.3f} tokens/s")
    if prompt_rate is not None:
        evidence.append(f"prompt processing={prompt_rate:.1f} tokens/s")
    if values.time_to_first_token_s is not None:
        evidence.append(f"TTFT={values.time_to_first_token_s:.2f} s")
    if intensity_ratio is not None:
        evidence.append(
            f"prompt/decode throughput ratio={intensity_ratio:.2f} "
            "(higher values favour a memory-bandwidth explanation for autoregressive decode)"
        )
    if cpu is not None:
        evidence.append(f"mean CPU utilization={cpu:.1f}%")
    if values.frequency_drop_fraction is not None:
        evidence.append(f"frequency drop={values.frequency_drop_fraction:.1%}")
    if values.mean_processor_performance_percent is not None:
        minimum = values.min_processor_performance_percent
        suffix = f" (min {minimum:.0f}%)" if minimum is not None else ""
        evidence.append(
            f"processor performance={values.mean_processor_performance_percent:.0f}% "
            f"of nominal clock{suffix}"
        )
    if read_per_token is not None:
        evidence.append(f"observed process read={read_per_token / 2**20:.2f} MiB/generated token")
    if values.shard_hit_rate is not None:
        evidence.append(f"shard hit rate={values.shard_hit_rate:.1%}")
    else:
        evidence.append("shard hit rate unavailable for this run")
    if values.shard_window_bytes and values.stream_bytes:
        relation = (
            "does not cover"
            if values.shard_window_bytes < values.stream_bytes
            else "covers"
        )
        evidence.append(
            f"mmap window={values.shard_window_bytes / 2**20:.0f} MiB {relation} "
            f"{values.stream_bytes / 2**20:.0f} MiB of streamed shards"
        )
    if not values.thermal_sensor_available:
        evidence.append("no CPU thermal sensor was exposed; throttle findings can only be inferred")

    if (
        values.frequency_drop_fraction is not None
        and values.frequency_drop_fraction >= 0.15
        and (cpu is None or cpu >= 50)
    ):
        return BottleneckAssessment(
            primary=BottleneckKind.THERMAL_THROTTLING,
            confidence="medium" if values.thermal_sensor_available else "low",
            evidence=tuple(evidence),
            recommendations=(
                "Lower the generation thread count and re-run this benchmark before "
                "changing model files.",
                "Record package temperature with a supported sensor before treating this "
                "as confirmed throttling.",
            ),
        )

    if read_per_token is not None and read_per_token >= 64 * 2**20 and (
        decode is None or decode < 5
    ):
        return BottleneckAssessment(
            primary=BottleneckKind.SSD_SHARD_IO,
            confidence="medium",
            evidence=tuple(evidence),
            recommendations=(
                "Test a larger bounded shard window and grouped layers, keeping every "
                "shard inside RAM.",
                "Verify that artifacts reside on the NVMe device rather than a slower "
                "external SSD.",
            ),
        )

    if (
        values.shard_window_bytes is not None
        and values.stream_bytes is not None
        and 0 < values.shard_window_bytes < values.stream_bytes
        and (decode is None or decode < 5)
    ):
        return BottleneckAssessment(
            primary=BottleneckKind.SHARD_WINDOW_THRASH,
            confidence="high" if decode is not None and decode < 5 else "low",
            evidence=tuple(evidence),
            recommendations=(
                "Raise shard_window_mib until the window holds stream_bytes, within "
                "hardware.model_budget_gb and the min_free_after_load_gb guardrail.",
                "Re-run this benchmark and confirm the shard hit rate and peak working "
                "set before changing model files or adding shards.",
            ),
        )

    if values.speculative_enabled and (
        values.speculative_acceptance_rate is None
        or values.speculative_acceptance_rate < 0.50
    ):
        return BottleneckAssessment(
            primary=BottleneckKind.SPECULATIVE_OVERHEAD,
            confidence="medium",
            evidence=tuple(evidence),
            recommendations=(
                "Disable speculative decoding until a draft model sustains positive "
                "net throughput.",
                "Compare the same prompts with and without speculation before enabling it.",
            ),
        )

    if context_pressure >= 0.80:
        return BottleneckAssessment(
            primary=BottleneckKind.CONTEXT_KV,
            confidence="high",
            evidence=tuple(evidence),
            recommendations=(
                "Use the performance context optimizer to bound digest, retrieval, and "
                "recent transcript.",
                "Generate long documents as separate bounded inference requests.",
            ),
        )

    if (
        intensity_ratio is not None
        and intensity_ratio >= 2.0
        and (
            cpu is None
            or cpu >= 45
            or (values.peak_cpu_utilization_percent or 0.0) >= 70
        )
    ):
        return BottleneckAssessment(
            primary=BottleneckKind.MEMORY_BANDWIDTH,
            confidence="medium" if values.thermal_sensor_available else "low",
            evidence=tuple(evidence),
            recommendations=(
                "Evaluate a smaller or lower-bit model before adding shards or "
                "storage-backed memory.",
                "Test speculative decoding as a later controlled A/B; it can reduce weight "
                "reads per accepted token.",
                "Do not expect a RAM disk, page file, or virtual GPU to add memory bandwidth "
                "or GPU compute.",
            ),
        )

    if cpu is not None and cpu >= 50 and intensity_ratio is not None and intensity_ratio < 2.0:
        return BottleneckAssessment(
            primary=BottleneckKind.CPU_COMPUTE,
            confidence="medium",
            evidence=tuple(evidence),
            recommendations=(
                "Tune generation threads and batch size in a controlled matrix before "
                "changing artifacts.",
                "Compare a smaller model only after thread tuning establishes the stable "
                "CPU ceiling.",
            ),
        )

    return BottleneckAssessment(
        primary=BottleneckKind.INSUFFICIENT_EVIDENCE,
        confidence="low",
        evidence=tuple(evidence),
        recommendations=(
            "Repeat the five-run baseline with backend timings, per-core CPU, and "
            "process I/O enabled.",
            "Do not change shard count or model files until the missing measurements "
            "are available.",
        ),
    )