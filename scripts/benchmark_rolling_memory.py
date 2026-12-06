"""Benchmark rolling external memory with a deterministic or live local resident."""

import argparse
import asyncio
import json
import tempfile
from contextlib import suppress
from pathlib import Path
from time import perf_counter
from typing import Any

import psutil

<<<<<<< HEAD
from qwencpu.config import ConfigError, Settings, load_settings
from qwencpu.memory import (
=======
from literesident.config import ConfigError, Settings, load_settings
from literesident.memory import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    ExtractiveCompactor,
    LexicalRetrievalBridge,
    LongGenerationController,
    QualityChecker,
    RollingMemoryError,
    TranscriptStore,
)
<<<<<<< HEAD
from qwencpu.models import (
=======
from literesident.models import (
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    BackendError,
    FinishReason,
    GenerationResult,
    GenerationStats,
    RamBudgetError,
    ResidentModel,
)
<<<<<<< HEAD
from qwencpu.models.registry import ModelRegistry, RegistryError
from qwencpu.telemetry import configure_logging
=======
from literesident.models.registry import ModelRegistry, RegistryError
from literesident.telemetry import configure_logging
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

COUNTER = ExtractiveCompactor().token_counter
_DEFAULT_PROMPT = (
    "Write a detailed launch programme for a local-first CPU assistant. Include the "
    "2030-05-01 deadline, the 100 GB budget constraint, named owners, open questions, "
    "decisions, citations where evidence is supplied, and unfinished tasks."
)


class ScriptedResident:
    def __init__(self, settings: Settings, *, max_segments: int, segment_tokens: int) -> None:
        self.settings = settings
        self.max_segments = max_segments
        self.segment_tokens = segment_tokens
        self.calls = 0
        self.contexts: list[dict[str, Any]] = []

    def _segment(self, index: int, token_budget: int) -> str:
        target = min(self.segment_tokens, token_budget)
        lines = [
            f"Section {index:02d} advances the launch programme with a distinct local decision.",
            "The canonical launch deadline for "
            f"section {index:02d} is 2030-05-01 and its budget ceiling is 100 GB.",
            (
                f"Owner team-{index:02d} records milestone {index:02d} while keeping "
                "runtime local-first."
            ),
        ]
        templates = (
            "A delivery review checks dependency {index}-{detail} against the launch schedule.",
            (
                "The documentation working group resolves question {index}-{detail} "
                "without cloud services."
            ),
            "A reliability exercise validates CPU fallback behavior for scenario {index}-{detail}.",
            "The release ledger assigns action {index}-{detail} to a named local owner.",
            "An evaluation note compares measured latency for checkpoint {index}-{detail}.",
            "The operations roster documents an unfinished verification for item {index}-{detail}.",
            "A design decision preserves transcript portability for record {index}-{detail}.",
            "The test plan records evidence for launch requirement {index}-{detail}.",
        )
        detail = 0
        while COUNTER.count("\n".join(lines)) < max(20, target - 30):
            template = templates[(index + detail) % len(templates)]
            lines.append(template.format(index=index, detail=detail))
            detail += 1
        return "\n".join(lines)

    async def generate(self, prompt: str, **options: Any) -> GenerationResult:
        self.contexts.append({"prompt": prompt, **options})
        index = self.calls
        self.calls += 1
        text = self._segment(index, int(options["max_tokens"]))
        tokens = COUNTER.count(text)
        finish = FinishReason.STOP if index + 1 >= self.max_segments else FinishReason.LENGTH
        return GenerationResult(
            text=text,
            finish_reason=finish,
            stats=GenerationStats(
                model="synthetic-scripted-resident",
                backend="synthetic",
                prompt_tokens=COUNTER.count(prompt),
                completion_tokens=tokens,
                token_counts="estimated",
                total_latency_s=0.001,
                tokens_per_second=tokens / 0.001,
                backend_tokens_per_second=tokens / 0.001,
            ),
        )


class RamSampler:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak_bytes = self.process.memory_info().rss
        self.stopped = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    def sample(self) -> None:
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)

    async def _run(self) -> None:
        while not self.stopped.is_set():
            self.sample()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopped.wait(), timeout=0.1)

    async def __aenter__(self) -> "RamSampler":
        self.task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.sample()
        self.stopped.set()
        if self.task is not None:
            await self.task


async def retrieval_metrics(root: Path) -> dict[str, Any]:
    store = TranscriptStore(root / "retrieval")
    corpus = [
        "Alpha launch deadline planning and the 2030-05-01 schedule.",
        "Alpha launch budget ceiling and the 100 GB RAM constraint.",
        "Alpha launch venue checklist and local operations ownership.",
        "Bread preparation uses flour water yeast and salt.",
        "Mountain weather records describe rainfall and temperature.",
        "A fictional starship catalog lists unrelated vessel classes.",
    ]
    entries = []
    for index, text in enumerate(corpus):
        entries.append(
            store.append(
                "retrieval-eval",
                role="tool",
                text=text,
                type="tool_result",
                metadata={"source_id": f"source-{index}"},
            )
        )
    relevant = {entry.id for entry in entries[:3]}
    bridge = LexicalRetrievalBridge(store, COUNTER)
    chunks = await bridge.retrieve(
        "alpha launch deadline budget venue",
        session_id="retrieval-eval",
        token_limit=800,
    )
    top = chunks[:5]
    hits = {chunk.source_id for chunk in top} & relevant
    return {
        "query": "alpha launch deadline budget venue",
        "relevant_source_ids": sorted(relevant),
        "retrieved_source_ids": [chunk.source_id for chunk in top],
        "precision_at_5": len(hits) / len(top) if top else 0.0,
        "recall_at_5": len(hits) / len(relevant),
        "note": "deterministic lexical system test, not embedding or model-quality evaluation",
    }


def factual_metrics(result: Any, *, mode: str) -> dict[str, Any]:
    if not result.segments:
        return {
            "quality_consistency_ratio": 0.0,
            "canonical_fact_consistency": None,
            "method": "no accepted segments",
        }
    quality_ratio = sum(segment.quality.passed for segment in result.segments) / len(
        result.segments
    )
    if mode == "synthetic":
        required = ("2030-05-01", "100 GB", "local-first")
        consistent = sum(
            all(fact in segment.text for fact in required) for segment in result.segments
        )
        return {
            "quality_consistency_ratio": quality_ratio,
            "canonical_fact_consistency": consistent / len(result.segments),
            "method": "scripted canonical facts plus conservative quality heuristics",
        }
    return {
        "quality_consistency_ratio": quality_ratio,
        "canonical_fact_consistency": None,
        "method": "quality heuristics only; not independent factual verification",
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings()
    if args.live:
        configure_logging(settings, settings.project_paths.logs_dir)
<<<<<<< HEAD
    with tempfile.TemporaryDirectory(prefix="qwencpu-rolling-benchmark-") as temporary:
=======
    with tempfile.TemporaryDirectory(prefix="literesident-rolling-benchmark-") as temporary:
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        root = Path(temporary)
        resident: Any
        if args.live:
            registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
            resident = ResidentModel(settings, registry)
            compactor: Any = None
            checker = QualityChecker(COUNTER)
            mode = "live"
        else:
            resident = ScriptedResident(
                settings,
                max_segments=args.segments,
                segment_tokens=args.segment_tokens,
            )
            compactor = ExtractiveCompactor(COUNTER)
            checker = QualityChecker(COUNTER, require_citations_when_retrieved=False)
            mode = "synthetic"
        controller = LongGenerationController(
            settings.rolling_memory,
            resident,
            root / "memory",
            token_counter=COUNTER,
            compactor=compactor,
            quality_checker=checker,
            kv_bytes_per_token=args.kv_bytes_per_token,
        )
        started = perf_counter()
        try:
            async with RamSampler() as sampler:
                result = await controller.generate_long(
                    "benchmark",
                    args.prompt,
                    max_segments=args.segments,
                    target_tokens=args.target_tokens,
                    max_tokens_per_segment=args.segment_tokens,
                    output_format=(
                        "Write only the next section. Do not repeat prior text. Preserve the "
                        "deadline, budget, names, decisions, constraints, open questions, and "
                        "unfinished tasks. Cite supplied evidence as [memory:SOURCE_ID]."
                    ),
                )
                elapsed = perf_counter() - started
                sampler.sample()
                peak_process_rss_mb = sampler.peak_bytes / 1024**2
        finally:
            if args.live:
                await resident.close()
        status = await controller.status("benchmark")
        raw = controller.store.read_session("benchmark")
        naive_history_tokens = sum(
            COUNTER.count_message(entry.role, entry.text)
            for entry in raw
            if entry.accepted and entry.type != "summary"
        )
        completion_tokens = result.stats.completion_tokens or 0
        peak_active_prompt_tokens = max(
            (segment.context.prompt_tokens for segment in result.segments),
            default=0,
        )
        report = {
            "mode": mode,
            "model": result.stats.model,
            "backend": result.stats.backend,
            "status": result.status,
            "stop_reason": result.stop_reason,
            "max_continuous_generation_tokens": completion_tokens,
            "accepted_segments": len(result.segments),
            "wall_latency_s": elapsed,
            "harness_tokens_per_second": completion_tokens / elapsed if elapsed > 0 else None,
            "model_tokens_per_second": result.stats.tokens_per_second,
            "process_peak_rss_mb": peak_process_rss_mb,
            "backend_peak_rss_mb": (
                result.stats.peak_backend_rss_gb * 1024
                if result.stats.peak_backend_rss_gb is not None
                else None
            ),
            "compaction_events": result.compaction_events,
            "compactions_per_segment": result.compaction_events / max(1, len(result.segments)),
            "compactions_per_1000_tokens": (
                result.compaction_events * 1000 / completion_tokens if completion_tokens else None
            ),
            "naive_full_history_tokens_estimate": naive_history_tokens,
            "peak_active_prompt_tokens": peak_active_prompt_tokens,
            "peak_projected_active_tokens": result.peak_active_context_tokens,
            "active_prompt_reduction_ratio_vs_naive_history": (
                1 - peak_active_prompt_tokens / naive_history_tokens
                if naive_history_tokens
                else None
            ),
            "reduction_metric_note": (
                "rough controller comparison; naive history excludes the current system, "
                "request, and output-format sections"
            ),
            "context_limit_tokens": settings.rolling_memory.context_tokens,
            "output_reserve_tokens": settings.rolling_memory.output_reserve_tokens,
            "transcript_bytes": status.transcript.bytes,
            "transcript_entries": status.transcript.entries,
            "active_window_entries": status.active_window_entries,
            "active_window_tokens": status.active_window_tokens,
            "digest_tokens": status.digest_tokens,
            "quality_retries": result.quality_retries,
            "active_kv_work_estimate_bytes": result.kv_cache_estimate_bytes,
            "configured_kv_capacity_estimate_bytes": result.kv_capacity_estimate_bytes,
            "kv_estimate_basis": result.kv_estimate_basis,
            "kv_cache_estimate_note": (
                "arithmetic projections from the supplied measured bytes-per-token profile; "
                "compaction and JSONL appends do not resize, free, or prove reuse of the "
                "backend's allocated KV cache"
                if args.kv_bytes_per_token is not None
                else "not reported because no measured bytes-per-token profile was supplied"
            ),
            "retrieval_precision": await retrieval_metrics(root),
            "factual_consistency": factual_metrics(result, mode=mode),
            "segments": [segment.model_dump(mode="json") for segment in result.segments],
        }
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="use the configured local resident model"
    )
    parser.add_argument("--segments", type=int, default=12)
    parser.add_argument("--segment-tokens", type=int, default=400)
    parser.add_argument("--target-tokens", type=int, default=5000)
    parser.add_argument(
        "--kv-bytes-per-token", type=float, help="measured KV bytes per active token"
    )
    parser.add_argument("--prompt", default=_DEFAULT_PROMPT)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    if args.segments < 1 or args.segment_tokens < 1 or args.target_tokens < 1:
        parser.error("--segments, --segment-tokens, and --target-tokens must be positive")
    if args.kv_bytes_per_token is not None and args.kv_bytes_per_token <= 0:
        parser.error("--kv-bytes-per-token must be positive")
    try:
        report = asyncio.run(run(args))
    except (
        ConfigError,
        RegistryError,
        BackendError,
        RamBudgetError,
        RollingMemoryError,
    ) as exc:
        parser.exit(1, f"rolling-memory benchmark: {exc}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Mode: {report['mode']} | Model: {report['model']} via {report['backend']}")
        print(f"Status: {report['status']} ({report['stop_reason']})")
        print(
            f"Continuous output: {report['max_continuous_generation_tokens']} tokens "
            f"across {report['accepted_segments']} segments"
        )
        print(
            f"Peak active prompt: {report['peak_active_prompt_tokens']} tokens | "
            f"peak projected active context: {report['peak_projected_active_tokens']} / "
            f"{report['context_limit_tokens']} tokens | reserve: "
            f"{report['output_reserve_tokens']}"
        )
        print(f"Compactions: {report['compaction_events']}")
        print(f"Process peak RSS: {report['process_peak_rss_mb']:.1f} MB")
        print(f"Harness throughput: {report['harness_tokens_per_second']:.1f} tokens/s")
        active_kv = report["active_kv_work_estimate_bytes"]
        capacity_kv = report["configured_kv_capacity_estimate_bytes"]
        if active_kv is None or capacity_kv is None:
            print("KV estimates: unconfigured (supply a measured bytes-per-token profile)")
        else:
            print(
                f"KV arithmetic estimates: active work {active_kv} bytes | "
                f"configured capacity {capacity_kv} bytes"
            )
        print("KV note: compaction does not resize, free, or prove reuse of backend KV cache")
        precision = report["retrieval_precision"]["precision_at_5"]
        consistency = report["factual_consistency"]["quality_consistency_ratio"]
        print(f"Lexical retrieval precision@5: {precision:.2f}")
        print(f"Segment quality consistency: {consistency:.2f}")
        print(
            f"Transcript: {report['transcript_bytes']} bytes, "
            f"{report['transcript_entries']} entries"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
