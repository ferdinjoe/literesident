"""Benchmark resident latency, throughput, and observed backend RAM."""

import argparse
import asyncio
import json
import statistics
from typing import Any

<<<<<<< HEAD
<<<<<<< HEAD
from literesident.config import ConfigError, load_settings
=======
from literesident.config import ConfigError, Settings, load_settings
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
from literesident.models import BackendError, RamBudgetError, ResidentModel
from literesident.models.registry import ModelRegistry, RegistryError
from literesident.telemetry import configure_logging
=======
from qwencpu.config import ConfigError, Settings, load_settings
from qwencpu.models import BackendError, RamBudgetError, ResidentModel
from qwencpu.models.registry import ModelRegistry, RegistryError
from qwencpu.telemetry import configure_logging


def resolve_cpu_threads(
    args: argparse.Namespace, settings: Settings, registry: ModelRegistry
) -> int:
    """Pick the threads a run uses: ``--threads``, then the profile pin, then the global setting.

    ``--threads`` also overwrites the profile pin so the override reaches the backend.
    """
    profile = registry.get(settings.resident_model.model_name)
    if args.threads is not None:
        settings.hardware.cpu_threads = args.threads
        if profile is not None:
            profile.cpu_threads = args.threads
    if profile is not None and profile.cpu_threads is not None:
        return profile.cpu_threads
    return settings.hardware.cpu_threads
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)


def resolve_cpu_threads(
    args: argparse.Namespace, settings: Settings, registry: ModelRegistry
) -> int:
    """Pick the threads a run uses: ``--threads``, then the profile pin, then the global setting.

    ``--threads`` also overwrites the profile pin so the override reaches the backend.
    """
    profile = registry.get(settings.resident_model.model_name)
    if args.threads is not None:
        settings.hardware.cpu_threads = args.threads
        if profile is not None:
            profile.cpu_threads = args.threads
    if profile is not None and profile.cpu_threads is not None:
        return profile.cpu_threads
    return settings.hardware.cpu_threads


async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = load_settings()
    if args.model:
        settings.resident_model.model_name = args.model
<<<<<<< HEAD
<<<<<<< HEAD
    if args.threads is not None:
        settings.hardware.cpu_threads = args.threads
    configure_logging(settings, settings.project_paths.logs_dir)
    registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
=======
    configure_logging(settings, settings.project_paths.logs_dir)
    registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
    effective_threads = resolve_cpu_threads(args, settings, registry)
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
    configure_logging(settings, settings.project_paths.logs_dir)
    registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
    effective_threads = resolve_cpu_threads(args, settings, registry)
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
    resident = ResidentModel(settings, registry)
    runs: list[dict[str, Any]] = []
    first_run: dict[str, Any] | None = None
    try:
        for index in range(args.warmup + args.repeats):
            result = await resident.generate(args.prompt, max_tokens=args.max_tokens)
            stats = result.stats.model_dump(mode="json")
            if first_run is None:
                first_run = stats
            if index >= args.warmup:
                runs.append(stats)
    finally:
        await resident.close()
    latencies = [run["total_latency_s"] for run in runs]
    throughput = [
        run["tokens_per_second"] for run in runs if run.get("tokens_per_second") is not None
    ]
    ttft = [
        run["time_to_first_token_s"] for run in runs if run.get("time_to_first_token_s") is not None
    ]
    peak_ram = [
        run["peak_backend_rss_gb"] for run in runs if run.get("peak_backend_rss_gb") is not None
    ]
    return {
        "model": runs[0]["model"] if runs else None,
        "backend": runs[0]["backend"] if runs else None,
<<<<<<< HEAD
<<<<<<< HEAD
        "cpu_threads": settings.hardware.cpu_threads,
=======
        "cpu_threads": effective_threads,
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
        "cpu_threads": effective_threads,
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        "context_tokens": settings.resident_model.context_tokens,
        "prompt": args.prompt,
        "max_tokens": args.max_tokens,
        "warmup_runs": args.warmup,
        "measured_runs": len(runs),
        "first_run_latency_s": first_run["total_latency_s"] if first_run else None,
        "first_run_load_latency_s": first_run.get("load_latency_s") if first_run else None,
        "mean_latency_s": statistics.mean(latencies) if latencies else None,
        "mean_tokens_per_second": statistics.mean(throughput) if throughput else None,
        "mean_time_to_first_token_s": statistics.mean(ttft) if ttft else None,
        "peak_backend_rss_gb": max(peak_ram) if peak_ram else None,
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prompt",
        default="Explain photosynthesis to a high-school student in four concise sentences.",
        help="benchmark prompt",
    )
    parser.add_argument("--model", help="override the configured resident model for this run")
    parser.add_argument("--threads", type=int, help="override the CPU thread count for this run")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    if args.max_tokens < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("--max-tokens and --repeats must be positive; --warmup cannot be negative")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    try:
        report = asyncio.run(run(args))
    except (ConfigError, RegistryError, BackendError, RamBudgetError) as exc:
        parser.exit(1, f"benchmark: {exc}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        load_latency = report["first_run_load_latency_s"]
        print(f"Model: {report['model']} via {report['backend']}")
        print(f"CPU threads: {report['cpu_threads']} | Context: {report['context_tokens']} tokens")
        print(f"Measured runs: {report['measured_runs']} (warmup: {report['warmup_runs']})")
        print(f"First-run latency: {report['first_run_latency_s']:.2f} s")
        print(
            f"First-run backend load: {load_latency:.2f} s"
            if load_latency is not None
            else "First-run backend load: n/a"
        )
        print(f"Mean latency: {report['mean_latency_s']:.2f} s")
        print(f"Mean throughput: {report['mean_tokens_per_second']:.1f} tokens/s")
        print(f"Mean time to first token: {report['mean_time_to_first_token_s']:.3f} s")
        print(f"Peak backend RSS: {report['peak_backend_rss_gb']:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
