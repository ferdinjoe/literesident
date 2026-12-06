"""Measure a reproducible CPU decode baseline and classify the bottleneck.

Phase-one profiling only: this command never changes model files, shard counts, or
system settings. Run it while the runtime is otherwise idle so five-run means are
comparable.
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

<<<<<<< HEAD
from qwencpu.config import ConfigError, load_settings
from qwencpu.models import BackendError, RamBudgetError, ResidentModel
from qwencpu.models.registry import ModelRegistry, RegistryError
from qwencpu.performance import BenchmarkPrompt, HardwareProfiler, run_benchmark
from qwencpu.telemetry import configure_logging
=======
from literesident.config import ConfigError, load_settings
from literesident.models import BackendError, RamBudgetError, ResidentModel
from literesident.models.registry import ModelRegistry, RegistryError
from literesident.performance import BenchmarkPrompt, HardwareProfiler, run_benchmark
from literesident.telemetry import configure_logging
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

FIXED_PROMPTS = (
    BenchmarkPrompt(
        name="short_factual",
        prompt="Name the three primary colours of light and state what each one mixes to form.",
        max_tokens=96,
    ),
    BenchmarkPrompt(
        name="explain",
        prompt=(
            "Explain photosynthesis to a high-school student in four concise sentences. "
            "Include the inputs, the outputs, and where the energy comes from."
        ),
        max_tokens=160,
    ),
    BenchmarkPrompt(
        name="code",
        prompt=(
            "Write a Python function that returns the nth Fibonacci number using iteration. "
            "Include a docstring and three doctest examples."
        ),
        max_tokens=192,
    ),
)


def _default_output_dir() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("data/logs/performance") / stamp


def _print_hardware(report) -> None:
    print(report.as_markdown())


async def _run(args: argparse.Namespace) -> int:
    settings = load_settings()
    if args.model:
        settings.resident_model.model_name = args.model
    if args.threads is not None:
        settings.hardware.cpu_threads = args.threads
    configure_logging(settings, settings.project_paths.logs_dir)
    executable = settings.backends.llama_cpp_sharded.executable
    hardware = HardwareProfiler().profile(
        llama_executable=executable,
        probe_llama=not args.no_probe_llama,
        probe_ollama=not args.no_probe_ollama,
    )
    if args.hardware_only:
        if args.json:
            print(json.dumps(hardware.model_dump(mode="json"), ensure_ascii=False, indent=2))
        else:
            _print_hardware(hardware)
        return 0
    registry = ModelRegistry.load(settings.project_paths.config_dir / "models.yaml")
    resident = ResidentModel(settings, registry)
    prompts = (
        tuple(
            BenchmarkPrompt(name=f"custom_{index}", prompt=text)
            for index, text in enumerate(args.prompt)
        )
        if args.prompt
        else FIXED_PROMPTS
    )
    output_dir = Path(args.output) if args.output else _default_output_dir()
    report = await run_benchmark(
        settings,
        resident,
        prompts=prompts,
        repeats=(
            args.repeats
            if args.repeats is not None
            else settings.performance.benchmark.repeats
        ),
        warmup=(
            args.warmup
            if args.warmup is not None
            else settings.performance.benchmark.warmup_runs
        ),
        max_tokens=args.max_tokens or settings.performance.benchmark.max_tokens,
        seed=args.seed if args.seed is not None else settings.performance.benchmark.seed,
        temperature=args.temperature,
        hardware=hardware if not args.no_hardware else None,
        output_dir=output_dir,
    )
    if args.json:
        print(report.to_json())
    else:
        print(report.as_markdown())
        print(f"Artifacts: {output_dir.resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="override the configured resident model for this run")
    parser.add_argument("--threads", type=int, help="override the CPU thread count for this run")
    parser.add_argument("--prompt", action="append", help="custom benchmark prompt; repeatable")
    parser.add_argument("--max-tokens", type=int, help="override per-run token budget")
    parser.add_argument("--repeats", type=int, help="measured runs per prompt (default: config)")
    parser.add_argument("--warmup", type=int, help="discarded warmup runs (default: config)")
    parser.add_argument("--seed", type=int, help="generation seed (default: config)")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; 0 makes the baseline deterministic",
    )
    parser.add_argument("--output", help="artifact directory (CSV, Markdown, JSON)")
    parser.add_argument(
        "--hardware-only",
        action="store_true",
        help="print the hardware capability report and exit",
    )
    parser.add_argument("--no-hardware", action="store_true", help="skip hardware profiling")
    parser.add_argument("--no-probe-llama", action="store_true", help="skip llama.cpp probing")
    parser.add_argument("--no-probe-ollama", action="store_true", help="skip Ollama probing")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmup is not None and args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed cannot be negative")
    try:
        return asyncio.run(_run(args))
    except (ConfigError, RegistryError, BackendError, RamBudgetError, ValueError) as exc:
        parser.exit(1, f"benchmark_performance: {exc}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())