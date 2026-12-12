# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Command-line entry point for LiteResident."""

import argparse
import asyncio
import json
import sys
from typing import Any

import uvicorn

from literesident.api import create_app
from literesident.config import ConfigError, Settings, load_settings
from literesident.models import (
    BackendError,
    ChatMessage,
    ContextOverflowError,
    RamBudgetError,
    ResidentModel,
)
from literesident.models.context import trim_history
from literesident.models.registry import ModelRegistry, RegistryError
from literesident.telemetry import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="literesident",
        description="Local-first, CPU-only resident LLM service.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="start the local FastAPI service")
    serve.add_argument("--host", help="override the configured bind address")
    serve.add_argument("--port", type=int, help="override the configured port")

    chat = subparsers.add_parser("chat", help="chat with the resident model")
    chat.add_argument("--prompt", help="one-shot prompt; omit for interactive chat")
    chat.add_argument("--system", help="override the default system prompt")
    chat.add_argument("--max-tokens", type=int, help="maximum generated tokens")
    chat.add_argument("--temperature", type=float, help="sampling temperature")
    chat.add_argument("--no-stream", action="store_true", help="wait for the complete answer")
    chat.add_argument("--json", action="store_true", help="print one-shot result as JSON")

    subparsers.add_parser("status", help="show backend health and available RAM")
    subparsers.add_parser("models", help="list models installed on the active backend")
    return parser


def _load_settings() -> Settings:
    settings = load_settings()
    configure_logging(settings, settings.project_paths.logs_dir)
    return settings


def _load_resident(settings: Settings) -> ResidentModel:
    registry = ModelRegistry.load(
        settings.project_paths.config_dir / "models.yaml",
        enabled_external_engines=settings.backends.enabled_external(),
    )
    return ResidentModel(settings, registry)


def _print_stats(stats: Any) -> None:
    print(
        f"[{stats.model} via {stats.backend}; {stats.total_latency_s:.2f}s; "
        f"{stats.tokens_per_second or 0:.1f} tok/s; peak backend RSS "
        f"{stats.peak_backend_rss_gb or 0:.2f} GB]",
        file=sys.stderr,
        flush=True,
    )


async def _one_shot(args: argparse.Namespace, resident: ResidentModel) -> int:
    if args.no_stream or args.json:
        result = await resident.generate(
            args.prompt,
            system_prompt=args.system,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        if args.json:
            print(result.model_dump_json(indent=2))
        else:
            print(result.text)
            _print_stats(result.stats)
        return 0

    pieces: list[str] = []
    stats = None
    async for event in resident.stream(
        args.prompt,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    ):
        if event.text:
            pieces.append(event.text)
            print(event.text, end="", flush=True)
        if event.stats is not None:
            stats = event.stats
    print()
    if args.json:
        print(
            json.dumps(
                {
                    "text": "".join(pieces),
                    "finish_reason": "stop",
                    "stats": stats.model_dump(mode="json", exclude_none=True) if stats else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif stats is not None:
        _print_stats(stats)
    return 0


async def _interactive(
    args: argparse.Namespace, resident: ResidentModel, settings: Settings
) -> int:
    print("LiteResident interactive chat. Type /exit to quit or /clear to reset history.")
    context: list[ChatMessage] = []
    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt == "/exit":
            return 0
        if prompt == "/clear":
            context.clear()
            print("History cleared.")
            continue
        history_budget = max(
            64,
            settings.resident_model.context_tokens
            - (args.max_tokens or settings.resident_model.max_tokens)
            - 256,
        )
        context = trim_history(context, history_budget)
        pieces: list[str] = []
        stats = None
        async for event in resident.stream(
            prompt,
            system_prompt=args.system,
            context=context,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        ):
            if event.text:
                pieces.append(event.text)
                print(event.text, end="", flush=True)
            if event.stats is not None:
                stats = event.stats
        print()
        answer = "".join(pieces)
        context.extend(
            (
                ChatMessage(role="user", content=prompt),
                ChatMessage(role="assistant", content=answer),
            )
        )
        if stats is not None:
            _print_stats(stats)


async def _chat(args: argparse.Namespace, resident: ResidentModel) -> int:
    if args.prompt is not None:
        return await _one_shot(args, resident)
    if not sys.stdin.isatty():
        raise ValueError("interactive chat requires a terminal; pass --prompt for one-shot use")
    return await _interactive(args, resident, resident.settings)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = _load_settings()
        if args.command == "serve":
            app = create_app(settings)
            uvicorn.run(
                app,
                host=args.host or settings.api.host,
                port=args.port or settings.api.port,
                log_level=settings.telemetry.log_level.lower(),
            )
            return 0
        resident = _load_resident(settings)
        if args.command == "chat":
            return asyncio.run(_chat(args, resident))
        if args.command == "status":
            health = asyncio.run(resident.health())
            print(health.model_dump_json(indent=2))
            return 0 if health.status == "ok" else 1
        if args.command == "models":
            models = asyncio.run(resident.list_models())
            print(json.dumps([model.model_dump(mode="json") for model in models], indent=2))
            return 0
    except (
        ConfigError,
        RegistryError,
        BackendError,
        RamBudgetError,
        ContextOverflowError,
        ValueError,
    ) as exc:
        print(f"literesident: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
