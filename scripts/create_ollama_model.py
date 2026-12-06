<<<<<<< HEAD
"""Create the LiteResident Ollama model from an installed tag or a local GGUF.
=======
"""Create the Qwen CPU Ollama model from an installed tag or a local GGUF.
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)

The command is a dry run unless ``--apply`` is supplied. No model is downloaded.
"""

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

<<<<<<< HEAD
from literesident.config import DEFAULT_RESIDENT_SYSTEM_PROMPT
=======
from qwencpu.config import DEFAULT_RESIDENT_SYSTEM_PROMPT
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)


def _command_text(command: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def build_modelfile(
    *,
    source: str | None,
    gguf: Path | None,
    context_tokens: int,
    num_thread: int = 16,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
) -> str:
    origin = source or gguf.as_posix()
    if gguf is not None:
        origin = f'"{origin}"'
    return (
        f"FROM {origin}\n\n"
        f"PARAMETER num_ctx {context_tokens}\n"
        "PARAMETER num_gpu 0\n"
        f"PARAMETER num_thread {num_thread}\n"
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER top_p {top_p}\n"
        f"PARAMETER top_k {top_k}\n\n"
        f'SYSTEM """\n{DEFAULT_RESIDENT_SYSTEM_PROMPT}\n"""\n'
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--source",
        help=(
            "already-installed Ollama model, e.g. "
            "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
        ),
    )
    origin.add_argument("--gguf", type=Path, help="path to an existing local GGUF file")
    parser.add_argument(
        "--name", default="qwen38-27b-cpu", help="Ollama model name to create"
    )
    parser.add_argument("--context", type=int, default=4096, help="context window in tokens")
    parser.add_argument("--threads", type=int, default=16, help="CPU threads for inference")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="run ollama create; without this flag only print the Modelfile and command",
    )
    args = parser.parse_args(argv)
    if args.context < 256:
        parser.error("--context must be at least 256 tokens")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if args.gguf is not None:
        gguf = args.gguf.expanduser().resolve()
        if not gguf.is_file():
            parser.error(f"GGUF not found: {gguf}")
        if gguf.suffix.casefold() != ".gguf":
            parser.error("--gguf must point to a .gguf file")
    else:
        gguf = None

    content = build_modelfile(
        source=args.source,
        gguf=gguf,
        context_tokens=args.context,
        num_thread=args.threads,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    print(content)
    temporary_path: Path | None = None
    try:
        if args.apply:
            if args.source:
                check = subprocess.run(
                    ["ollama", "show", args.source],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if check.returncode != 0:
                    print(
                        f"ollama: source model {args.source!r} is not installed: "
                        f"{check.stderr.strip()}",
                        file=sys.stderr,
                    )
                    return 1
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".Modelfile", encoding="utf-8", delete=False
            ) as handle:
                handle.write(content)
                temporary_path = Path(handle.name)
            command = ["ollama", "create", args.name, "-f", str(temporary_path)]
        else:
            command = ["ollama", "create", args.name, "-f", "Modelfile"]
        print(f"\nDry-run command: {_command_text(command)}")
        if not args.apply:
            print("Nothing was changed. Re-run with --apply to create the Ollama model.")
            return 0
        completed = subprocess.run(command, check=False)
        return completed.returncode
    except FileNotFoundError:
        print("ollama: executable not found on PATH", file=sys.stderr)
        return 1
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
