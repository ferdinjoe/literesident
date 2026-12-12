# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Install Ollama and download every model source listed in config/models.yaml.

Run from the project root after installing the package:

    .\\.venv\\Scripts\\python.exe scripts\\setup_ollama.py

The script is idempotent: an existing Ollama install and already-pulled blobs are
reused. Windows installs through winget, macOS through Homebrew and Linux through the
official Ollama install script. The two Hugging Face GGUF sources are imported under
the app's model names (qwen38-27b-cpu, qwen4-35b-a3b-cpu) so the shard inventory can
group them; every other source, including gpt-oss:20b, deepseek-r1:14b and
nemotron-mini:4b, is pulled under the same name the registry already uses. Downloads
are large; ``--dry-run`` prints every command first.
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - bootstrap guidance, not a normal path
    raise SystemExit("PyYAML is required; install the project first: pip install -e .") from None

OLLAMA_URL = "http://127.0.0.1:11434"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_YAML = PROJECT_ROOT / "config" / "models.yaml"
DEFAULT_SETTINGS_YAML = PROJECT_ROOT / "config" / "settings.yaml"
CREATE_SCRIPT = Path(__file__).with_name("create_ollama_model.py")
SERVER_WAIT_SECONDS = 60


@dataclass(frozen=True)
class ModelSource:
    name: str
    source: str
    context_tokens: int
    cpu_threads: int | None
    temperature: float
    top_p: float
    top_k: int

    @property
    def imported_gguf(self) -> bool:
        return self.source.startswith("hf.co/")


def load_sources(path: Path = DEFAULT_MODELS_YAML) -> list[ModelSource]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict) or not models:
        raise SystemExit(f"{path}: expected a non-empty models mapping")
    sources: list[ModelSource] = []
    for name, spec in models.items():
        if not isinstance(spec, dict) or not spec.get("source"):
            raise SystemExit(f"{path}: model {name!r} has no source")
        sources.append(
            ModelSource(
                name=name,
                source=str(spec["source"]),
                context_tokens=int(spec["context_tokens"]),
                cpu_threads=spec.get("cpu_threads"),
                temperature=float(spec.get("temperature", 0.7)),
                top_p=float(spec.get("top_p", 0.8)),
                top_k=int(spec.get("top_k", 20)),
            )
        )
    return sources


def load_default_threads(path: Path = DEFAULT_SETTINGS_YAML) -> int:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    hardware = raw.get("hardware") if isinstance(raw, dict) else None
    if not isinstance(hardware, dict) or not hardware.get("cpu_threads"):
        raise SystemExit(f"{path}: hardware.cpu_threads is missing")
    return int(hardware["cpu_threads"])


def select_sources(sources: list[ModelSource], names: str | None) -> list[ModelSource]:
    if not names:
        return sources
    wanted = [name.strip() for name in names.split(",") if name.strip()]
    known = {spec.name for spec in sources}
    unknown = [name for name in wanted if name not in known]
    if unknown:
        raise SystemExit(
            f"unknown model(s): {', '.join(unknown)}\n"
            f"choose from: {', '.join(spec.name for spec in sources)}"
        )
    return [spec for spec in sources if spec.name in wanted]


def install_plan(
    system: str,
    *,
    has_winget: bool = True,
    has_brew: bool = True,
) -> list[list[str]]:
    if system == "win32":
        if not has_winget:
            raise SystemExit(
                "winget was not found. Install Ollama from the official site "
                "(ollama.com/download), then rerun with --skip-install."
            )
        return [
            [
                "winget",
                "install",
                "-e",
                "--id",
                "Ollama.Ollama",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ]
        ]
    if system == "darwin":
        if not has_brew:
            raise SystemExit(
                "Homebrew was not found. Install Ollama from the official site "
                "(ollama.com/download), then rerun with --skip-install."
            )
        return [["brew", "install", "ollama"]]
    return [["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"]]


def find_ollama() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    candidates = [
        "/usr/local/bin/ollama",
        "/usr/bin/ollama",
        "/opt/homebrew/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
    ]
    local_appdata = Path.home() / "AppData" / "Local"
    if local_appdata.is_dir():
        candidates.insert(0, str(local_appdata / "Programs" / "Ollama" / "ollama.exe"))
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


def command_text(command: list[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def run_command(command: list[str]) -> int:
    print(f"$ {command_text(command)}", flush=True)
    return subprocess.run(command).returncode


def server_ready(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/version", timeout=timeout):
            return True
    except (OSError, urllib.error.URLError):
        return False


def start_server(ollama: str) -> None:
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x00000008 | 0x00000200
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen(
        [ollama, "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **kwargs,
    )


def wait_for_server(seconds: int = SERVER_WAIT_SECONDS) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server_ready():
            return True
        time.sleep(0.5)
    return False


def create_command(
    spec: ModelSource,
    *,
    threads: int,
    python: str = sys.executable,
) -> list[str]:
    return [
        python,
        str(CREATE_SCRIPT),
        "--source",
        spec.source,
        "--name",
        spec.name,
        "--context",
        str(spec.context_tokens),
        "--threads",
        str(spec.cpu_threads or threads),
        "--temperature",
        str(spec.temperature),
        "--top-p",
        str(spec.top_p),
        "--top-k",
        str(spec.top_k),
        "--apply",
    ]


def _print_plan(
    sources: list[ModelSource],
    *,
    threads: int,
    need_install: bool,
    create_models: bool,
) -> None:
    if need_install:
        for command in install_plan(
            sys.platform,
            has_winget=shutil.which("winget") is not None,
            has_brew=shutil.which("brew") is not None,
        ):
            print(f"[install] {command_text(command)}")
    for spec in sources:
        print(f"[pull] ollama pull {spec.source}")
        if create_models and spec.imported_gguf:
            print(f"[create] {command_text(create_command(spec, threads=threads))}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install Ollama and pull every Qwen source in config/models.yaml."
    )
    parser.add_argument(
        "--models",
        help="comma-separated registry names to fetch (default: all listed models)",
    )
    parser.add_argument("--models-yaml", type=Path, default=DEFAULT_MODELS_YAML)
    parser.add_argument("--settings-yaml", type=Path, default=DEFAULT_SETTINGS_YAML)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the install, pull and create commands without running them",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="require an existing ollama executable instead of installing one",
    )
    parser.add_argument(
        "--no-create",
        action="store_true",
        help="pull the GGUF sources but do not import them as app model names",
    )
    args = parser.parse_args(argv)

    sources = select_sources(load_sources(args.models_yaml), args.models)
    threads = load_default_threads(args.settings_yaml)
    ollama = find_ollama()

    if args.dry_run:
        print(f"Would fetch {len(sources)} model source(s):")
        _print_plan(
            sources,
            threads=threads,
            need_install=ollama is None and not args.skip_install,
            create_models=not args.no_create,
        )
        if ollama is not None:
            print(f"[found] {ollama}")
        return 0

    if ollama is None:
        if args.skip_install:
            print("ollama was not found and --skip-install was given.", file=sys.stderr)
            return 1
        for command in install_plan(
            sys.platform,
            has_winget=shutil.which("winget") is not None,
            has_brew=shutil.which("brew") is not None,
        ):
            if run_command(command) != 0:
                print("Ollama installation failed.", file=sys.stderr)
                return 1
        ollama = find_ollama()
        if ollama is None:
            print(
                "Ollama was installed but is not on this PATH yet. Open a new terminal "
                "and rerun this script with --skip-install.",
                file=sys.stderr,
            )
            return 1

    if not server_ready():
        print(f"Starting Ollama server from {ollama} ...", flush=True)
        start_server(ollama)
        if not wait_for_server():
            print(
                f"Ollama did not answer on {OLLAMA_URL} within {SERVER_WAIT_SECONDS} s.",
                file=sys.stderr,
            )
            return 1

    failures: list[str] = []
    for index, spec in enumerate(sources, start=1):
        print(f"\n[{index}/{len(sources)}] {spec.name} <- {spec.source}", flush=True)
        if run_command([ollama, "pull", spec.source]) != 0:
            failures.append(spec.name)
            continue
        if spec.imported_gguf and not args.no_create:
            if run_command(create_command(spec, threads=threads)) != 0:
                failures.append(f"{spec.name} (import)")

    if failures:
        print(f"\nFailed: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"\nAll {len(sources)} Qwen source(s) are installed.")
    print("Next: generate native shards with scripts/inventory_shards.py and")
    print("scripts/generate_runtime_shards.py, or start the server with scripts/launch_chat.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
