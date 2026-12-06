from __future__ import annotations

import argparse
import json
import os
<<<<<<< HEAD
<<<<<<< HEAD
=======
import re
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
import re
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

<<<<<<< HEAD
<<<<<<< HEAD
=======
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
#: Only what the browser fetches by itself while painting the page. A missing download link is a
#: dead button, not a blank UI, so anchors stay out of this set.
LOADING_ASSET = re.compile(
    r"""<(?:script\b[^>]*?\bsrc|link\b[^>]*?\brel=["']?stylesheet["']?[^>]*?\bhref)"""
    r"""\s*=\s*["'](?P<path>/[^"'?#]+)["']""",
    re.IGNORECASE,
)


def page_asset_paths(html: str) -> list[str]:
    """Root-relative paths the served page loads, in reference order, without repeats."""
    seen: list[str] = []
    for match in LOADING_ASSET.finditer(html):
        path = match.group("path")
        if path not in seen:
            seen.append(path)
    return seen


def _get(url: str, timeout: float = 1.5) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8", "replace")


def broken_assets(port: int) -> list[str]:
    """Assets the page on ``port`` asks for but that server does not deliver.

    A server started before the UI gained a file still serves the new page from the working tree,
    because ``/`` reads it per request. The browser then gets HTML with no script and no
    stylesheet, which looks like a blank interface rather than a version mismatch.
    """
    try:
        status, html = _get(f"http://127.0.0.1:{port}/")
    except (OSError, urllib.error.URLError):
        return []
    if status != 200:
        return []
    broken: list[str] = []
    for path in page_asset_paths(html):
        try:
            asset_status, _ = _get(f"http://127.0.0.1:{port}{path}")
        except (OSError, urllib.error.URLError, ValueError):
            broken.append(path)
            continue
        if asset_status != 200:
            broken.append(path)
    return broken

<<<<<<< HEAD
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
=======
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)

def probe(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=1.5
        ) as response:
            payload = json.load(response)
        return response.status == 200 and bool(payload.get("configured_model"))
    except (OSError, ValueError, urllib.error.URLError):
        return False


def port_is_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def stop_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main() -> int:
<<<<<<< HEAD
    parser = argparse.ArgumentParser(description="Start LiteResident and open its chat UI.")
=======
    parser = argparse.ArgumentParser(description="Start Qwen CPU and open its chat UI.")
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    parser.add_argument("--port", type=int, default=7777)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"

    if probe(args.port):
<<<<<<< HEAD
<<<<<<< HEAD
=======
        missing = broken_assets(args.port)
        if missing:
            binary = "literesident.exe" if os.name == "nt" else "literesident"
            keep = (
                f"{ROOT / '.venv' / 'Scripts' / binary} serve --host 127.0.0.1 "
                f"--port {args.port + 1}"
            )
            print(
                f"Port {args.port} is held by a LiteResident started before this UI was built, so "
                f"it cannot serve {', '.join(missing)}. The page would load with no layout and no "
                "controls.\n"
                "Stop that server (Ctrl+C in its window) and run this again. Restarting costs no "
                "model loading time: startup adopts the native runtime already on this machine.\n"
                f"Or keep it and open this build elsewhere: {keep}",
                file=sys.stderr,
            )
            return 1
>>>>>>> 2cd91ea (v0.1.4 Update QwenCPU)
        print(f"LiteResident is already running. Opening {url}", flush=True)
=======
        missing = broken_assets(args.port)
        if missing:
            binary = "qwencpu.exe" if os.name == "nt" else "qwencpu"
            keep = (
                f"{ROOT / '.venv' / 'Scripts' / binary} serve --host 127.0.0.1 "
                f"--port {args.port + 1}"
            )
            print(
                f"Port {args.port} is held by a Qwen CPU started before this UI was built, so "
                f"it cannot serve {', '.join(missing)}. The page would load with no layout and no "
                "controls.\n"
                "Stop that server (Ctrl+C in its window) and run this again. Restarting costs no "
                "model loading time: startup adopts the native runtime already on this machine.\n"
                f"Or keep it and open this build elsewhere: {keep}",
                file=sys.stderr,
            )
            return 1
        print(f"Qwen CPU is already running. Opening {url}", flush=True)
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        webbrowser.open(url)
        return 0

    if port_is_open(args.port):
        print(
<<<<<<< HEAD
            f"Port {args.port} is already in use by a non-LiteResident service.",
=======
            f"Port {args.port} is already in use by a non-Qwen CPU service.",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
<<<<<<< HEAD
    env["LITERESIDENT__RESIDENT_MODEL__MODEL_NAME"] = "qwen38-27b-cpu"
    env["LITERESIDENT__RESIDENT_MODEL__FALLBACK_BACKEND"] = "none"
    executable = ROOT / ".venv" / "Scripts" / "literesident.exe"
=======
    env["QWENCPU__RESIDENT_MODEL__MODEL_NAME"] = "qwen38-27b-cpu"
    env["QWENCPU__RESIDENT_MODEL__FALLBACK_BACKEND"] = "none"
    executable = ROOT / ".venv" / "Scripts" / "qwencpu.exe"
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
    process = subprocess.Popen(
        [
            str(executable),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ],
        cwd=ROOT,
        env=env,
    )

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if process.poll() is not None:
                print(
<<<<<<< HEAD
                    f"LiteResident exited before becoming ready (code {process.returncode}).",
=======
                    f"Qwen CPU exited before becoming ready (code {process.returncode}).",
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
                    file=sys.stderr,
                )
                return process.returncode or 1
            if probe(args.port):
                print(f"Opening {url}", flush=True)
                webbrowser.open(url)
                print("Keep this window open while using the chat.", flush=True)
                try:
                    return process.wait()
                except KeyboardInterrupt:
<<<<<<< HEAD
                    print("\nStopping LiteResident.", flush=True)
                    return 130
            time.sleep(0.25)
        print("LiteResident did not become ready within 30 seconds.", file=sys.stderr)
=======
                    print("\nStopping Qwen CPU.", flush=True)
                    return 130
            time.sleep(0.25)
        print("Qwen CPU did not become ready within 30 seconds.", file=sys.stderr)
>>>>>>> e922fda (v0.1.0 Update Real Qwen CPU)
        return 1
    finally:
        stop_process(process)


if __name__ == "__main__":
    raise SystemExit(main())
