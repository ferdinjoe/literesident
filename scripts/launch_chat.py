from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    parser = argparse.ArgumentParser(description="Start LiteResident and open its chat UI.")
    parser.add_argument("--port", type=int, default=7777)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"

    if probe(args.port):
        print(f"LiteResident is already running. Opening {url}", flush=True)
        webbrowser.open(url)
        return 0

    if port_is_open(args.port):
        print(
            f"Port {args.port} is already in use by a non-LiteResident service.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    env["LITERESIDENT__RESIDENT_MODEL__MODEL_NAME"] = "qwen38-27b-cpu"
    env["LITERESIDENT__RESIDENT_MODEL__FALLBACK_BACKEND"] = "none"
    executable = ROOT / ".venv" / "Scripts" / "literesident.exe"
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
                    f"LiteResident exited before becoming ready (code {process.returncode}).",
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
                    print("\nStopping LiteResident.", flush=True)
                    return 130
            time.sleep(0.25)
        print("LiteResident did not become ready within 30 seconds.", file=sys.stderr)
        return 1
    finally:
        stop_process(process)


if __name__ == "__main__":
    raise SystemExit(main())
