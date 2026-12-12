#!/usr/bin/env python3
# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Apply the pinned llama.cpp sharding patch and build the CPU-only tools."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PINNED_COMMIT = "115deee8ecfbbacb1ab8a6137b62aac1f2f0724d"
DEFAULT_PATCH = Path(__file__).resolve().parents[1] / "native" / "llama-cpp-sharding.patch"
DEFAULT_BUILD_DIR = "build-sharded-cpu"
TARGETS = ("llama-server", "llama-gguf-split")
MIN_CMAKE_VERSION = (3, 14, 0)


class BuildError(RuntimeError):
    """An expected, user-actionable build failure."""


def absolute_path(value: str | Path, base: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (base or Path.cwd()) / path
    return path.resolve()


def command_text(command: list[str]) -> str:
    return subprocess.list2cmdline(command)


def run(
    command: list[str],
    *,
    cwd: Path | None = None,
    capture: bool = False,
    description: str | None = None,
) -> str:
    print(f"+ {command_text(command)}", flush=True)
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            check=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.STDOUT if capture else None,
        )
    except OSError as exc:
        raise BuildError(f"Could not run {command[0]}: {exc}") from exc

    if result.returncode != 0:
        label = description or f"Command {command[0]}"
        detail = result.stdout.strip() if capture and result.stdout else ""
        suffix = f"\n{detail}" if detail else ""
        raise BuildError(
            f"{label} failed with exit code {result.returncode}: {command_text(command)}{suffix}"
        )
    return result.stdout or ""


def executable_path(value: str | None, name: str) -> Path | None:
    if value:
        path = absolute_path(value)
        if not path.is_file():
            raise BuildError(f"{name} executable does not exist: {path}")
        return path
    located = shutil.which(name)
    return absolute_path(located) if located else None


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def protected_roots() -> list[Path]:
    values: list[Path] = []
    for name in (
        "SystemRoot",
        "WINDIR",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
        "ProgramData",
    ):
        if os.environ.get(name):
            values.append(absolute_path(os.environ[name]))

    local_app_data = os.environ.get("LOCALAPPDATA")
    user_profile = os.environ.get("USERPROFILE")
    program_files = os.environ.get("ProgramFiles") or os.environ.get("ProgramW6432")
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    if local_app_data:
        values.append(absolute_path(local_app_data) / "Programs" / "Ollama")
    if user_profile:
        values.append(absolute_path(user_profile) / ".ollama")
    if program_files:
        values.append(absolute_path(program_files) / "Ollama")
    if program_files_x86:
        values.append(absolute_path(program_files_x86) / "Ollama")
    if os.environ.get("OLLAMA_MODELS"):
        values.append(absolute_path(os.environ["OLLAMA_MODELS"]))

    unique: list[Path] = []
    for path in values:
        if path not in unique:
            unique.append(path)
    return unique


def reject_protected_destination(path: Path, label: str) -> None:
    for root in protected_roots():
        if is_within(path, root):
            raise BuildError(
                f"Refusing to use {label} inside protected system/Ollama path: {path}. "
                "Choose a separate llama.cpp checkout."
            )


def same_path(left: Path, right: Path) -> bool:
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


def validate_patch(patch: Path) -> None:
    if not patch.is_file():
        raise BuildError(f"Patch file does not exist: {patch}")
    with patch.open("rb") as stream:
        header = stream.read(4096)
    marker = f"# Base commit: {PINNED_COMMIT}".encode("ascii")
    if marker not in header:
        raise BuildError(f"Patch is not pinned to {PINNED_COMMIT}: {patch}")


def validate_checkout(checkout: Path, git: Path) -> None:
    if not checkout.is_dir():
        raise BuildError(f"Checkout directory does not exist: {checkout}")
    if not (checkout / "CMakeLists.txt").is_file():
        raise BuildError(f"Not a llama.cpp checkout (CMakeLists.txt is missing): {checkout}")

    top_level = run(
        [str(git), "-C", str(checkout), "rev-parse", "--show-toplevel"],
        capture=True,
        description="Reading Git checkout root",
    ).strip()
    if not top_level or not same_path(absolute_path(top_level), checkout):
        raise BuildError(
            f"Checkout must be the repository root, not a subdirectory: {checkout} "
            f"(repository root: {top_level or 'unknown'})"
        )

    head = run(
        [str(git), "-C", str(checkout), "rev-parse", "HEAD"],
        capture=True,
        description="Reading checkout revision",
    ).strip()
    if head != PINNED_COMMIT:
        raise BuildError(
            f"Checkout must be at pinned commit {PINNED_COMMIT}; found {head or 'unknown'}."
        )

    status = run(
        [str(git), "-C", str(checkout), "status", "--porcelain", "--untracked-files=normal"],
        capture=True,
        description="Checking for a clean checkout",
    ).strip()
    if status:
        raise BuildError(
            "Checkout must be clean before applying the patch. Commit, stash, or remove "
            f"these changes first:\n{status}"
        )


def validate_msvc(root: Path, installation_version: str = "") -> tuple[Path, str]:
    vcvars = root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        raise BuildError(f"MSVC x64 environment script is missing: {vcvars}")

    compilers = list((root / "VC" / "Tools" / "MSVC").glob("*/bin/Hostx64/x64/cl.exe"))
    if not compilers:
        raise BuildError(
            f"MSVC x64 compiler (cl.exe) is missing under: {root / 'VC' / 'Tools' / 'MSVC'}"
        )

    version = installation_version
    if not version:
        match = re.fullmatch(r"(\d+)(?:\.\d+)*", root.parent.name)
        if match:
            version = match.group(1)
    if not version:
        raise BuildError(f"Could not determine the Visual Studio version for: {root}")
    return root, version


def find_msvc() -> tuple[Path, str]:
    installer_root = absolute_path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    installer = installer_root / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    candidates: list[tuple[Path, str]] = []
    errors: list[str] = []

    if installer.is_file():
        command = [
            str(installer),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-format",
            "json",
            "-utf8",
        ]
        try:
            data = json.loads(
                run(command, capture=True, description="Locating MSVC with vswhere").lstrip(
                    "\ufeff"
                )
            )
            for instance in data:
                root = absolute_path(instance["installationPath"])
                candidates.append((root, str(instance.get("installationVersion", ""))))
        except (BuildError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"vswhere: {exc}")

    for environment_name in ("ProgramFiles", "ProgramFiles(x86)"):
        base_value = os.environ.get(environment_name)
        if not base_value:
            continue
        visual_studio = absolute_path(base_value) / "Microsoft Visual Studio"
        for root in visual_studio.glob("*/*"):
            if root.is_dir():
                candidates.append((root, ""))

    tried: set[Path] = set()
    for root, version in candidates:
        if root in tried:
            continue
        tried.add(root)
        try:
            return validate_msvc(root, version)
        except BuildError as exc:
            errors.append(str(exc))

    detail = "\n".join(f"- {error}" for error in errors)
    raise BuildError(
        "No usable Visual Studio MSVC x64 toolchain was found. Install Visual Studio "
        "2022 or later with 'Desktop development with C++'.\n" + detail
    )


def cmake_version(cmake: Path) -> tuple[tuple[int, ...], str]:
    output = run([str(cmake), "--version"], capture=True, description="Checking CMake version")
    match = re.search(r"cmake version\s+(\d+)\.(\d+)(?:\.(\d+))?", output)
    if not match:
        raise BuildError(f"Could not parse CMake version from: {cmake}\n{output.strip()}")
    numbers = tuple(int(part or 0) for part in match.groups())
    if numbers < MIN_CMAKE_VERSION:
        raise BuildError(
            f"CMake {'.'.join(map(str, numbers))} at {cmake} is too old; "
            f"version {'.'.join(map(str, MIN_CMAKE_VERSION))} or later is required."
        )
    return numbers, match.group(0)


def find_cmake(explicit: str | None, msvc_root: Path, msvc_version: str) -> tuple[Path, str]:
    if explicit:
        path = executable_path(explicit, "CMake")
        assert path is not None
        cmake_version(path)
        return path, select_generator(path, msvc_version)

    candidates: list[Path] = []
    located = shutil.which("cmake")
    if located:
        candidates.append(absolute_path(located))
    for name in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(name):
            candidates.append(absolute_path(os.environ[name]) / "CMake" / "bin" / "cmake.exe")
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(
            absolute_path(os.environ["LOCALAPPDATA"]) / "Programs" / "CMake" / "bin" / "cmake.exe"
        )
    candidates.append(
        msvc_root
        / "Common7"
        / "IDE"
        / "CommonExtensions"
        / "Microsoft"
        / "CMake"
        / "CMake"
        / "bin"
        / "cmake.exe"
    )

    tried: set[Path] = set()
    errors: list[str] = []
    for path in candidates:
        if path in tried or not path.is_file():
            continue
        tried.add(path)
        try:
            cmake_version(path)
            return path, select_generator(path, msvc_version)
        except BuildError as exc:
            errors.append(str(exc))

    detail = "\n".join(f"- {error}" for error in errors)
    raise BuildError("No usable CMake was found. Install CMake or pass --cmake PATH.\n" + detail)


def select_generator(cmake: Path, msvc_version: str) -> str:
    help_text = run([str(cmake), "--help"], capture=True, description="Listing CMake generators")
    generators = re.findall(r"^\s*\*?\s*(Visual Studio (\d+) (\d{4}))\s*=", help_text, re.MULTILINE)
    major_match = re.match(r"(\d+)", msvc_version)
    if not major_match:
        raise BuildError(
            f"Could not determine Visual Studio generator version from: {msvc_version}"
        )
    major = major_match.group(1)
    for name, generator_major, _year in generators:
        if generator_major == major:
            return name
    available = ", ".join(name for name, _major, _year in generators) or "none"
    raise BuildError(
        f"CMake at {cmake} has no generator for installed Visual Studio {msvc_version}. "
        f"Available generators: {available}."
    )


def configure_command(
    checkout: Path,
    build_dir: Path,
    cmake: Path,
    generator: str,
) -> list[str]:
    options = [
        ("CMAKE_BUILD_TYPE", "Release"),
        ("BUILD_SHARED_LIBS", "ON"),
        ("GGML_CPU", "ON"),
        ("GGML_NATIVE", "OFF"),
        ("GGML_OPENMP", "ON"),
        ("GGML_BACKEND_DL", "OFF"),
        ("GGML_CPU_ALL_VARIANTS", "OFF"),
        ("GGML_BLAS", "OFF"),
        ("GGML_CCACHE", "OFF"),
        ("GGML_CUDA", "OFF"),
        ("GGML_HIP", "OFF"),
        ("GGML_MUSA", "OFF"),
        ("GGML_VULKAN", "OFF"),
        ("GGML_SYCL", "OFF"),
        ("GGML_METAL", "OFF"),
        ("GGML_ACCELERATE", "OFF"),
        ("GGML_OPENCL", "OFF"),
        ("GGML_WEBGPU", "OFF"),
        ("GGML_OPENVINO", "OFF"),
        ("GGML_ZDNN", "OFF"),
        ("GGML_ET", "OFF"),
        ("GGML_VIRTGPU", "OFF"),
        ("GGML_RPC", "OFF"),
        ("LLAMA_BUILD_COMMON", "ON"),
        ("LLAMA_BUILD_TOOLS", "ON"),
        ("LLAMA_BUILD_SERVER", "ON"),
        ("LLAMA_BUILD_TESTS", "OFF"),
        ("LLAMA_BUILD_EXAMPLES", "OFF"),
        ("LLAMA_BUILD_APP", "OFF"),
        ("LLAMA_BUILD_UI", "OFF"),
        ("LLAMA_USE_PREBUILT_UI", "OFF"),
        ("LLAMA_CONNECT", "OFF"),
        ("LLAMA_OPENSSL", "OFF"),
        ("LLAMA_TOOLS_INSTALL", "OFF"),
        ("LLAMA_TESTS_INSTALL", "OFF"),
    ]
    command = [
        str(cmake),
        "-S",
        str(checkout),
        "-B",
        str(build_dir),
        "-G",
        generator,
        "-A",
        "x64",
    ]
    command.extend(f"-D{name}={value}" for name, value in options)
    return command


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply the pinned llama.cpp runtime-sharding patch to a clean Windows checkout, "
            "then build llama-server and llama-gguf-split as CPU-only Release binaries."
        ),
        epilog=(
            "Writes are confined to the selected checkout. The helper never invokes Ollama "
            "or changes system settings."
        ),
    )
    parser.add_argument(
        "--checkout", required=True, type=Path, help="clean llama.cpp checkout at the pinned commit"
    )
    parser.add_argument(
        "--patch", type=Path, default=DEFAULT_PATCH, help="path to llama-cpp-sharding.patch"
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        help=f"build directory inside the checkout (default: {DEFAULT_BUILD_DIR})",
    )
    parser.add_argument(
        "--cmake", help="CMake executable (otherwise detected on PATH or with Visual Studio)"
    )
    parser.add_argument(
        "--jobs",
        type=positive_int,
        help="parallel MSBuild job count (default: CMake/MSBuild choice)",
    )
    return parser.parse_args(argv)


def build(args: argparse.Namespace) -> None:
    if sys.platform != "win32":
        raise BuildError("This helper supports Windows with CMake and MSVC only.")

    checkout = absolute_path(args.checkout)
    patch = absolute_path(args.patch)
    build_dir = (
        absolute_path(args.build_dir, checkout) if args.build_dir else checkout / DEFAULT_BUILD_DIR
    )
    reject_protected_destination(checkout, "checkout")
    reject_protected_destination(build_dir, "build directory")
    if not is_within(build_dir, checkout) or same_path(build_dir, checkout):
        raise BuildError(f"Build directory must be a subdirectory of the checkout: {build_dir}")

    git = executable_path(None, "git")
    if git is None:
        raise BuildError("Git was not found on PATH. Install Git for Windows and retry.")

    validate_patch(patch)
    validate_checkout(checkout, git)
    run(
        [str(git), "-C", str(checkout), "apply", "--check", str(patch)],
        description="Checking patch applicability",
    )

    msvc_root, msvc_version = find_msvc()
    cmake, generator = find_cmake(args.cmake, msvc_root, msvc_version)
    print(f"MSVC: {msvc_root} ({msvc_version}, cl.exe for x64)", flush=True)
    print(f"CMake: {cmake}", flush=True)
    print(f"Generator: {generator} (x64)", flush=True)

    if build_dir.exists():
        if not build_dir.is_dir():
            raise BuildError(f"Build path exists but is not a directory: {build_dir}")
        if any(build_dir.iterdir()):
            raise BuildError(
                f"Build directory must be empty for a reproducible configure: {build_dir}. "
                "Choose a new --build-dir or remove the old build directory yourself."
            )
    else:
        try:
            build_dir.mkdir(parents=True)
        except OSError as exc:
            raise BuildError(f"Could not create build directory {build_dir}: {exc}") from exc

    run(
        [str(git), "-C", str(checkout), "apply", str(patch)],
        description="Applying runtime-sharding patch",
    )

    run(
        configure_command(checkout, build_dir, cmake, generator),
        description="Configuring CPU-only Release build",
    )
    command = [
        str(cmake),
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        *TARGETS,
    ]
    if args.jobs is not None:
        command.extend(["--parallel", str(args.jobs)])
    run(command, description="Building llama-server and llama-gguf-split")

    for target in TARGETS:
        artifact = build_dir / "bin" / "Release" / f"{target}.exe"
        if not artifact.is_file():
            raise BuildError(f"Build completed but expected artifact is missing: {artifact}")
        print(f"Built: {artifact}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build(args)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "No automatic rollback is performed; inspect the checkout before retrying.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"error: filesystem operation failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted; the checkout may remain patched.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
