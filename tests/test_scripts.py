# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import argparse
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from literesident.api import create_app
from literesident.main import build_parser
from literesident.models.registry import ModelRegistry, ModelSpec
from literesident.telemetry import TelemetryService
from scripts import launch_chat
from scripts.benchmark import apply_tuning_overrides, resolve_cpu_threads
from scripts.benchmark import main as benchmark_main
from scripts.create_ollama_model import build_modelfile, main
from tests.fakes import FakeResident

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "src" / "literesident" / "ui"


def test_cli_parser_supports_serve_chat_status_and_models():
    parser = build_parser()
    assert parser.parse_args(["serve", "--port", "8123"]).command == "serve"
    assert parser.parse_args(["chat", "--prompt", "Hello"]).prompt == "Hello"
    assert parser.parse_args(["status"]).command == "status"
    assert parser.parse_args(["models"]).command == "models"


def test_modelfile_from_installed_source_has_cpu_guard_defaults():
    content = build_modelfile(source="qwen3.5:4b", gguf=None, context_tokens=4096)
    assert content.startswith("FROM qwen3.5:4b")
    assert "PARAMETER num_ctx 4096" in content
    assert "PARAMETER num_gpu 0" in content
    assert "PARAMETER num_thread 16" in content
    assert "SYSTEM" in content


def test_modelfile_from_local_gguf_quotes_path(tmp_path: Path):
    gguf = tmp_path / "tiny.gguf"
    gguf.write_bytes(b"GGUF")
    content = build_modelfile(source=None, gguf=gguf, context_tokens=2048)
    assert f'FROM "{gguf.as_posix()}"' in content
    assert "PARAMETER num_ctx 2048" in content


def test_qwen38_modelfile_uses_cpu_speed_defaults():
    content = build_modelfile(
        source="hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL",
        gguf=None,
        context_tokens=4096,
        num_thread=16,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
    )
    assert content.startswith("FROM hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL")
    assert "PARAMETER num_gpu 0" in content
    assert "PARAMETER num_thread 16" in content
    assert "PARAMETER temperature 0.7" in content
    assert "PARAMETER top_p 0.8" in content


def test_create_model_command_is_dry_run_by_default(capsys):
    result = main(["--source", "qwen3.5:4b", "--name", "test-resident"])
    captured = capsys.readouterr()
    assert result == 0
    assert "Dry-run command:" in captured.out
    assert "Nothing was changed" in captured.out


def test_create_model_command_defaults_to_qwen38_alias(capsys):
    result = main(["--source", "qwen3.5:4b"])
    captured = capsys.readouterr()
    assert result == 0
    assert "ollama create qwen38-27b-cpu" in captured.out


def test_create_model_command_rejects_missing_gguf(tmp_path: Path):
    missing = tmp_path / "missing.gguf"
    try:
        main(["--gguf", str(missing)])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("expected argparse to reject the missing GGUF")


def test_benchmark_rejects_invalid_thread_count():
    with pytest.raises(SystemExit) as exc:
        benchmark_main(["--threads", "0"])
    assert exc.value.code == 2


def resolve(args_threads, model_name, cpu_threads, settings):
    settings.resident_model.model_name = model_name
    registry = ModelRegistry({model_name: ModelSpec(name=model_name, cpu_threads=cpu_threads)})
    return registry, resolve_cpu_threads(
        argparse.Namespace(threads=args_threads), settings, registry
    )


def tune(model_name, settings, overrides, **pins):
    settings.resident_model.model_name = model_name
    registry = ModelRegistry({model_name: ModelSpec(name=model_name, **pins)})
    apply_tuning_overrides(
        argparse.Namespace(
            batch_size=overrides.get("batch_size"),
            ubatch_size=overrides.get("ubatch_size"),
            threads_batch=overrides.get("threads_batch"),
            flash_attn=overrides.get("flash_attn"),
        ),
        settings,
        registry,
    )
    return registry.get(model_name)


def test_benchmark_tuning_overrides_pin_the_profile_for_one_run(settings):
    spec = tune(
        "test-model",
        settings,
        {"batch_size": 4096, "flash_attn": "off"},
        batch_size=2048,
        ubatch_size=512,
    )
    assert (spec.batch_size, spec.flash_attn) == (4096, "off")
    # a knob the run does not name keeps whatever the profile pinned
    assert spec.ubatch_size == 512


def test_benchmark_without_tuning_flags_leaves_the_profile_pins_untouched(settings):
    spec = tune("test-model", settings, {}, batch_size=2048, batch_threads=4)
    assert (spec.batch_size, spec.batch_threads) == (2048, 4)


@pytest.mark.parametrize("flag", ["--threads-batch", "--batch-size", "--ubatch-size"])
def test_benchmark_rejects_a_non_positive_batch_setting(flag):
    with pytest.raises(SystemExit) as exc:
        benchmark_main([flag, "0"])
    assert exc.value.code == 2


def test_benchmark_rejects_a_physical_batch_larger_than_the_logical_one():
    with pytest.raises(SystemExit) as exc:
        benchmark_main(["--batch-size", "128", "--ubatch-size", "512"])
    assert exc.value.code == 2


def test_benchmark_rejects_a_flash_attn_mode_the_runtime_does_not_offer():
    with pytest.raises(SystemExit) as exc:
        benchmark_main(["--flash-attn", "sometimes"])
    assert exc.value.code == 2


def test_benchmark_prefers_the_profile_thread_pin_over_the_global_setting(settings):
    assert settings.hardware.cpu_threads == 16
    _, threads = resolve(None, "qwen4-35b-a3b-cpu", 10, settings)
    assert threads == 10
    # A per-run resolution must not leak into the shared settings object.
    assert settings.hardware.cpu_threads == 16


def test_benchmark_explicit_threads_override_a_profile_pin(settings):
    registry, threads = resolve(14, "qwen4-35b-a3b-cpu", 10, settings)
    assert threads == 14
    assert registry.get("qwen4-35b-a3b-cpu").cpu_threads == 14
    assert settings.hardware.cpu_threads == 14


def test_benchmark_without_a_pin_or_flag_uses_the_global_thread_count(settings):
    _, threads = resolve(None, "qwen38-27b-cpu", None, settings)
    assert threads == 16


def ui_asset_table(html: str, statuses: dict[str, int]):
    def fake_get(url: str, timeout: float = 1.5) -> tuple[int, str]:
        path = urlsplit(url).path
        if path == "/":
            return 200, html
        status = statuses.get(path, 200)
        return status, "" if status == 200 else "gone"

    return fake_get


def test_page_asset_paths_keeps_only_what_the_browser_fetches_alone():
    """A download anchor and a data: favicon are not paint-blocking assets."""
    html = (
        '<link rel="stylesheet" href="/app.css">'
        '<link rel="icon" href="data:,">'
        '<script src="/app.js"></script>'
        '<script src="https://cdn.example/vendor.js"></script>'
        '<a href="/connect-a-model.md" download>guide</a>'
        '<script src="/app.js"></script>'
    )
    assert launch_chat.page_asset_paths(html) == ["/app.css", "/app.js"]


def test_broken_assets_names_the_file_a_stale_server_cannot_serve(monkeypatch):
    html = '<link rel="stylesheet" href="/app.css"><script src="/app.js"></script>'
    monkeypatch.setattr(launch_chat, "_get", ui_asset_table(html, {"/app.js": 404}))
    assert launch_chat.broken_assets(7777) == ["/app.js"]


def test_broken_assets_stays_quiet_for_a_page_that_needs_no_external_file(monkeypatch):
    """An older build with an inline script is consistent, so opening it is not a fault."""
    monkeypatch.setattr(launch_chat, "_get", ui_asset_table("<script>const a = 1;</script>", {}))
    assert launch_chat.broken_assets(7777) == []


def test_broken_assets_survives_a_dead_port(monkeypatch):
    def refuse(url: str, timeout: float = 1.5) -> tuple[int, str]:
        raise URLError("connection refused")

    monkeypatch.setattr(launch_chat, "_get", refuse)
    assert launch_chat.broken_assets(7777) == []


def test_venv_launcher_names_the_console_script_this_platform_writes(monkeypatch, tmp_path: Path):
    """The README and the stale-server message both print this path, so it must be the real one."""
    monkeypatch.setattr(launch_chat.os, "name", "nt")
    assert launch_chat.venv_launcher(tmp_path) == (
        tmp_path / ".venv" / "Scripts" / "literesident.exe"
    )
    monkeypatch.setattr(launch_chat.os, "name", "posix")
    assert launch_chat.venv_launcher(tmp_path) == tmp_path / ".venv" / "bin" / "literesident"


def test_shipped_page_only_loads_assets_the_app_actually_serves(settings, tmp_path: Path):
    """The exact mismatch that renders the UI blank: new HTML, a process without the route."""
    settings.paths.logs_dir = tmp_path / "logs"
    settings.paths.indexes_dir = tmp_path / "indexes"
    settings.paths.cache_dir = tmp_path / "cache"
    settings.paths.knowledge_dir = tmp_path / "knowledge"
    app = create_app(settings, resident=FakeResident(), telemetry=TelemetryService(settings))
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")
    paths = launch_chat.page_asset_paths(html)
    assert paths == ["/app.css", "/app.js"], "assets stay external so the CSP needs no inline"
    with TestClient(app) as client:
        for path in paths:
            assert client.get(path).status_code == 200, path
        assert client.get("/connect-a-model.md").status_code == 200
