from pathlib import Path

import pytest

from literesident.main import build_parser
from scripts.benchmark import main as benchmark_main
from scripts.create_ollama_model import build_modelfile, main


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
