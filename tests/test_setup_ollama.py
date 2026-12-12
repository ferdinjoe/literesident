# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

import pytest

from scripts import setup_ollama as setup


def test_sources_cover_every_registry_model_in_order():
    sources = setup.load_sources()
    assert [spec.name for spec in sources] == [
        "qwen3.5:4b",
        "qwen38-27b-cpu",
        "qwen2.5-coder:14b",
        "qwen2.5-coder:7b",
        "mashriram/sarvam-1:latest",
        "mistral:7b",
        "gemma4:e4b",
        "qwen3:14b",
        "phi4-mini:latest",
        "qwen2.5:14b",
        "llama3.1:8b-instruct-q6",
        "qwen4-35b-a3b-cpu",
        "nemotron-mini:4b",
        "deepseek-r1:14b",
        "gpt-oss:20b",
        "param2-17b-a2-4b-cpu",
        "twil-8b-cpu",
    ]
    by_name = {spec.name: spec for spec in sources}
    assert by_name["qwen38-27b-cpu"].source == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    assert by_name["qwen38-27b-cpu"].imported_gguf
    assert not by_name["qwen3.5:4b"].imported_gguf
    assert by_name["qwen4-35b-a3b-cpu"].context_tokens == 32768
    assert by_name["qwen4-35b-a3b-cpu"].cpu_threads == 10
    assert by_name["param2-17b-a2-4b-cpu"].source == (
        "hf.co/militresearch/Param2-17B-A2.4B-Thinking-GGUF:Q4_K_M"
    )


def test_select_sources_filters_and_rejects_unknown_names():
    sources = setup.load_sources()
    selected = setup.select_sources(sources, "qwen3:14b,qwen3.5:4b")
    assert [spec.name for spec in selected] == ["qwen3.5:4b", "qwen3:14b"]
    with pytest.raises(SystemExit, match="unknown model"):
        setup.select_sources(sources, "qwen3:14b,no-such-model:1b")


def test_install_plan_matches_the_platform():
    assert setup.install_plan("win32")[0][:5] == [
        "winget",
        "install",
        "-e",
        "--id",
        "Ollama.Ollama",
    ]
    assert setup.install_plan("darwin") == [["brew", "install", "ollama"]]
    assert "install.sh" in setup.install_plan("linux")[0][-1]
    with pytest.raises(SystemExit, match="winget"):
        setup.install_plan("win32", has_winget=False)
    with pytest.raises(SystemExit, match="Homebrew"):
        setup.install_plan("darwin", has_brew=False)


def test_create_command_uses_the_profile_values():
    spec = next(spec for spec in setup.load_sources() if spec.name == "qwen4-35b-a3b-cpu")
    command = setup.create_command(spec, threads=16, python="python")
    assert command[1].endswith("create_ollama_model.py")
    assert command[command.index("--name") + 1] == "qwen4-35b-a3b-cpu"
    assert command[command.index("--context") + 1] == "32768"
    assert command[command.index("--threads") + 1] == "10"
    assert command[-1] == "--apply"


def test_dry_run_prints_commands_without_running_anything(monkeypatch, capsys):
    def boom():
        raise AssertionError("dry run must not touch Ollama")

    monkeypatch.setattr(setup, "find_ollama", lambda: None)
    monkeypatch.setattr(setup, "run_command", boom)
    assert setup.main(["--dry-run", "--skip-install"]) == 0
    output = capsys.readouterr().out
    assert "ollama pull hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL" in output
    assert "ollama pull qwen3:14b" in output
    assert "create_ollama_model.py" in output
    assert "[install]" not in output


def test_imported_gguf_is_pulled_then_created(monkeypatch):
    commands = []
    monkeypatch.setattr(setup, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(setup, "server_ready", lambda: True)
    monkeypatch.setattr(setup, "run_command", lambda command: commands.append(command) or 0)

    assert setup.main(["--models", "qwen38-27b-cpu", "--skip-install"]) == 0
    assert commands[0] == ["ollama", "pull", "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"]
    assert commands[1][1].endswith("create_ollama_model.py")
    assert "--apply" in commands[1]
    assert len(commands) == 2


def test_failed_pull_is_reported_and_skips_create(monkeypatch, capsys):
    commands = []
    monkeypatch.setattr(setup, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(setup, "server_ready", lambda: True)
    monkeypatch.setattr(setup, "run_command", lambda command: commands.append(command) or 1)

    assert setup.main(["--models", "qwen4-35b-a3b-cpu", "--skip-install"]) == 1
    assert commands == [["ollama", "pull", "hf.co/unsloth/Qwen4-35B-A3B-GGUF:UD-IQ2_XXS"]]
    assert "Failed: qwen4-35b-a3b-cpu" in capsys.readouterr().err


def test_no_create_pulls_only(monkeypatch):
    commands = []
    monkeypatch.setattr(setup, "find_ollama", lambda: "ollama")
    monkeypatch.setattr(setup, "server_ready", lambda: True)
    monkeypatch.setattr(setup, "run_command", lambda command: commands.append(command) or 0)

    assert setup.main(["--models", "qwen38-27b-cpu", "--skip-install", "--no-create"]) == 0
    assert commands == [["ollama", "pull", "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"]]


def test_missing_ollama_fails_honestly_with_skip_install(monkeypatch, capsys):
    monkeypatch.setattr(setup, "find_ollama", lambda: None)
    assert setup.main(["--models", "qwen3:14b", "--skip-install"]) == 1
    assert "ollama was not found" in capsys.readouterr().err
