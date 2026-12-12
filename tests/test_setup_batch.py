# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Guarantees the one-line Windows setup batch stays runnable and non-destructive.

cmd.exe cannot be driven from the offline test suite, so these tests check the file
at byte level: the line endings a batch parser needs, the tokens that break a batch
silently, and the claim that nothing installs until the operator passes --apply.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "setup_all.bat"
SCRIPT_TOKEN = re.compile(r"scripts\\([A-Za-z_][A-Za-z0-9_]*\.py)")
LABEL_TOKEN = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)\s*$")
TARGET_TOKEN = re.compile(r"(?:goto|call)\s+:(\w+)")


@pytest.fixture(scope="module")
def batch_text() -> str:
    return BATCH.read_bytes().decode("utf-8")


@pytest.fixture(scope="module")
def batch_lines(batch_text: str) -> list[str]:
    return batch_text.split("\r\n")


def test_batch_needs_carriage_returns_in_every_line(batch_text: str):
    """A lone LF hides labels from cmd.exe, so GOTO silently runs the wrong line."""
    assert BATCH.is_file(), "setup_all.bat must sit in the repository root"
    assert not re.search(r"(?<!\r)\n", batch_text), "every line ending must be CRLF"


def test_batch_avoids_the_token_delayed_expansion_consumes(batch_text: str):
    assert "enabledelayedexpansion" in batch_text
    assert "!" not in batch_text


def test_batch_keeps_the_x86_variable_out_of_a_block(batch_lines: list[str]):
    """cmd.exe closes a parenthesised block at the first ) in ProgramFiles(x86)."""
    for line in batch_lines:
        if "(x86)" in line:
            assert line.lstrip().lower().startswith("set "), line


def test_every_jump_target_has_a_label(batch_lines: list[str]):
    labels = {match.group(1) for line in batch_lines if (match := LABEL_TOKEN.match(line.strip()))}
    targets = {x for line in batch_lines for x in TARGET_TOKEN.findall(line)}
    assert targets - labels == {"eof"}
    assert labels - targets == set(), f"unreachable labels: {sorted(labels - targets)}"


def test_batch_calls_only_scripts_that_exist(batch_text: str):
    referenced = set(SCRIPT_TOKEN.findall(batch_text))
    assert referenced, "the setup batch is expected to drive scripts/ helpers"
    missing = {name for name in referenced if not (ROOT / "scripts" / name).is_file()}
    assert missing == set()


def test_batch_pins_the_commit_the_builder_requires(batch_text: str):
    from scripts.build_sharded_llama_cpp import PINNED_COMMIT

    match = re.search(r'set "PINNED=([0-9a-f]{40})"', batch_text)
    assert match is not None
    assert match.group(1) == PINNED_COMMIT


def test_batch_clones_the_repository_the_readme_documents(batch_text: str):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r'set "LLAMA_REPO=(\S+)"', batch_text)
    assert match is not None
    assert f"git clone {match.group(1)}" in readme


def test_batch_checks_the_binaries_the_runtime_uses(batch_lines: list[str], batch_text: str):
    settings = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    configured_server = re.search(r"executable: (\S*llama-server\.exe)", settings).group(1)
    declared = {
        match.group(1): match.group(2)
        for line in batch_lines
        if (match := re.match(r'set "([A-Z_]+)=%ROOT%(.+?)"', line.strip()))
    }
    assert declared["SERVER_EXE"].replace("\\", "/") == configured_server

    splitter_default = re.search(
        r'"--splitter", default="([^"]+)"',
        (ROOT / "scripts" / "generate_runtime_shards.py").read_text(encoding="utf-8"),
    ).group(1)
    assert splitter_default in batch_text.replace("\\", "/")


def test_batch_resolves_interpreters_before_it_invokes_one(batch_lines: list[str]):
    """A double-clicked batch gets the system PATH only, so bare python must never run."""
    bare_invocation = re.compile(r"(?<![A-Za-z0-9_%.])(python|py)(\.exe)?\s+\S")
    probes = {index for index, line in enumerate(batch_lines) if line.strip().startswith("where ")}
    offenders = []
    for index, line in enumerate(batch_lines):
        stripped = line.strip()
        if not bare_invocation.search(stripped):
            continue
        if stripped.lower().startswith(("rem ", "echo")):
            continue
        if "%VENV_PY%" in line or "LITERESIDENT_PYTHON" in line:
            continue
        if stripped.startswith("where "):
            continue
        # Adopting a PATH launcher is allowed, but only one a line just above probed for.
        assigns_launcher = re.search(r'set "BASE_PY=', stripped) is not None
        if assigns_launcher and probes & {index - 1, index - 2}:
            continue
        offenders.append((index + 1, stripped))
    assert offenders == []
    assert "%LOCALAPPDATA%\\Programs\\Python\\" in "\r\n".join(batch_lines)


def test_plan_is_the_default_and_apply_is_required(batch_text: str, batch_lines: list[str]):
    assert re.search(r'set "MODE=plan"', batch_text)
    assert 'if /i "%ARG%"=="--apply" set "MODE=apply"' in batch_text
    runner = batch_lines.index("set \"CMD=%*\"")
    assert batch_lines[runner + 3].strip() == "call %CMD%"
    assert batch_lines[runner + 2].strip() == 'if "%MODE%"=="plan" exit /b 0'


def test_state_free_previews_are_the_only_direct_script_calls(batch_lines: list[str]):
    direct = [
        line.strip()
        for line in batch_lines
        if SCRIPT_TOKEN.search(line)
        and ":run " not in line
        and not line.lstrip().lower().startswith("rem ")
    ]
    assert direct, "the plan preview should be printed without the runner"
    for line in direct:
        assert "--dry-run" in line
        assert '"%MODE%"=="apply"' in line, line


def test_batch_instead_of_deleting_it_reports_a_skip(batch_text: str):
    assert not re.search(r"(?i)\b(rmdir|rd /s|del |erase |remove-item|rm -)\b", batch_text)
    assert batch_text.count("[skip]") >= 4


def test_documented_flags_are_parsed(batch_text: str):
    flags = (
        "--apply",
        "--plan",
        "--yes",
        "--skip-native",
        "--port",
        "--pull",
        "--shards",
        "--help",
    )
    for flag in flags:
        assert f'"{flag}"' in batch_text, f"{flag} is advertised but never parsed"


def test_readme_documents_the_one_line_command():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "setup_all.bat --apply" in readme
    assert "setup_all.bat --help" in readme
