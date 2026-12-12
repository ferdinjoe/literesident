# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""The watermark is a standing policy over new files, not a one-time edit.

Every rule the tool uses lives in ``scripts/apply_watermark.py``, so these tests
hold the tree to that module rather than to a second copy of the same lists.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts import apply_watermark as watermark

ROOT = Path(__file__).resolve().parents[1]
SENTENCE = watermark.SENTENCE
MARK = watermark.MARK


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def _plain(text: str) -> str:
    """Strip the comment tokens each file type wraps the sentence in, then collapse runs."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        stripped = re.sub(r"^(#|//|rem\b|/\*|<!--)\s*", "", stripped)
        stripped = re.sub(r"(?:\*/|-->)\s*$", "", stripped)
        lines.append(stripped)
    return " ".join(" ".join(lines).split())


def _actions(root: Path) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}
    for path in watermark.discover(root):
        action, detail = watermark.plan(path, root)
        buckets.setdefault(action, []).append(f"{path.relative_to(root).as_posix()} ({detail})")
    return buckets


def test_no_source_file_in_the_tree_lacks_the_watermark():
    buckets = _actions(ROOT)
    gaps = [*buckets.get("stamp", []), *buckets.get("unmapped", [])]
    assert gaps == [], "run scripts/apply_watermark.py --apply, or add a COMMENT_STYLES entry"


def test_every_watermarked_file_keeps_the_exact_wording():
    checked = 0
    for path in watermark.discover(ROOT):
        if watermark.plan(path, ROOT)[0] != "already":
            continue
        checked += 1
        assert SENTENCE in _plain(_text(path)), path.relative_to(ROOT).as_posix()
    assert checked > 120, f"only {checked} files carry the mark, so the walk is broken"


def test_generated_and_third_party_files_stay_outside_the_policy():
    for name in (
        "data/logs/requests.jsonl",
        "data/knowledge/knowledge.sqlite3",
        "native/bin/llama-server.exe",
        "examples/rolling_memory/transcript.jsonl",
        "capability_packs/.gitkeep",
    ):
        path = ROOT / name
        if not path.exists():
            continue
        assert watermark.plan(path, ROOT)[0] == "exempt", name


def test_chat_templates_stay_free_of_any_watermark():
    """Prompt files are tokenised as-is, so an attribution line there reaches the model."""
    for path in (ROOT / "src" / "literesident" / "chat_templates").rglob("*"):
        if path.is_file():
            assert MARK not in _text(path), path.name


@pytest.mark.parametrize(
    ("name", "source", "style"),
    [
        ("module.py", '"""Docs."""\n\nVALUE = 1\n', watermark.HASH),
        ("run.py", "#!/usr/bin/env python\nprint(1)\n", watermark.HASH),
        ("notes.md", "# Notes\n", watermark.MARKDOWN),
        ("page.html", "<!doctype html>\n<html></html>\n", watermark.HTML),
        ("app.css", "body { color: red; }\n", watermark.CSS),
        ("client.js", "const a = 1;\n", watermark.SLASH),
        ("step.bat", "@echo off\r\necho hi\r\n", watermark.REM),
        ("a.patch", "diff --git a/x b/x\n", watermark.HASH),
    ],
)
def test_the_comment_lands_where_that_file_type_still_parses(
    tmp_path: Path, name: str, source: str, style: str
) -> None:
    path = tmp_path / name
    path.write_bytes(source.encode("utf-8"))
    assert watermark.stamp(path, tmp_path) == style
    body = _text(path)
    lines = body.splitlines()
    block = set(watermark.comment_lines(style))
    assert any(MARK in line for line in lines[:2]), body
    assert [line for line in lines if line.strip() and line not in block] == [
        line for line in source.rstrip().splitlines() if line.strip()
    ]
    assert watermark.stamp(path, tmp_path) == "already", "a second pass would duplicate it"
    assert _text(path) == body, "the second pass must leave the bytes alone"


def test_a_shebang_and_a_doctype_keep_their_first_line(tmp_path: Path) -> None:
    script = tmp_path / "hook.sh"
    script.write_bytes(b"#!/bin/sh\necho hi\n")
    assert watermark.stamp(script, tmp_path) == watermark.HASH
    assert _text(script).startswith("#!/bin/sh\n# This project")

    page = tmp_path / "index.html"
    page.write_bytes(b"<!doctype html>\n<html></html>\n")
    assert watermark.stamp(page, tmp_path) == watermark.HTML
    assert _text(page).startswith("<!doctype html>\n<!-- This project")


def test_crlf_and_a_byte_order_mark_survive_stamping(tmp_path: Path) -> None:
    batch = tmp_path / "run.bat"
    batch.write_bytes(b"@echo off\r\necho hi\r\n")
    watermark.stamp(batch, tmp_path)
    raw = batch.read_bytes().decode("utf-8")
    assert raw.splitlines()[1].startswith("rem  This project")
    assert raw.count("\n") == raw.count("\r\n"), "a lone LF hides labels from cmd.exe"

    toml = tmp_path / "proj.toml"
    toml.write_bytes(b"\xef\xbb\xbftitle = 'x'\n")
    watermark.stamp(toml, tmp_path)
    assert toml.read_bytes().startswith(b"\xef\xbb\xbf# This project")
    assert "\ufeff" not in toml.read_text(encoding="utf-8")[1:]


def test_an_unmapped_type_is_reported_instead_of_written(tmp_path: Path) -> None:
    odd = tmp_path / "notes.qqq"
    odd.write_bytes(b"hello\n")
    action, detail = watermark.plan(odd, tmp_path)
    assert action == "unmapped"
    assert "no comment syntax" in detail
    with pytest.raises(ValueError, match="no comment syntax"):
        watermark.stamp(odd, tmp_path)
    assert odd.read_bytes() == b"hello\n"


def test_an_exempt_file_cannot_be_stamped_even_when_asked(tmp_path: Path) -> None:
    blob = tmp_path / "data" / "runs.json"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b'{"rows": 1}\n')
    assert watermark.plan(blob, tmp_path)[0] == "exempt"
    with pytest.raises(ValueError, match="exempt"):
        watermark.stamp(blob, tmp_path)
    assert blob.read_bytes() == b'{"rows": 1}\n'


def test_the_plan_is_the_default_and_check_names_the_offender(tmp_path: Path, capsys) -> None:
    fresh = tmp_path / "late.py"
    fresh.write_bytes(b"X = 1\n")

    assert watermark.main([], root=tmp_path) == 0
    assert "would stamp" in capsys.readouterr().out
    assert fresh.read_bytes() == b"X = 1\n"

    assert watermark.main(["--check"], root=tmp_path) == 1
    assert "late.py" in capsys.readouterr().out
    assert fresh.read_bytes() == b"X = 1\n"

    assert watermark.main(["--apply"], root=tmp_path) == 0
    assert MARK in _text(fresh)
    assert watermark.main(["--check"], root=tmp_path) == 0


def test_the_standing_rule_is_documented() -> None:
    guide = ROOT / "AGENTS.md"
    hook = ROOT / ".githooks" / "pre-commit"
    assert guide.is_file() and hook.is_file()
    assert MARK in _text(guide) and MARK in _text(hook)
    for phrase in ("scripts/apply_watermark.py", "core.hooksPath", "ferdinjoe@gmail.com"):
        assert phrase in _text(guide), phrase
    assert "apply_watermark.py" in _text(hook)
    assert hook.read_text(encoding="utf-8").startswith("#!/bin/sh")
