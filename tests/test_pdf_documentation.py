# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""The PDF documentation builder must escape, plan, and never fetch or install anything."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import build_pdf_documentation as pdf


def test_model_style_markup_cannot_survive_the_renderer(tmp_path: Path) -> None:
    page = tmp_path / "unsafe.md"
    page.write_text(
        "# T\n\n<script>alert(1)</script>\n\n<img src=x onerror=boot()>\n\n"
        "```\n<script>in a fence</script>\n```\n",
        encoding="utf-8",
    )
    body = pdf.render_markdown(page.read_text(encoding="utf-8"))
    assert "<script>" not in body
    assert "<img" not in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "&lt;script&gt;in a fence&lt;/script&gt;" in body
    assert "<h1>T</h1>" in body
    assert "<pre><code>" in body


def test_a_whole_line_html_comment_never_reaches_the_page() -> None:
    source = (
        "<!-- This project is developed by Dr. Ferdin Joe John Joseph. Contact him through\n"
        "     email: ferdinjoe@gmail.com for any enquiry. -->\n\n"
        "# T\n\nafter\n"
    )
    body = pdf.render_markdown(source)
    assert "Ferdin" not in body
    assert "-->" not in body
    assert "<h1>T</h1>" in body
    assert "<p>after</p>" in body


def test_an_unclosed_comment_stays_escaped_text() -> None:
    filler = "\n".join(f"line {index}" for index in range(pdf._COMMENT_SCAN_LIMIT + 3))
    body = pdf.render_markdown(f"<!-- never closed\n\n{filler}\n")
    assert "&lt;!-- never closed" in body
    assert "<!-- never closed" not in body


def test_a_comment_inside_a_fence_stays_literal() -> None:
    body = pdf.render_markdown("```\n<!-- fenced -->\n```\n")
    assert "&lt;!-- fenced --&gt;" in body


def test_inline_rules_add_only_the_tags_this_file_writes() -> None:
    body = pdf.render_inline("**bold** and `code` and *em* and [x](https://example.com/a)")
    assert body == (
        "<strong>bold</strong> and <code>code</code> and <em>em</em> and "
        '<a href="https://example.com/a">x</a>'
    )
    assert pdf.render_inline('a "quoted" <tag>') == "a &quot;quoted&quot; &lt;tag&gt;"


def test_tables_and_lists_round_trip() -> None:
    markdown = (
        "| a | b |\n| --- | --- |\n| 1 | <2> |\n\n- one\n- two\n\n1. first\n2. second\n"
    )
    body = pdf.render_markdown(markdown)
    assert "<thead><tr><th>a</th><th>b</th></tr></thead>" in body
    assert "<td>&lt;2&gt;</td>" in body
    assert "<ul><li>one</li><li>two</li></ul>" in body
    assert "<ol><li>first</li><li>second</li></ol>" in body


def test_document_gets_a_cover_and_one_chapter_per_source(tmp_path: Path) -> None:
    first = tmp_path / "alpha.md"
    second = tmp_path / "beta_notes.md"
    first.write_text("# Alpha\n\nbody one\n", encoding="utf-8")
    second.write_text("# Beta\n\nbody two\n", encoding="utf-8")
    document = pdf.render_document([first, second], title="Doc", generated_on="2026-12-12")
    assert document.count('<section class="chapter"') == 2
    assert "body one" in document and "body two" in document
    assert '<a href="#alpha">Alpha</a>' in document
    assert "generated 2026-12-12" in document
    assert "size: A4" in document
    assert document.count("Dr. Ferdin Joe John Joseph") == 1, "the cover carries it once"
    assert "ferdinjoe@gmail.com" in document


def test_readme_leads_the_collected_sources(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# top\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "zeta.md").write_text("# z\n", encoding="utf-8")
    (docs / "alpha.md").write_text("# a\n", encoding="utf-8")
    collected = pdf.collect_sources([], docs, include_readme=True)
    assert [path.name for path in collected] == ["README.md", "alpha.md", "zeta.md"]
    assert [path.name for path in pdf.collect_sources([], docs, include_readme=False)] == [
        "alpha.md",
        "zeta.md",
    ]


def test_browser_lookup_only_ever_returns_an_installed_file(tmp_path: Path) -> None:
    assert pdf.find_browser(tmp_path / "not-here.exe") is None
    posix = [candidate.as_posix() for candidate in pdf.BROWSER_CANDIDATES]
    assert any(name.startswith("C:/") for name in posix), "Windows Edge and Chrome are covered"
    assert any(name.startswith("/usr/bin/") for name in posix), "Linux hosts need the same lookup"
    assert any(name.startswith("/Applications/") for name in posix), "macOS Chrome is covered"
    assert all(candidate.name for candidate in pdf.BROWSER_CANDIDATES)


def test_print_command_targets_a_local_file_uri_and_a_scratch_profile(tmp_path: Path) -> None:
    browser = tmp_path / "browser.exe"
    command = pdf.print_command(browser, tmp_path / "d.html", tmp_path / "out.pdf", tmp_path / "p")
    assert command[0] == str(browser)
    assert "--headless=new" in command
    assert any(part.startswith("--user-data-dir=") for part in command)
    assert any(part.startswith("--print-to-pdf=") for part in command)
    assert command[-1].startswith("file:///")
    assert not any("http" in part for part in command), "the renderer must not fetch anything"


def test_dry_run_writes_nothing_and_reports_the_plan(tmp_path: Path, monkeypatch, capsys) -> None:
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n\nsome <b>text</b>\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pdf, "find_browser", lambda _explicit: None)
    code = pdf.main(["--source", str(source), "--output", "out.pdf"])
    printed = capsys.readouterr().out
    assert code == 0
    assert "Dry run" in printed
    assert "guide.md" in printed
    assert "would stop here" in printed or "no browser" in printed.lower()
    assert not (tmp_path / "out.pdf").exists()


def test_missing_sources_fail_rather_than_emit_an_empty_pdf(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    code = pdf.main(["--docs-dir", str(tmp_path / "nowhere"), "--no-readme"])
    assert code == 1
    assert "No Markdown sources" in capsys.readouterr().out


def test_build_stops_honestly_when_no_browser_is_installed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    source = tmp_path / "guide.md"
    source.write_text("# Guide\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pdf, "find_browser", lambda _explicit: None)
    code = pdf.main(["--source", str(source), "--output", "out.pdf", "--build"])
    assert code == 1
    assert "installed" in capsys.readouterr().out
    assert not (tmp_path / "out.pdf").exists()


@pytest.mark.parametrize("renderer", [pdf.render_markdown, pdf.render_inline])
def test_both_render_paths_escape_before_tagging(renderer) -> None:
    body = renderer("<b>x</b>")
    assert "<b>x</b>" not in body
    assert "&lt;b&gt;x&lt;/b&gt;" in body
