# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""The README table of contents is a hand-maintained list, so it gets a guard."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"(##|###) (.+)")
ENTRY = re.compile(r"(-|  -) \[(.+)\]\(#(.+?)\)$")
INLINE_LINK = re.compile(r"\[[^\]]*\]\(#([^)]+)\)")


def _readme_lines() -> list[str]:
    return (ROOT / "README.md").read_text(encoding="utf-8").splitlines()


def _github_slug(title: str, occurrence: int) -> str:
    stripped = re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")
    return stripped if occurrence == 0 else f"{stripped}-{occurrence}"


def _headings(lines: list[str]) -> list[tuple[str, str]]:
    inside_fence = False
    found: list[tuple[str, str]] = []
    for line in lines:
        if line.startswith("```"):
            inside_fence = not inside_fence
            continue
        if inside_fence or line.startswith("# LiteResident"):
            continue
        match = HEADING.match(line)
        if match and match.group(2).strip() != "Table of contents":
            found.append((match.group(1), match.group(2).strip()))
    return found


def _anchors(headings: list[tuple[str, str]]) -> list[str]:
    seen: dict[str, int] = {}
    anchors = []
    for _level, title in headings:
        base = _github_slug(title, 0)
        occurrence = seen.get(base, 0)
        seen[base] = occurrence + 1
        anchors.append(_github_slug(title, occurrence))
    return anchors


def _toc_entries(lines: list[str]) -> list[tuple[int, str, str]]:
    start = lines.index("## Table of contents")
    entries: list[tuple[int, str, str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if not line.strip():
            continue
        match = ENTRY.match(line)
        assert match, f"unrecognised table-of-contents line: {line!r}"
        entries.append((len(match.group(1)), match.group(2), match.group(3)))
    return entries


def test_every_readme_heading_is_linked_once_from_the_contents():
    lines = _readme_lines()
    headings = _headings(lines)
    expected = [
        (1 if level == "##" else 3, title, anchor)
        for (level, title), anchor in zip(headings, _anchors(headings), strict=True)
    ]
    assert _toc_entries(lines) == expected, "regenerate the contents after renaming a heading"


def test_contents_list_has_no_duplicate_anchor():
    anchors = [anchor for _indent, _title, anchor in _toc_entries(_readme_lines())]
    assert len(anchors) == len(set(anchors))


def test_in_text_anchors_resolve_to_real_headings():
    lines = _readme_lines()
    real = set(_anchors(_headings(lines)))
    inside_fence = False
    start = lines.index("## Table of contents")
    end = next(index for index in range(start + 1, len(lines)) if lines[index].startswith("## "))
    for line in lines[:start] + lines[end:]:
        if line.startswith("```"):
            inside_fence = not inside_fence
            continue
        if inside_fence:
            continue
        for anchor in INLINE_LINK.findall(line):
            assert anchor in real, f"#{anchor} links to nothing"
