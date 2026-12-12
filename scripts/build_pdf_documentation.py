# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Build one printable PDF of the repository documentation without adding a dependency.

Dry run is the default: the command prints which Markdown files it collected, the rendered HTML it
would write, and the exact browser command it would run, and writes nothing. ``--build`` is what
launches a browser. The renderer is deterministic and local - Markdown is parsed with plain rules
and every byte of source text is escaped before it reaches HTML - so no model, network fetch, or
third-party package sits between the documentation and the PDF.

Only a browser that is already installed is used. Microsoft Edge and Google Chrome both print to PDF
headlessly, so the script looks for their well-known absolute paths rather than trusting ``PATH``,
and reports honestly when neither exists instead of downloading anything.
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

BROWSER_CANDIDATES: tuple[Path, ...] = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path("/usr/bin/microsoft-edge"),
    Path("/usr/bin/microsoft-edge-stable"),
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/google-chrome-stable"),
    Path("/usr/bin/chromium"),
    Path("/usr/bin/chromium-browser"),
    Path("/snap/bin/chromium"),
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
)

PRINT_CSS = """
@page { size: A4; margin: 17mm 15mm 19mm 15mm; }
body { margin: 0; color: #14171a; background: #fff;
  font: 10.5pt/1.6 Georgia, "Times New Roman", serif; }
h1 { margin: 0 0 12px; font: 600 17pt/1.25 system-ui, "Segoe UI", sans-serif; }
h2 { margin: 20px 0 7px; font: 600 12.5pt/1.3 system-ui, "Segoe UI", sans-serif; }
h3, h4 { margin: 15px 0 6px; font: 600 11pt/1.3 system-ui, "Segoe UI", sans-serif; }
h1.chapter { padding-bottom: 8px; border-bottom: 2px solid #2f6f4f; }
p, ul, ol, blockquote, table, pre { margin: 0 0 9px; }
ul, ol { padding-left: 20px; }
li { margin-bottom: 3px; }
a { color: #14171a; text-decoration: none; }
code { font-family: "Cascadia Mono", Consolas, monospace; font-size: 9.2pt;
  background: #f2f4f6; padding: 1px 3px; border-radius: 3px; }
pre { background: #f4f6f8; border: 1px solid #dde3e8; border-radius: 4px; padding: 9px 10px;
  white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 9pt; }
blockquote { padding: 4px 0 4px 12px; border-left: 3px solid #c9d2da; color: #33404a; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #cfd6dc; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #eef1f4; font-family: system-ui, "Segoe UI", sans-serif; font-weight: 600; }
hr { border: 0; border-top: 1px solid #d8dee4; margin: 16px 0; }
section.chapter { page-break-before: always; }
section.chapter:first-of-type { page-break-before: auto; }
.cover { text-align: left; padding-top: 120px; }
.cover .sub { font-size: 11pt; color: #4a5560; margin-top: 4px; }
.contents li { margin-bottom: 4px; }
"""

_FENCE_RE = re.compile(r"^```(.*)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_UNORDERED_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_RULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|(.+)\|\s*$")
_DELIMITER_RE = re.compile(r"^:?-{1,}:?$")
_COMMENT_RE = re.compile(r"^\s*<!--")
_COMMENT_SCAN_LIMIT = 12


def escape(value: str) -> str:
    return html.escape(str(value), quote=True)


def render_inline(text: str) -> str:
    """Escape first, then apply the inline subset, so markup can only come from this function."""
    out = escape(text)
    out = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"__([^_\n]+)__", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<![A-Za-z0-9])\*([^*\n]+)\*(?![A-Za-z0-9])", r"<em>\1</em>", out)
    return re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+|#?[^\s)]*)\)",
        r'<a href="\2">\1</a>',
        out,
    )


def _table_cells(line: str) -> list[str] | None:
    match = _TABLE_ROW_RE.match(line)
    if not match:
        return None
    return [cell.strip() for cell in match.group(1).split("|")]


def render_markdown(source: str) -> str:
    """Markdown to HTML: headings, lists, tables, fences, quotes, rules, inline spans."""
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    output: list[str] = []
    list_tag: str | None = None
    index = 0

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            output.append(f"</{list_tag}>")
            list_tag = None

    while index < len(lines):
        line = lines[index]
        fence = _FENCE_RE.match(line.strip())
        if fence:
            close_list()
            body: list[str] = []
            index += 1
            while index < len(lines) and not _FENCE_RE.match(lines[index].strip()):
                body.append(lines[index])
                index += 1
            index += 1
            output.append(f"<pre><code>{escape(chr(10).join(body))}</code></pre>")
            continue

        if _COMMENT_RE.match(line):
            # The watermark lives in the Markdown source only, never on a rendered page.
            # An answer that opens a comment and never closes it stays escaped text.
            close_list()
            end = next(
                (
                    offset
                    for offset in range(index, min(index + _COMMENT_SCAN_LIMIT, len(lines)))
                    if lines[offset].rstrip().endswith("-->")
                ),
                None,
            )
            if end is not None:
                index = end + 1
                continue

        heading = _HEADING_RE.match(line)
        if heading:
            close_list()
            level = len(heading.group(1))
            output.append(f"<h{level}>{render_inline(heading.group(2).rstrip('# '))}</h{level}>")
            index += 1
            continue

        if _RULE_RE.match(line):
            close_list()
            output.append("<hr>")
            index += 1
            continue

        cells = _table_cells(line)
        if cells is not None and index + 1 < len(lines):
            delimiter = _table_cells(lines[index + 1])
            if delimiter and all(_DELIMITER_RE.match(cell) for cell in delimiter):
                close_list()
                rows: list[list[str]] = []
                cursor = index + 2
                while cursor < len(lines):
                    row = _table_cells(lines[cursor])
                    if row is None:
                        break
                    rows.append(row)
                    cursor += 1
                head = "".join(f"<th>{render_inline(cell)}</th>" for cell in cells)
                rows_html = [
                    "<tr>"
                    + "".join(f"<td>{render_inline(cell)}</td>" for cell in row[: len(cells)])
                    + "</tr>"
                    for row in rows
                ]
                output.append(
                    f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>"
                )
                index = cursor
                continue

        quote = _BLOCKQUOTE_RE.match(line)
        if quote:
            close_list()
            parts = [quote.group(1)]
            index += 1
            while index < len(lines) and _BLOCKQUOTE_RE.match(lines[index]):
                parts.append(_BLOCKQUOTE_RE.match(lines[index]).group(1))
                index += 1
            output.append(f"<blockquote>{render_inline(chr(10).join(parts))}</blockquote>")
            continue

        ordered = _ORDERED_RE.match(line)
        unordered = _UNORDERED_RE.match(line)
        if ordered or unordered:
            wanted = "ol" if ordered else "ul"
            if list_tag != wanted:
                close_list()
                output.append(f"<{wanted}>")
                list_tag = wanted
            output.append(f"<li>{render_inline((ordered or unordered).group(1))}</li>")
            index += 1
            continue

        if not line.strip():
            close_list()
            index += 1
            continue

        close_list()
        output.append(f"<p>{render_inline(line)}</p>")
        index += 1

    close_list()
    return "".join(output)


def chapter_title(path: Path) -> str:
    if path.name.lower() == "readme.md":
        return "LiteResident"
    return path.stem.replace("_", " ").replace("-", " ").title()


def collect_sources(explicit: list[Path], docs_dir: Path, include_readme: bool) -> list[Path]:
    if explicit:
        return [path for path in explicit if path.is_file()]
    found: list[Path] = []
    if include_readme:
        readme = docs_dir.parent / "README.md"
        if readme.is_file():
            found.append(readme)
    found.extend(sorted(docs_dir.glob("*.md")))
    return found


def render_document(paths: list[Path], *, title: str, generated_on: str) -> str:
    chapters: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        anchor = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-") or "chapter"
        chapters.append(
            f'<section class="chapter" id="{anchor}">' 
            f'<h1 class="chapter">{escape(chapter_title(path))}</h1>'
            f'<p class="sub">{escape(path.as_posix())}</p>'
            f"<article>{render_markdown(text)}</article></section>"
        )
    entries = "".join(
        f'<li><a href="#{re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")}">'
        f"{escape(chapter_title(path))}</a></li>"
        for path in paths
    )
    cover = (
        f'<section class="cover"><h1>{escape(title)}</h1>'
        f'<p class="sub">{len(paths)} chapters, generated {escape(generated_on)} from the '
        "repository documentation. Nothing here is fetched from a network.</p>"
        '<p class="sub">This project is developed by Dr. Ferdin Joe John Joseph. '
        "Contact him through email: ferdinjoe@gmail.com for any enquiry.</p>"
        f'<h2>Contents</h2><ul class="contents">{entries}</ul></section>'
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{escape(title)}</title><style>{PRINT_CSS}</style></head><body>{cover}"
        f"{''.join(chapters)}</body></html>"
    )


def find_browser(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    for candidate in BROWSER_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def print_command(browser: Path, html_path: Path, pdf_path: Path, profile_dir: Path) -> list[str]:
    return [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        f"--user-data-dir={profile_dir}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the repository Markdown into one PDF through an installed browser.",
        epilog=(
            "Dry run is the default: nothing is written and no browser is launched. "
            "This script installs nothing and downloads nothing."
        ),
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        type=Path,
        metavar="FILE",
        help="Markdown file to include; repeat it. Overrides --docs-dir and --no-readme.",
    )
    parser.add_argument(
        "--docs-dir", type=Path, default=Path("docs"), help="directory of chapters (default: docs)"
    )
    parser.add_argument(
        "--no-readme", action="store_true", help="exclude README.md from the front of the document"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/LiteResident-documentation.pdf"),
        help="PDF path to write with --build",
    )
    parser.add_argument(
        "--html-output", type=Path, default=None, help="also keep the rendered HTML at this path"
    )
    parser.add_argument("--title", default="LiteResident Documentation", help="cover page title")
    parser.add_argument(
        "--browser", type=Path, default=None, help="browser executable to print with"
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="write the HTML and run the browser (default: plan only)",
    )
    parser.add_argument(
        "--timeout", type=int, default=120, help="seconds to wait for the browser (default: 120)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path.cwd()
    docs_dir = args.docs_dir if args.docs_dir.is_absolute() else root / args.docs_dir
    paths = collect_sources([path for path in args.source], docs_dir, not args.no_readme)
    if not paths:
        print("No Markdown sources found. Pass --source FILE or point --docs-dir at a directory.")
        return 1

    document = render_document(paths, title=args.title, generated_on=_today())
    output = args.output if args.output.is_absolute() else root / args.output
    print(f"Chapters ({len(paths)}):")
    for path in paths:
        print(f"  {path.relative_to(root) if path.is_relative_to(root) else path}"
              f"  {path.stat().st_size:,} bytes")
    print(f"Rendered HTML: {len(document):,} characters")

    if not args.build:
        print("\nDry run: nothing was written and no browser was launched.")
        print("Re-run with --build to write the PDF below.")
        browser = find_browser(args.browser)
        if browser is None:
            print("No installed Edge or Chrome found for that step; --build would stop here.")
        else:
            print(f"Browser: {browser}")
            print(f"Output:  {output}")
        return 0

    browser = find_browser(args.browser)
    if browser is None:
        print("No browser that can print to PDF was found. None was installed or downloaded.")
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="literesident-pdf-") as tmp:
        scratch = Path(tmp)
        html_path = scratch / "documentation.html"
        html_path.write_text(document, encoding="utf-8")
        if args.html_output:
            kept = args.html_output if args.html_output.is_absolute() else root / args.html_output
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(document, encoding="utf-8")
            print(f"Kept HTML: {kept}")
        command = print_command(browser, html_path, output, scratch / "profile")
        print("Running: " + " ".join(f'"{part}"' if " " in part else part for part in command))
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv, no shell
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"The browser did not finish within {args.timeout} seconds.")
            return 1
        if result.returncode != 0 or not output.is_file():
            print(f"The browser exited with code {result.returncode} and produced no PDF.")
            if result.stderr.strip():
                print(result.stderr.strip())
            return 1
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")
    return 0


def _today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


if __name__ == "__main__":
    raise SystemExit(main())
