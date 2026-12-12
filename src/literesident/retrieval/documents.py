# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""Deterministic local document extraction, chunking, and safe link fetching."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import ipaddress
import json
import re
import socket
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from literesident.config import RetrievalSettings
from literesident.models.context import estimate_tokens


class DocumentError(ValueError):
    """A document could not be ingested safely."""

    status_code = 400
    code = "invalid_document"


class UnsupportedDocumentError(DocumentError):
    code = "unsupported_document"


class DocumentTooLargeError(DocumentError):
    status_code = 413
    code = "document_too_large"


class InvalidLinkError(DocumentError):
    code = "invalid_link"


TEXT_EXTENSIONS = {
    ".txt",
    ".text",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".jsonl",
    ".ndjson",
}
HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
DOCUMENT_EXTENSIONS = TEXT_EXTENSIONS | HTML_EXTENSIONS | {".pdf", ".docx", ".odt"}
SUPPORTED_FORMATS = [
    "text", "markdown", "csv", "tsv", "json", "jsonl", "html", "pdf", "docx", "odt",
]
CONTENT_TYPES = {
    "text/plain": "text",
    "text/markdown": "markdown",
    "text/csv": "csv",
    "text/tab-separated-values": "tsv",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "application/json": "json",
    "application/x-ndjson": "jsonl",
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.oasis.opendocument.text": "odt",
}
_WORD_UNIT = re.compile(r"\S+\s*", re.UNICODE)
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class FetchedLink:
    data: bytes
    url: str
    content_type: str
    filename: str


class _VisibleTextParser(HTMLParser):
    _hidden_tags = {"script", "style", "noscript", "template", "svg", "canvas"}
    _block_tags = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._hidden_tags:
            self._hidden_depth += 1
        elif not self._hidden_depth and tag in self._block_tags:
            self.parts.append("\n")
        if not self._hidden_depth and tag == "img":
            alt = dict(attrs).get("alt")
            if alt:
                self.parts.append(f" {alt} ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._hidden_tags and self._hidden_depth:
            self._hidden_depth -= 1
        elif not self._hidden_depth and tag in self._block_tags:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden_depth:
            self.parts.append(data)


def safe_filename(value: str, fallback: str = "document") -> str:
    name = unquote(str(value or "")).replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL_CHARACTERS.sub("", name).replace("\r", " ").replace("\n", " ").strip()
    name = name.strip(" .")
    return (name or fallback)[:180]


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentError("the text file is not valid UTF-8 or Windows-1252")


def _normalise_text(text: str, settings: RetrievalSettings) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARACTERS.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{4,}", "\n\n\n", text).strip()
    if len(text) > settings.max_text_characters:
        raise DocumentTooLargeError(
            f"extracted text exceeds the {settings.max_text_characters:,}-character limit"
        )
    if not text:
        raise DocumentError("the source contains no extractable text")
    return text


def _document_kind(filename: str, content_type: str | None) -> str:
    suffix = Path(filename).suffix.lower()
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if suffix == ".pdf" or media_type == "application/pdf":
        return "pdf"
    if suffix == ".docx" or media_type == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ):
        return "docx"
    if suffix == ".odt" or media_type == "application/vnd.oasis.opendocument.text":
        return "odt"
    if suffix in HTML_EXTENSIONS or media_type in {"text/html", "application/xhtml+xml"}:
        return "html"
    if suffix == ".json" or media_type == "application/json":
        return "json"
    if suffix in {".jsonl", ".ndjson"} or media_type == "application/x-ndjson":
        return "jsonl"
    if suffix == ".csv" or media_type == "text/csv":
        return "csv"
    if suffix == ".tsv" or media_type == "text/tab-separated-values":
        return "tsv"
    if suffix in {".md", ".markdown"} or media_type == "text/markdown":
        return "markdown"
    if suffix in TEXT_EXTENSIONS or media_type == "text/plain":
        return "text"
    raise UnsupportedDocumentError(
        f"unsupported source format {suffix or media_type or '(unknown)'}; use TXT, Markdown, "
        "CSV/TSV, JSON/JSONL, HTML, PDF, DOCX, or ODT"
    )


def _extract_pdf(data: bytes, settings: RetrievalSettings) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError("PDF support requires the pypdf package") from exc
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except Exception as exc:
        raise DocumentError(f"could not read PDF: {exc}") from exc
    if reader.is_encrypted:
        raise DocumentError("encrypted PDFs are not supported")
    if len(reader.pages) > settings.max_pdf_pages:
        raise DocumentTooLargeError(
            f"PDF has {len(reader.pages)} pages; the limit is {settings.max_pdf_pages}"
        )
    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentError(f"could not extract text from PDF page {number}: {exc}") from exc
        if text.strip():
            pages.append(text.strip())
    if not pages:
        raise DocumentError("the PDF has no selectable text; local OCR is not available")
    return "\n\n".join(pages)


def _zip_member(archive: zipfile.ZipFile, name: str, settings: RetrievalSettings) -> bytes:
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise DocumentError(f"document is missing {name}") from exc
    limit = settings.max_extracted_bytes
    if info.flag_bits & 0x1:
        raise DocumentError(f"{name} is encrypted; encrypted documents are not supported")
    if info.file_size > limit:
        raise DocumentTooLargeError("document archive expands beyond the extraction limit")
    total = sum(member.file_size for member in archive.infolist())
    if total > limit:
        raise DocumentTooLargeError("document archive expands beyond the extraction limit")
    # The declared size comes from the archive itself, so a bomb can promise 50 bytes and
    # inflate gigabytes. Only the bytes actually produced count against the limit.
    try:
        with archive.open(info) as member:
            data = bytearray()
            while len(data) <= limit:
                part = member.read(min(64 * 1024, limit + 1 - len(data)))
                if not part:
                    break
                data.extend(part)
            if len(data) > limit:
                raise DocumentTooLargeError(
                    "document archive expands beyond the extraction limit"
                )
    except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
        raise DocumentError(f"could not read document archive: {exc}") from exc
    return bytes(data)


#: OOXML and ODF parts are plain XML documents: a DTD, an entity declaration, or a
#: processing instruction means the file is trying to expand entities or reach outside it.
_FORBIDDEN_XML = re.compile(rb"<!DOCTYPE|<!ENTITY|<\?ENTITY", re.IGNORECASE)


def _xml_root(data: bytes, label: str) -> ET.Element:
    if _FORBIDDEN_XML.search(data):
        raise DocumentError(f"{label} declares XML entities, which are not supported")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise DocumentError(f"{label} is malformed") from exc


def _extract_docx(data: bytes, settings: RetrievalSettings) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = _zip_member(archive, "word/document.xml", settings)
    except zipfile.BadZipFile as exc:
        raise DocumentError("DOCX file is not a valid ZIP archive") from exc
    root = _xml_root(xml, "DOCX document XML")
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs: list[str] = []
    for paragraph in root.iter(f"{namespace}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{namespace}t"))
        if text.strip():
            paragraphs.append(text.strip())
    return "\n".join(paragraphs)


def _extract_odt(data: bytes, settings: RetrievalSettings) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = _zip_member(archive, "content.xml", settings)
    except zipfile.BadZipFile as exc:
        raise DocumentError("ODT file is not a valid ZIP archive") from exc
    root = _xml_root(xml, "ODT document XML")
    paragraphs: list[str] = []
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] not in {"p", "h"}:
            continue
        text = "".join(node.itertext())
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            paragraphs.append(text)
    return "\n".join(paragraphs)


def _extract_delimited(text: str, delimiter: str) -> str:
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        return text
    headers = [header.strip() or f"Column {index}" for index, header in enumerate(rows[0], 1)]
    output = [" | ".join(headers)]
    for row_number, row in enumerate(rows[1:], start=2):
        values = [
            f"{headers[index] if index < len(headers) else f'Column {index + 1}'}: {value.strip()}"
            for index, value in enumerate(row)
            if value.strip()
        ]
        if values:
            output.append(f"Row {row_number}: " + " | ".join(values))
    return "\n".join(output)


def _extract_json(text: str) -> str:
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, indent=2)
    except json.JSONDecodeError:
        return text


def _extract_jsonl(text: str) -> str:
    records: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            records.append(f"Record {line_number}: {line}")
        else:
            rendered = json.dumps(value, ensure_ascii=False, indent=2)
            records.append(f"Record {line_number}:\n{rendered}")
    return "\n\n".join(records)


def extract_document(
    data: bytes,
    filename: str,
    *,
    content_type: str | None = None,
    settings: RetrievalSettings | None = None,
) -> tuple[str, str]:
    settings = settings or RetrievalSettings()
    if len(data) > settings.max_file_bytes:
        raise DocumentTooLargeError(
            f"file is {len(data):,} bytes; the limit is {settings.max_file_bytes:,}"
        )
    name = safe_filename(filename)
    kind = _document_kind(name, content_type)
    text = (
        _decode_text(data)
        if kind in {"text", "markdown", "csv", "tsv", "json", "jsonl", "html"}
        else ""
    )
    if kind == "html":
        parser = _VisibleTextParser()
        try:
            parser.feed(text)
            parser.close()
        except Exception as exc:
            raise DocumentError(f"could not parse HTML: {exc}") from exc
        text = "".join(parser.parts)
    elif kind == "csv":
        text = _extract_delimited(text, ",")
    elif kind == "tsv":
        text = _extract_delimited(text, "\t")
    elif kind == "json":
        text = _extract_json(text)
    elif kind == "jsonl":
        text = _extract_jsonl(text)
    elif kind == "pdf":
        text = _extract_pdf(data, settings)
    elif kind == "docx":
        text = _extract_docx(data, settings)
    elif kind == "odt":
        text = _extract_odt(data, settings)
    return _normalise_text(text, settings), kind


def _split_oversized_unit(unit: str, max_tokens: int) -> list[str]:
    pieces: list[str] = []
    remaining = unit
    while remaining:
        low, high = 1, len(remaining)
        best = 0
        while low <= high:
            middle = (low + high) // 2
            if estimate_tokens(remaining[:middle]) <= max_tokens:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        if best == 0:
            raise DocumentError("a document token cannot fit in the configured chunk size")
        pieces.append(remaining[:best])
        remaining = remaining[best:]
    return pieces


def chunk_text(
    text: str,
    *,
    chunk_size_tokens: int = 600,
    overlap_tokens: int = 100,
) -> list[str]:
    if chunk_size_tokens < 1 or overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk size must be positive and overlap must be smaller than the chunk")
    units = [unit for unit in _WORD_UNIT.findall(text) if unit.strip()]
    if not units:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for unit in units:
        for piece in _split_oversized_unit(unit, chunk_size_tokens):
            piece_tokens = estimate_tokens(piece)
            if current and current_tokens + piece_tokens > chunk_size_tokens:
                chunk = "".join(current).strip()
                if chunk:
                    chunks.append(chunk)
                overlap: list[str] = []
                overlap_tokens_used = 0
                if overlap_tokens:
                    for previous in reversed(current):
                        previous_tokens = estimate_tokens(previous)
                        if overlap_tokens_used + previous_tokens > overlap_tokens:
                            break
                        overlap.insert(0, previous)
                        overlap_tokens_used += previous_tokens
                current = overlap
                current_tokens = overlap_tokens_used
            current.append(piece)
            current_tokens += piece_tokens
    chunk = "".join(current).strip()
    if chunk:
        chunks.append(chunk)
    return chunks


def _public_ip(value: str) -> bool:
    try:
        return ipaddress.ip_address(value).is_global
    except ValueError:
        # A resolver that answers with a name instead of an address cannot be validated, and
        # dialing it would hand the choice of destination back to the system.
        return False


def validate_public_url(url: str) -> str:
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError as exc:
        raise InvalidLinkError("link URL is malformed") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise InvalidLinkError("only http:// and https:// links are allowed")
    if not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise InvalidLinkError("link must have a hostname and must not contain credentials")
    if port is not None and not 1 <= port <= 65535:
        raise InvalidLinkError("link port is invalid")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith((".localhost", ".local")):
        raise InvalidLinkError("local and private-network links are not allowed")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            addresses = socket.getaddrinfo(hostname, port or 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise InvalidLinkError(f"link hostname could not be resolved: {hostname}") from exc
        if not addresses:
            raise InvalidLinkError(f"link hostname could not be resolved: {hostname}") from None
        for info in addresses:
            try:
                address = ipaddress.ip_address(info[4][0])
            except ValueError as exc:
                raise InvalidLinkError("link hostname resolved to an invalid address") from exc
            if not _public_ip(str(address)):
                raise InvalidLinkError(
                    "links resolving to private or local addresses are not allowed"
                ) from None
    else:
        if not _public_ip(str(address)):
            raise InvalidLinkError("private and local-network links are not allowed")
    return url.strip()


def _filename_from_url(url: str, content_type: str) -> str:
    parsed = urlsplit(url)
    name = safe_filename(parsed.path, parsed.hostname or "web-source")
    if not Path(name).suffix and content_type:
        suffixes = {
            "text/html": ".html",
            "application/xhtml+xml": ".html",
            "text/plain": ".txt",
            "text/markdown": ".md",
            "text/csv": ".csv",
            "application/json": ".json",
            "application/x-ndjson": ".jsonl",
            "application/pdf": ".pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
            "application/vnd.oasis.opendocument.text": ".odt",
        }
        suffix = suffixes.get(content_type)
        if suffix:
            name += suffix
    return safe_filename(name, parsed.hostname or "web-source")


def _global_address_for(host: str, port: int) -> str:
    """The one address to dial for ``host``, refusing anything that is not public."""
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise InvalidLinkError(f"link hostname could not be resolved: {host}") from exc
    if not addresses:
        raise InvalidLinkError(f"link hostname could not be resolved: {host}")
    literals = {str(info[4][0]) for info in addresses}
    for literal in literals:
        if not _public_ip(literal):
            raise InvalidLinkError("links resolving to private or local addresses are not allowed")
    if len(literals) > 1:
        # Pinning one answer of a multi-A record keeps the socket on the address that was
        # checked, instead of letting the connection library pick a different one.
        literals = {sorted(literals)[0]}
    return next(iter(literals))


class _GlobalAddressBackend:
    """Re-checks the address at connect time, closing the validate-then-rebind window.

    ``validate_public_url`` can only see what DNS answered at that instant; httpx resolves
    again when it dials, so a name with a short TTL or a second private record can pass the
    check and land on loopback. Validating inside the socket call removes that gap.
    """

    def __init__(self, inner: object) -> None:
        self._inner = inner

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object | None = None,
    ) -> object:
        address = await asyncio.to_thread(_global_address_for, host, port)
        return await self._inner.connect_tcp(  # type: ignore[attr-defined]
            address, port, timeout=timeout, local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(self, *args: object, **kwargs: object) -> object:
        raise InvalidLinkError("links may only use TCP")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)  # type: ignore[attr-defined]


def _pinned_transport() -> httpx.AsyncBaseTransport | None:
    """An HTTP transport whose sockets may only reach public addresses.

    httpx builds its httpcore pool internally, so the backend is swapped on the private
    attribute; when that attribute is missing the caller falls back to resolve-time
    validation rather than failing the ingestion.
    """
    try:
        transport = httpx.AsyncHTTPTransport()
        pool = transport._pool  # type: ignore[attr-defined]
        backend = pool._network_backend  # type: ignore[attr-defined]
    except AttributeError:
        return None
    pool._network_backend = _GlobalAddressBackend(backend)  # type: ignore[attr-defined]
    return transport


async def fetch_link(url: str, settings: RetrievalSettings) -> FetchedLink:
    current = validate_public_url(url)
    headers = {
        "User-Agent": "LiteResident/0.1 (local document ingestion)",
        "Accept": "text/html,text/plain,text/markdown,text/csv,application/json,application/pdf,"
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document,"
        "application/vnd.oasis.opendocument.text",
    }
    transport = _pinned_transport()
    try:
        async with asyncio.timeout(settings.url_timeout_seconds):
            async with httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                timeout=settings.url_timeout_seconds,
                transport=transport,
            ) as client:
                for _ in range(settings.max_redirects + 1):
                    current = validate_public_url(current)
                    async with client.stream("GET", current, headers=headers) as response:
                        if response.status_code in {301, 302, 303, 307, 308}:
                            location = response.headers.get("location")
                            if not location:
                                raise InvalidLinkError("link redirect did not include a location")
                            current = urljoin(current, location)
                            continue
                        if response.status_code < 200 or response.status_code >= 300:
                            raise InvalidLinkError(f"link returned HTTP {response.status_code}")
                        content_type = (
                            response.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        content_length = response.headers.get("content-length")
                        if content_type and content_type not in CONTENT_TYPES:
                            raise UnsupportedDocumentError(
                                f"link content type {content_type!r} is not supported"
                            )
                        if content_length:
                            try:
                                declared_size = int(content_length)
                            except ValueError as exc:
                                raise InvalidLinkError(
                                    "link returned an invalid content length"
                                ) from exc
                            if declared_size > settings.max_url_bytes:
                                raise DocumentTooLargeError(
                                    "link exceeds the "
                                    f"{settings.max_url_bytes:,}-byte download limit"
                                )
                        payload = bytearray()
                        async for part in response.aiter_bytes():
                            payload.extend(part)
                            if len(payload) > settings.max_url_bytes:
                                raise DocumentTooLargeError(
                                    "link exceeds the "
                                    f"{settings.max_url_bytes:,}-byte download limit"
                                )
                        final_url = str(response.url)
                        filename = _filename_from_url(final_url, content_type)
                        return FetchedLink(
                            data=bytes(payload),
                            url=final_url,
                            content_type=content_type,
                            filename=filename,
                        )
    except (TimeoutError, httpx.HTTPError) as exc:
        raise InvalidLinkError(f"could not fetch link: {exc}") from exc
    finally:
        if transport is not None:
            await transport.aclose()
    raise InvalidLinkError(f"link exceeded the {settings.max_redirects}-redirect limit")


def source_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
