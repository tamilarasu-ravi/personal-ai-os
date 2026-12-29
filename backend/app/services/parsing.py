"""Validate files and extract their text with source locations."""

import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePath

from docx import Document as load_docx
from docx.table import Table
from pypdf import PdfReader

from app.config import MAX_FILE_BYTES
from app.services.errors import (
    EmptyFileError,
    FileTooLargeError,
    IngestionError,
    UnsupportedFileError,
)

MAX_UNZIPPED_BYTES = 200 * 1024 * 1024
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ),
    ".md": "text/markdown",
    ".txt": "text/plain",
}


@dataclass(frozen=True)
class Section:
    """A block of text that shares one source location."""

    text: str
    page_number: int | None = None
    section_title: str | None = None
    has_offsets: bool = False


def validate_file(filename: str, data: bytes) -> str:
    """Check size, extension and content. Return the MIME type."""
    if not data:
        raise EmptyFileError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise FileTooLargeError("The file is larger than 20 MB.")

    suffix = PurePath(filename).suffix.lower()
    if suffix not in MIME_TYPES:
        raise UnsupportedFileError("Only PDF, DOCX, Markdown and TXT are supported.")

    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise UnsupportedFileError("The file is not a valid PDF.")
    if suffix == ".docx":
        _check_docx(data)
    if suffix in {".md", ".txt"}:
        _decode(data)
    return MIME_TYPES[suffix]


def parse(mime_type: str, data: bytes) -> list[Section]:
    """Extract text sections from a validated file."""
    parsers: dict[str, Callable[[bytes], list[Section]]] = {
        MIME_TYPES[".pdf"]: _parse_pdf,
        MIME_TYPES[".docx"]: _parse_docx,
        MIME_TYPES[".md"]: _parse_markdown,
        MIME_TYPES[".txt"]: _parse_text,
    }
    try:
        sections = parsers[mime_type](data)
    except IngestionError:
        raise
    except Exception as error:  # third-party parsers raise many types
        raise IngestionError("The file could not be read.") from error

    sections = [section for section in sections if section.text.strip()]
    if not sections:
        raise IngestionError("No text found. Scanned files are not supported.")
    return sections


def _check_docx(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if "word/document.xml" not in archive.namelist():
                raise UnsupportedFileError("The file is not a valid DOCX.")
            if sum(item.file_size for item in archive.infolist()) > MAX_UNZIPPED_BYTES:
                raise FileTooLargeError("The DOCX is too large when unpacked.")
    except zipfile.BadZipFile as error:
        raise UnsupportedFileError("The file is not a valid DOCX.") from error


def _decode(data: bytes) -> str:
    if b"\x00" in data:
        raise UnsupportedFileError("The file is not a text file.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise UnsupportedFileError("Text files must be UTF-8.") from error


def _parse_pdf(data: bytes) -> list[Section]:
    reader = PdfReader(io.BytesIO(data))
    return [
        Section(
            text=(page.extract_text() or "").replace("\x00", ""), page_number=number
        )
        for number, page in enumerate(reader.pages, start=1)
    ]


def _parse_text(data: bytes) -> list[Section]:
    return [Section(text=_decode(data), has_offsets=True)]


class _SectionBuilder:
    """Group lines under their heading hierarchy."""

    def __init__(self) -> None:
        self.sections: list[Section] = []
        self._headings: list[tuple[int, str]] = []
        self._lines: list[str] = []

    def heading(self, level: int, title: str) -> None:
        self.flush()
        self._headings = [item for item in self._headings if item[0] < level]
        self._headings.append((level, title))

    def line(self, text: str) -> None:
        self._lines.append(text)

    def flush(self) -> None:
        title = " > ".join(name for _, name in self._headings) or None
        text = "\n".join(self._lines).strip()
        if text:
            self.sections.append(Section(text=text, section_title=title))
        self._lines = []


def _parse_markdown(data: bytes) -> list[Section]:
    builder = _SectionBuilder()
    in_code = False
    for line in _decode(data).splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        match = None if in_code else HEADING.match(line)
        if match:
            builder.heading(len(match[1]), match[2])
        else:
            builder.line(line)
    builder.flush()
    return builder.sections


def _parse_docx(data: bytes) -> list[Section]:
    builder = _SectionBuilder()
    for block in load_docx(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                builder.line(" | ".join(cell.text for cell in row.cells))
            continue
        style = block.style.name if block.style else ""
        level = style.removeprefix("Heading ")
        if style.startswith("Heading ") and level.isdigit() and block.text.strip():
            builder.heading(int(level), block.text.strip())
        else:
            builder.line(block.text)
    builder.flush()
    return builder.sections
