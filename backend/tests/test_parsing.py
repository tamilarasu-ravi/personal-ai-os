"""Parsing and validation."""

import io

import pytest
from docx import Document

from app.config import MAX_FILE_BYTES
from app.services.errors import (
    EmptyFileError,
    FileTooLargeError,
    IngestionError,
    UnsupportedFileError,
)
from app.services.parsing import parse, validate_file


def build_pdf(text: str) -> bytes:
    """Build a one-page PDF containing the text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(output)
    output += b"xref\n0 6\n0000000000 65535 f \n"
    output += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    output += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref
    return bytes(output)


def parse_file(filename: str, data: bytes):
    return parse(validate_file(filename, data), data)


def test_pdf_keeps_page_number() -> None:
    [section] = parse_file("a.pdf", build_pdf("Hello PDF"))
    assert (section.text.strip(), section.page_number) == ("Hello PDF", 1)


def test_docx_keeps_heading_hierarchy_and_tables() -> None:
    document = Document()
    document.add_heading("Policy", level=1)
    document.add_heading("Hours", level=2)
    document.add_paragraph("Open at nine.")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Friday"
    buffer = io.BytesIO()
    document.save(buffer)

    [section] = parse_file("a.docx", buffer.getvalue())
    assert section.section_title == "Policy > Hours"
    assert "Open at nine." in section.text
    assert "Friday" in section.text


def test_markdown_headings_ignore_code_fences() -> None:
    data = b"# Top\nintro\n## Child\n```\n# not a heading\n```\n# Next\nend"
    titles = [section.section_title for section in parse_file("a.md", data)]
    assert titles == ["Top", "Top > Child", "Next"]


def test_text_has_offsets() -> None:
    [section] = parse_file("a.txt", b"plain text")
    assert section.has_offsets


@pytest.mark.parametrize(
    ("filename", "data", "error"),
    [
        ("a.txt", b"", EmptyFileError),
        ("a.txt", b"x" * (MAX_FILE_BYTES + 1), FileTooLargeError),
        ("a.exe", b"x", UnsupportedFileError),
        ("a.pdf", b"not a pdf", UnsupportedFileError),
        ("a.docx", b"not a zip", UnsupportedFileError),
        ("a.txt", b"\x00\x01", UnsupportedFileError),
    ],
)
def test_invalid_files(filename: str, data: bytes, error: type[Exception]) -> None:
    with pytest.raises(error):
        validate_file(filename, data)


@pytest.mark.parametrize(
    ("filename", "data"), [("a.pdf", b"%PDF-1.4 broken"), ("a.txt", b"   \n  ")]
)
def test_unreadable_or_blank_content(filename: str, data: bytes) -> None:
    with pytest.raises(IngestionError):
        parse_file(filename, data)
