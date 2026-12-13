"""Read evaluation corpus documents (Markdown with page breaks) as parsed documents.

The corpus is plain text so it can be reviewed and versioned like code, and indexing
it needs no layout model. It produces the same `ParsedDocument` the PDF parser does,
so chunking, embedding and storage run exactly as they do for uploads.
"""

import struct
import zlib
from pathlib import Path

from intelliquery.ingestion.types import BBox, Element, ElementKind, PageRender, ParsedDocument

PAGE_BREAK = "<!-- page -->"
PAGE_WIDTH, PAGE_HEIGHT = 800, 1000
_MARGIN, _LINE_HEIGHT = 50, 20


def blank_png(width: int = 1, height: int = 1) -> bytes:
    """A valid white PNG, standing in for a page render."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)  # 8-bit greyscale
    pixels = zlib.compress((b"\x00" + b"\xff" * width) * height)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


def _blocks(page: str) -> list[list[str]]:
    """Split a page into blocks separated by blank lines; a heading is its own block."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in page.splitlines():
        stripped = line.rstrip()
        if not stripped or stripped.startswith("#"):
            if current:
                blocks.append(current)
                current = []
            if stripped:
                blocks.append([stripped])
            continue
        current.append(stripped)
    if current:
        blocks.append(current)
    return blocks


def parse_markdown(text: str) -> ParsedDocument:
    """Headings (`#`), paragraphs and pipe tables; a `Table:` line captions the next table."""
    document = ParsedDocument()
    for page_number, page in enumerate(text.split(PAGE_BREAK), start=1):
        document.pages.append(PageRender(page_number, PAGE_WIDTH, PAGE_HEIGHT, blank_png()))
        y = float(_MARGIN)
        caption = ""
        for block in _blocks(page):
            box = BBox(_MARGIN, y, PAGE_WIDTH - _MARGIN, y + _LINE_HEIGHT * len(block))
            y = min(box.y1 + _LINE_HEIGHT, PAGE_HEIGHT - _LINE_HEIGHT)
            first = block[0]
            if first.startswith("#"):
                level = len(first) - len(first.lstrip("#"))
                document.elements.append(
                    Element(ElementKind.HEADING, first[level:].strip(), page_number, box, level)
                )
            elif len(block) == 1 and first.lower().startswith("table:"):
                caption = first[len("table:") :].strip()
            elif all(line.lstrip().startswith("|") for line in block):
                document.elements.append(
                    Element(ElementKind.TABLE, "\n".join(block), page_number, box, caption=caption)
                )
                caption = ""
            else:
                document.elements.append(
                    Element(ElementKind.TEXT, " ".join(block), page_number, box)
                )
    return document


class MarkdownParser:
    """`Parser` for corpus documents."""

    def parse(self, path: Path) -> ParsedDocument:
        return parse_markdown(path.read_text(encoding="utf-8"))
