"""PDF -> pages of text."""
from __future__ import annotations

from pathlib import Path
from pypdf import PdfReader


def extract_pages(path: str | Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
