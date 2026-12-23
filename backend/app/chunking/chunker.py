"""Section-aware chunking with stable IDs: <paper>__p<page>__c<n>."""
import re
from dataclasses import dataclass

HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|related work|background|methods?|methodology|"
    r"experiments?|results|discussion|limitations|conclusions?|references)\s*$", re.I)


@dataclass
class Chunk:
    id: str
    paper: str
    page: int
    section: str
    text: str


def chunk_pages(paper: str, pages: list[tuple[int, str]], size: int = 180, overlap: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "Unknown"
    for page, text in pages:
        words: list[str] = []
        count = 0

        def flush():
            nonlocal words, count
            step = size - overlap
            for start in range(0, max(len(words) - overlap, 1), step):
                part = words[start:start + size]
                if part:
                    count += 1
                    chunks.append(Chunk(f"{paper}__p{page}__c{count}", paper, page, section, " ".join(part)))
            words = []

        for line in text.splitlines():
            match = HEADING.match(line.strip())
            if match:
                flush()
                section = match.group(1).title()
            else:
                words += line.split()
        flush()
    return chunks
