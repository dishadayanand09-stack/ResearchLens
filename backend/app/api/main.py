import re
import shutil
from collections import Counter
from functools import lru_cache
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from backend.app.chunking.chunker import chunk_pages
from backend.app.core.config import settings
from backend.app.core.timing import StageTimer
from backend.app.db.log import log_query, weak_queries
from backend.app.embeddings.embedder import embed
from backend.app.evidence.support import check_support
from backend.app.generation.answer import generate
from backend.app.ingestion.pdf import extract_pages
from backend.app.reranking.reranker import rerank
from backend.app.retrieval.index import MODES, Index

app = FastAPI(title="ResearchLens")


@lru_cache
def get_index() -> Index:
    return Index(embed, rerank, "data/processed/chunks.json")


class Question(BaseModel):
    question: str
    mode: str = "hybrid_rerank"


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/papers")
def papers(index: Index = Depends(get_index)):
    counts = Counter(c.paper for c in index.chunks)
    return [{"paper": p, "chunks": n} for p, n in sorted(counts.items())]


@app.post("/compare")
def compare(body: Question, index: Index = Depends(get_index)):
    """Top passages from each paper for the same question, side by side."""
    if body.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    names = sorted({c.paper for c in index.chunks})
    if len(names) < 2:
        raise HTTPException(400, "Add at least two papers to compare.")
    return [{"paper": name,
             "evidence": [{"page": c.page, "section": c.section, "text": c.text}
                          for c, _ in index.search(body.question, body.mode, 2, paper=name)]}
            for name in names]


@app.post("/papers")
def upload(file: UploadFile, index: Index = Depends(get_index)):
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(file.filename or "").stem)
    if not stem or not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF file.")
    target = Path("data/raw_pdfs") / f"{stem}.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        chunks = chunk_pages(stem, extract_pages(target))
    except Exception:
        raise HTTPException(400, "Could not read that PDF.")
    if not chunks:
        raise HTTPException(400, "No text found. Scanned PDFs are not supported.")
    index.add(chunks)
    return {"paper": stem, "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question, index: Index = Depends(get_index)):
    if body.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    timer = StageTimer()
    with timer.stage("retrieval"):
        chunks = [c for c, _ in index.search(body.question, body.mode, settings.rerank_top_n, settings.retrieval_top_k)]
    with timer.stage("generation"):
        answer = generate(body.question, chunks)
    with timer.stage("support"):
        support = check_support(answer, chunks, index.embed)
    latency = timer.as_dict()
    log_query(settings.sqlite_db_path, body.question, body.mode, support["support_percent"], latency)
    return {"answer": answer, "support": support, "latency": latency,
            "evidence": [{"id": c.id, "paper": c.paper, "page": c.page, "section": c.section, "text": c.text}
                         for c in chunks]}


@app.get("/failures")
def failures():
    return weak_queries(settings.sqlite_db_path)
