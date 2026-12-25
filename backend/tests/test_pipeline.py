import numpy as np
from fastapi.testclient import TestClient
from backend.app.api.main import app, get_index
from backend.app.chunking.chunker import Chunk, chunk_pages
from backend.app.core.config import settings
from backend.app.evaluation.metrics import score_query
from backend.app.evidence.support import check_support
from backend.app.retrieval.index import MODES, Index, tokenize

VOCAB = ["cats", "dogs", "bark", "purr"]


def fake_embed(texts):
    v = np.array([[tokenize(t).count(w) for w in VOCAB] for t in texts], dtype=float)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


CHUNKS = [Chunk("a", "p", 1, "Intro", "cats purr"), Chunk("b", "p", 2, "Intro", "dogs bark")]


def make_index():
    index = Index(fake_embed)
    index.add(CHUNKS)
    return index


def test_chunking_tracks_section_and_page():
    chunks = chunk_pages("x", [(3, "1. Introduction\n" + "word " * 400)])
    assert len(chunks) == 3 and chunks[0].section == "Introduction" and chunks[0].id == "x__p3__c1"


def test_every_mode_finds_relevant_chunk():
    for mode in MODES:
        assert make_index().search("dogs bark", mode, k=1)[0][0].id == "b"


def test_support_and_metrics():
    result = check_support("Cats purr [1]. Dogs bark.", CHUNKS, fake_embed)
    assert result["support_percent"] == 50.0
    assert score_query(["b", "a"], ["a"], 2)["mrr"] == 0.5


def test_ask_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "sqlite_db_path", str(tmp_path / "log.db"))
    index = make_index()
    app.dependency_overrides[get_index] = lambda: index
    response = TestClient(app).post("/ask", json={"question": "dogs bark", "mode": "hybrid"})
    app.dependency_overrides.clear()
    assert response.status_code == 200 and response.json()["evidence"][0]["id"] == "b"


def test_papers_and_compare():
    index = Index(fake_embed)
    index.add(CHUNKS + [Chunk("c", "q", 1, "Intro", "dogs bark loudly")])
    app.dependency_overrides[get_index] = lambda: index
    client = TestClient(app)
    listed = client.get("/papers").json()
    compared = client.post("/compare", json={"question": "dogs bark", "mode": "hybrid"}).json()
    app.dependency_overrides.clear()
    assert listed == [{"paper": "p", "chunks": 2}, {"paper": "q", "chunks": 1}]
    assert [r["paper"] for r in compared] == ["p", "q"]
    assert compared[1]["evidence"][0]["text"] == "dogs bark loudly"
