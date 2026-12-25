"""Vector + BM25 retrieval fused with Reciprocal Rank Fusion, optional reranking."""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from backend.app.chunking.chunker import Chunk

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self, embed, rerank=None, path: str | Path | None = None):
        self.embed, self.rerank = embed, rerank
        self.path = Path(path) if path else None
        self.chunks: list[Chunk] = []
        self.vectors = None
        self.bm25 = None
        if self.path and self.path.exists():
            self.chunks = [Chunk(**c) for c in json.loads(self.path.read_text())]
            self._build()

    def _build(self):
        if not self.chunks:
            return
        texts = [c.text for c in self.chunks]
        self.vectors = self.embed(texts)
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])

    def add(self, chunks: list[Chunk]):
        papers = {c.paper for c in chunks}
        self.chunks = [c for c in self.chunks if c.paper not in papers] + chunks
        self._build()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps([asdict(c) for c in self.chunks]))

    def search(self, query: str, mode: str = "hybrid_rerank", k: int = 5, pool: int = 20,
               paper: str | None = None):
        """Return [(chunk, score)], best first."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.chunks:
            return []
        vec = self.vectors @ self.embed([query])[0]
        terms = set(tokenize(query))
        # Passages sharing no word with the query get no keyword rank.
        overlap = np.array([bool(terms & set(tokenize(c.text))) for c in self.chunks])
        kw = np.where(overlap, self.bm25.get_scores(tokenize(query)), -np.inf)
        if paper is not None:
            mine = np.array([c.paper == paper for c in self.chunks])
            vec, kw = np.where(mine, vec, -np.inf), np.where(mine, kw, -np.inf)
        rankings = {"vector": [vec], "bm25": [kw]}.get(mode, [vec, kw])
        fused: dict[int, float] = {}
        for scores in rankings:
            for rank, i in enumerate(np.argsort(-scores, kind="stable")[:pool], 1):
                if np.isfinite(scores[i]):
                    fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank)
        ids = sorted(fused, key=fused.get, reverse=True)
        result = [(self.chunks[i], fused[i]) for i in ids]
        if mode == "hybrid_rerank" and self.rerank:
            scores = self.rerank(query, [c.text for c, _ in result])
            result = sorted(zip([c for c, _ in result], scores), key=lambda x: -x[1])
        return result[:k]
