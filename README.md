# ResearchLens

**Evidence-grounded research intelligence & RAG evaluation platform.**

ResearchLens lets you ask questions across a small library of research
papers, but the point of the project isn't the chat interface — it's that
every answer is grounded in cited evidence, and the system measures and
exposes its own retrieval and generation quality instead of just producing
plausible-sounding text.

> Status: **Phase 0 complete** (architecture + scaffold). Built in phases —
> see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full plan and
> current status.

## Why this project exists

Built as a portfolio project to demonstrate applied ML/RAG engineering
skills — retrieval, evaluation, reproducible experimentation, and failure
analysis — rather than just LLM API orchestration. Full rationale and
design in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Stack

FastAPI · sentence-transformers · Chroma · BM25 (`rank_bm25`) ·
cross-encoder reranking · OpenAI API · SQLite · Jupyter · React (later phase)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then add your OPENAI_API_KEY
```

Backend (once Phase 12 is built):
```bash
uvicorn backend.app.api.main:app --reload
```

## Repo structure

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#4-repo-layout).

## Evaluation methodology

Every metric shown in the Evaluation Lab and Evidence Support score is
computed from real experiments against a hand-curated eval set — nothing
is hardcoded or invented. Full method: [`docs/EVALUATION_METHOD.md`](docs/EVALUATION_METHOD.md).

## Roadmap

| Phase | What | Status |
|---|---|---|
| 0 | Architecture + repo scaffold | ✅ done |
| 1 | Environment + dependency setup | ⏳ next |
| 2 | PDF ingestion + metadata extraction | planned |
| 3 | Structure-aware chunking (+ comparison) | planned |
| 4 | Embeddings | planned |
| 5 | Hybrid retrieval (vector + BM25) | planned |
| 6 | Reranking | planned |
| 7 | Grounded answer generation | planned |
| 8 | Citation mapping + evidence support check | planned |
| 9 | Evaluation lab (Recall@K, MRR, faithfulness) | planned |
| 10 | Failure analysis dashboard | planned |
| 11 | Contradiction detection, paper comparison, research gaps, timeline | planned |
| 12 | FastAPI | planned |
| 13 | Frontend | planned |
| 14–16 | Testing, docs, deploy | planned |

## License

MIT (adjust as you prefer).
