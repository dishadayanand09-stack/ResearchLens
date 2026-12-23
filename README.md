# ResearchLens

**Evidence-grounded research intelligence & RAG evaluation platform.**

ResearchLens lets you ask questions across a small library of research
papers, but the point of the project isn't the chat interface — it's that
every answer is grounded in cited evidence, and the system measures and
exposes its own retrieval and generation quality instead of just producing
plausible-sounding text.

> Status: core pipeline working: PDF upload, chunking, hybrid retrieval, reranking,
> cited answers, evidence support, evaluation script, API and web page.

## Why this project exists

Built as a portfolio project to demonstrate applied ML/RAG engineering
skills — retrieval, evaluation, reproducible experimentation, and failure
analysis — rather than just LLM API orchestration. Full rationale and
design in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Stack

FastAPI, sentence-transformers, NumPy vector search, BM25, cross-encoder reranking,
OpenAI API (optional), SQLite.

## Run

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional: add OPENAI_API_KEY
uvicorn backend.app.api.main:app --reload
```

Open http://127.0.0.1:8000. Without an API key, answers are the retrieved passages
themselves, so their support score says nothing about answer quality.

## Test and evaluate

```bash
python -m pytest
python -m scripts.evaluate      # needs labelled questions in data/eval_dataset/
```

## Limitations and roadmap

- No results are published yet: the evaluation set still has to be labelled by hand.
- Evidence support is a similarity heuristic with an untuned threshold, not accuracy.
- Vectors are recomputed at startup (no Chroma persistence yet).
- Planned: query routing, confidence score, paper comparison, contradiction detection,
  research gaps, timeline, notebooks, React frontend, deployment.

See [architecture](docs/ARCHITECTURE.md) and [evaluation method](docs/EVALUATION_METHOD.md).
