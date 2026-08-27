# ResearchLens — Architecture

## 1. What this project is

ResearchLens is **not** a "chat with your PDF" app. It is a system for asking
questions across a small library of research papers where **every answer is
grounded in retrieved evidence**, and the system **measures and reports its
own retrieval/generation quality** instead of just producing plausible text.

The thing that makes this defensible in an ATRISI interview is not the chat
UI — it's that you can open the evaluation lab and say "here is Recall@5 for
vector-only vs hybrid vs hybrid+rerank, measured on a 30-question eval set I
built myself, and here is why hybrid+rerank won."

## 2. Pipeline (end to end)

```
PDF upload
   │
   ▼
[1] Ingestion            parse PDF → clean text → extract metadata
   │                     (title, authors, year, sections, page map)
   ▼
[2] Chunking              structure-aware chunking (section/paragraph aware,
   │                      NOT naive fixed-size), tagged with paper/page/section
   ▼
[3] Embedding              sentence-transformers embedding model, batched,
   │                       cached to disk so re-runs are cheap
   ▼
[4] Indexing               Chroma (vector) + BM25 index (keyword) built side
   │                       by side over the same chunks
   ▼
[5] Query routing          classify the query (factual / comparison /
   │                       contradiction / research-gap / summarization)
   ▼
[6] Hybrid retrieval        vector search + BM25 search → merged candidate set
   │                        (configurable weighting)
   ▼
[7] Reranking                cross-encoder reranks candidates, top-N kept
   │                         as "evidence"
   ▼
[8] Generation (OpenAI)      LLM answers using ONLY the selected evidence,
   │                         forced to cite [Paper, Page, Section] per claim
   ▼
[9] Evidence/support check    each claim in the answer is checked against the
   │                          cited evidence → supported / unsupported /
   │                          missing → Evidence Support % (reproducible,
   │                          not invented — see docs/EVALUATION_METHOD.md)
   ▼
[10] Confidence scoring        computed from retrieval similarity, evidence
   │                            agreement, and support score — NOT a made-up
   │                            LLM-reported number
   ▼
[11] Logging                    every query logged with latency per stage,
                                 retrieval scores, support score, and outcome
                                 → feeds the Failure Analysis Dashboard
```

Every numbered stage is its own Python module under `backend/app/<stage>/`
with a narrow interface, specifically so chunking strategies, retrieval
modes, and rerankers can be swapped and A/B compared in the evaluation
notebooks without touching the rest of the pipeline.

## 3. Finalized tech stack

| Layer | Choice | Why |
|---|---|---|
| Backend API | FastAPI | async, typed, auto-docs, matches JD |
| LLM | OpenAI API (`gpt-4o-mini` default, configurable) | chosen by you |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | small, fast, local, no API cost, good enough to show retrieval-quality deltas |
| Vector store | Chroma (local, embedded, no server to run) | chosen by you |
| Keyword retrieval | `rank_bm25` | simple, no server, easy to reason about |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) | lightweight cross-encoder, CPU-friendly |
| Metadata/log DB | SQLite via SQLAlchemy | zero-setup, fine for a portfolio project |
| PDF parsing | PyMuPDF (`fitz`) or `pypdf` fallback | section/page-aware extraction |
| Experiments | Jupyter notebooks under `notebooks/` | reproducible, numbered by phase |
| Frontend | React + Vite (built in Phase 13) | kept deliberately simple per your own spec |

This is a **local-first** stack: nothing but the LLM call needs the internet
at request time, so you can develop and evaluate everything else offline.

## 4. Repo layout

```
researchlens/
├── backend/
│   └── app/
│       ├── ingestion/        Phase 2 — PDF parsing + metadata
│       ├── chunking/         Phase 3 — chunking strategies
│       ├── embeddings/       Phase 4 — embedding generation + cache
│       ├── retrieval/        Phase 5 — vector + BM25 + hybrid merge
│       ├── reranking/        Phase 6 — cross-encoder rerank
│       ├── generation/       Phase 7 — grounded answer generation
│       ├── evidence/         Phase 8 — citation mapping + support check
│       ├── evaluation/       Phase 9 — metrics: Recall@K, MRR, faithfulness
│       ├── failure_analysis/ Phase 10 — failure classification + logging
│       ├── routing/          Phase 19 — query classifier/router
│       ├── db/               SQLAlchemy models + session
│       ├── models/           Pydantic schemas
│       ├── core/             config, logging, latency timer
│       └── api/              Phase 12 — FastAPI routes
│   └── tests/
├── notebooks/                 Phase 16 — numbered experiment notebooks
├── data/
│   ├── raw_pdfs/               user-uploaded source PDFs (gitignored)
│   ├── processed/               parsed/chunked intermediate output (gitignored)
│   └── eval_dataset/            your hand-curated eval set (committed — this
│                                 is a real project artifact, not junk)
├── frontend/                   Phase 13 — React research workspace
├── docs/
│   ├── ARCHITECTURE.md         this file
│   └── EVALUATION_METHOD.md    exact, reproducible definition of every metric
├── scripts/                     one-off setup/reset scripts
├── requirements.txt
├── .env.example
└── README.md
```

## 5. What's genuinely ML vs. plumbing (say this explicitly in interviews)

**Genuine ML/IR components:**
- embedding-based semantic retrieval + comparison of embedding models
- BM25 keyword retrieval and hybrid fusion tuning
- cross-encoder reranking
- evaluation metrics (Recall@K, Precision@K, Hit Rate, MRR) computed from
  an actual labeled eval set you build
- query classification/routing (a small trained or rule-based classifier)
- evidence/support scoring (claim-vs-evidence similarity, not vibes)

**Traditional software engineering (still worth naming, just don't call it ML):**
- FastAPI orchestration, PDF parsing, SQLite logging, React frontend, the
  LLM call itself (calling GPT-4o-mini is not ML work — what you do with
  its output and how you constrain/verify it is).

## 6. Status

Phase 0 (this document + repo scaffold) — **done**.
Next: Phase 1 — environment setup, dependency pinning, Git init.
