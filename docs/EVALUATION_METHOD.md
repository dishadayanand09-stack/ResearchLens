# Evaluation Methodology

This document defines, precisely, how every number shown in ResearchLens is
computed. Nothing here is an LLM guessing a percentage — each metric has a
formula and a data source. This file gets filled in with real formulas as
each phase is built; the definitions below are the design contract that the
Phase 9 implementation must satisfy.

## Retrieval metrics (computed against `data/eval_dataset/`)

- **Recall@K** — of the chunks manually labeled as relevant for a question,
  what fraction appear in the top K retrieved results.
- **Precision@K** — of the top K retrieved chunks, what fraction are labeled
  relevant.
- **Hit Rate** — fraction of eval questions for which at least one relevant
  chunk appears in the top K.
- **MRR (Mean Reciprocal Rank)** — average of 1/rank of the first relevant
  chunk across eval questions.

These require a **hand-labeled eval set**: for each question, you (the
author) mark which chunk IDs actually answer it. This is manual, real work —
that's the point; it's what makes the metrics trustworthy instead of
invented.

## Evidence Support score (per generated answer)

For each sentence/claim in the generated answer:
1. Compute embedding similarity between the claim and each cited evidence
   passage.
2. A claim is **supported** if its max similarity to its cited evidence
   exceeds a fixed threshold (tuned once on a labeled sample, documented
   here once chosen — not adjusted per-answer to make numbers look good).
3. A claim with no citation, or whose cited evidence falls below threshold,
   is **unsupported**.

```
Evidence Support % = supported_claims / total_claims
```

This is a heuristic, not ground truth — the README and UI must say so
explicitly ("estimated support based on semantic similarity to cited
evidence," not "accuracy").

## Confidence (High / Medium / Low)

Computed from a small weighted combination of:
- top-1 retrieval similarity score
- number of evidence passages retrieved above a relevance threshold
- agreement (embedding similarity) between the top retrieved passages
- the Evidence Support % above

Exact weights and thresholds are tuned and logged in
`notebooks/06_rag_evaluation.ipynb` once real data exists — not chosen
arbitrarily and left unexamined.

## Latency

Wall-clock time per pipeline stage (ingestion, embedding, retrieval,
reranking, generation), captured with a simple stage timer in
`backend/app/core/` and logged per query.

## What this file explicitly rules out

- No hardcoded "Evidence Support: 87%" anywhere in code or demo data.
- No confidence label without the underlying signals available to show.
- No claim of "accuracy" — this system estimates faithfulness to retrieved
  evidence, not ground-truth correctness, and the UI/docs must not blur
  that distinction.
