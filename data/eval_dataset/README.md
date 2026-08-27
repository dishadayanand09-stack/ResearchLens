# Evaluation dataset

This folder holds your hand-curated eval questions — the ground truth that
makes the Recall@K / MRR / faithfulness numbers in the Evaluation Lab real
instead of invented.

Populated in Phase 9. Format (one JSON file per question) will be:

```json
{
  "id": "q001",
  "question": "What dataset did Paper X use for evaluation?",
  "source_paper": "paper_x.pdf",
  "relevant_chunk_ids": ["paper_x__p4__s2__c3"],
  "expected_answer_summary": "ImageNet-1k, ~1.28M training images",
  "difficulty": "easy"
}
```

You write these by hand after reading the papers — that manual step is
what gives the metrics credibility.
