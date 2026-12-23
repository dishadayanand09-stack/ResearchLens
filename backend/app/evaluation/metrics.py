def score_query(retrieved: list[str], relevant: list[str], k: int) -> dict:
    top = retrieved[:k]
    hits = [i for i, cid in enumerate(top, 1) if cid in relevant]
    return {"recall": len(hits) / len(relevant) if relevant else 0.0,
            "precision": len(hits) / k,
            "hit_rate": float(bool(hits)),
            "mrr": 1 / hits[0] if hits else 0.0}


def evaluate(index, questions: list[dict], mode: str, k: int = 5) -> dict:
    rows = [score_query([c.id for c, _ in index.search(q["question"], mode, k)], q["relevant_chunk_ids"], k)
            for q in questions]
    return {m: round(sum(r[m] for r in rows) / len(rows), 3) for m in rows[0]} if rows else {}
