"""Estimated support: similarity between each claim and the evidence it cites."""
import re

THRESHOLD = 0.5  # provisional: tune on a labelled sample before quoting results


def check_support(answer: str, chunks: list, embed, threshold: float = THRESHOLD) -> dict:
    claims = []
    for sentence in re.split(r"(?<=\])\.?\s+|(?<=[.!?])\s+(?!\[)", answer.strip()):
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", sentence)]
        text = re.sub(r"\s*\[\d+\]", "", sentence).strip(" .")
        if not text:
            continue
        sources = [chunks[n - 1].text for n in cited if 0 < n <= len(chunks)]
        score = 0.0
        if sources:
            vectors = embed([text] + sources)
            score = float(max(vectors[1:] @ vectors[0]))
        claims.append({"claim": text, "citations": cited, "score": round(score, 3),
                       "supported": bool(sources) and score >= threshold})
    supported = sum(c["supported"] for c in claims)
    return {"claims": claims, "support_percent": round(100 * supported / len(claims), 1) if claims else 0.0}
