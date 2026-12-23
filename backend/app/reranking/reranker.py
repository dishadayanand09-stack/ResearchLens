from functools import lru_cache
from backend.app.core.config import settings


@lru_cache
def _model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings.reranker_model)


def rerank(query: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _model().predict([(query, t) for t in texts])]
