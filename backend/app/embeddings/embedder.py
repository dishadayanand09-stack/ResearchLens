"""Local sentence-transformers embeddings (model downloads on first use)."""
from functools import lru_cache
import numpy as np
from backend.app.core.config import settings


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model)


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(_model().encode(texts, normalize_embeddings=True))
