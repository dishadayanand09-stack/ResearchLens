"""
Central configuration for ResearchLens.

Everything that a component needs to know about *where things live* or
*which model to use* comes from here, loaded from environment variables
(see .env.example). This keeps every pipeline stage swappable without
touching code — e.g. changing EMBEDDING_MODEL to compare two embedding
models in notebooks/03_embedding_comparison.ipynb.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Local ML models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    chroma_persist_dir: str = "./data/processed/chroma"
    sqlite_db_path: str = "./data/processed/researchlens.db"

    # Retrieval defaults — deliberately configurable per-request too,
    # so experiments can override them without redeploying.
    retrieval_top_k: int = 20
    rerank_top_n: int = 5


settings = Settings()
