from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")


class Settings(BaseSettings):
    docs_path: Path = ROOT_DIR / "docs"
    chroma_path: Path = ROOT_DIR / "db" / "chroma_db"
    collection_name: str | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "google"
    google_model: str = "gemini-2.5-flash"
    openai_model: str = "gpt-4o-mini"
    groq_model: str = "llama-3.3-70b-versatile"
    top_k: int = 5
    min_evidence_score: float = 0.52
    max_agent_steps: int = 3

    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
