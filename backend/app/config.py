"""Application settings loaded from environment variables."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[1]
IS_VERCEL = bool(os.environ.get("VERCEL"))
DEFAULT_STORAGE = Path("/tmp/ravens_storage") if IS_VERCEL else BASE_DIR / "storage"


class Settings(BaseSettings):
    """Central configuration for Ravens."""

    app_name: str = "Ravens"
    use_mock_ai: bool = True
    database_url: str = f"sqlite:///{(DEFAULT_STORAGE / 'ravens.db').as_posix()}"
    storage_dir: Path = DEFAULT_STORAGE

    # AI / RAG settings (Kirti)
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Speech settings (Rishi)
    stt_provider: str = "browser"
    tts_provider: str = "auto"
    elevenlabs_api_key: str = ""
    host_a_voice_id: str = ""
    host_b_voice_id: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
(settings.storage_dir / "pdfs").mkdir(parents=True, exist_ok=True)
(settings.storage_dir / "audio").mkdir(parents=True, exist_ok=True)
