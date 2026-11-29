"""Application settings loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Central configuration for Ravens RevisionRadio."""

    app_name: str = "Ravens RevisionRadio"
    use_mock_ai: bool = True
    database_url: str = f"sqlite:///{(BASE_DIR / 'storage' / 'ravens.db').as_posix()}"
    storage_dir: Path = BASE_DIR / "storage"

    # AI / RAG settings (Kirti)
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Speech settings (Rishi)
    stt_provider: str = "mock"
    tts_provider: str = "mock"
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
