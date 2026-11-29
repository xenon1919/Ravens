"""Speech-to-Text (STT) adapter for Push-to-Talk student questions (Person A)."""

from pathlib import Path
from app.config import settings


def transcribe_audio(audio_path: Path, fallback_text: str | None = None) -> str:
    """Transcribe a push-to-talk audio recording into text.

    In mock mode (STT_PROVIDER=mock), returns fallback_text or a realistic sample query
    so the voice Q&A pipeline can be tested end-to-end before API keys are wired.
    """
    if fallback_text and fallback_text.strip():
        return fallback_text.strip()

    if settings.stt_provider == "mock":
        return "Can you explain how the light-dependent reactions power the Calvin cycle?"

    # Hook for OpenAI Whisper / Wispr STT API
    raise NotImplementedError(
        f"STT provider '{settings.stt_provider}' is not wired yet. Implement HTTP call in stt.py."
    )
