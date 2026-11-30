"""Speech-to-Text (STT) adapter for Push-to-Talk student questions (Rishi).

Supports:
- Browser live transcript passed as fallback_text (Web Speech API in frontend).
- 'openai': OpenAI Whisper transcription via httpx.
- 'mock': Deterministic sample transcript when no text/API key is provided.
"""

from pathlib import Path
import httpx

from app.config import settings


def transcribe_audio(audio_path: Path | None, fallback_text: str | None = None) -> str:
    """Transcribe a push-to-talk audio recording into text."""
    provider = settings.stt_provider.lower()

    if provider == "openai" and audio_path is not None and audio_path.exists() and settings.openai_api_key:
        with httpx.Client(timeout=45.0) as client:
            with audio_path.open("rb") as f:
                resp = client.post(
                    "https://api.openai.com/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    data={"model": "whisper-1"},
                    files={"file": (audio_path.name, f, "audio/webm")},
                )
            resp.raise_for_status()
            text = resp.json().get("text", "").strip()
            if text:
                return text

    if fallback_text and fallback_text.strip():
        return fallback_text.strip()

    if provider in ("mock", "browser"):
        return "Can you explain how the light-dependent reactions power the Calvin cycle?"

    raise RuntimeError(
        f"Could not transcribe audio with STT_PROVIDER='{settings.stt_provider}'. "
        "Provide OPENAI_API_KEY or send question_text."
    )
