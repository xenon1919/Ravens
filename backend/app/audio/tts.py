"""Two-host Text-to-Speech (TTS) synthesizer and audio stitcher (Person A)."""

import math
import struct
import wave
from pathlib import Path

from app.config import settings
from app.contracts import DialogueTurn


def _write_chime_wav(output_path: Path, turns: list[DialogueTurn], speed: float = 1.0) -> None:
    """Generate a valid multi-segment WAV file with distinct pitches for Host A vs Host B.

    Used when TTS_PROVIDER=mock so the browser audio player genuinely plays audio.
    """
    sample_rate = 16000
    duration_per_turn = max(0.35, min(0.8 / speed, 1.0))
    frames = bytearray()

    for turn in turns:
        freq = 440.0 if turn.speaker == "host_a" else 554.37
        num_samples = int(sample_rate * duration_per_turn)
        for i in range(num_samples):
            envelope = min(1.0, i / 400.0) * min(1.0, (num_samples - i) / 400.0)
            sample = int(8000 * envelope * math.sin(2.0 * math.pi * freq * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        # Short pause between hosts
        frames.extend(b"\x00\x00" * int(sample_rate * 0.12))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def synthesize_dialogue(
    episode_id: str, turns: list[DialogueTurn], speed: float = 1.0
) -> str:
    """Convert a two-host dialogue script into a stitched audio file and return its URL path."""
    audio_dir = settings.storage_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    output_file = audio_dir / f"{episode_id}.wav"

    if settings.tts_provider == "mock":
        _write_chime_wav(output_file, turns, speed=speed)
        return f"/media/audio/{episode_id}.wav"

    # Hook for ElevenLabs / OpenAI two-voice TTS synthesis + pydub/ffmpeg concatenation
    raise NotImplementedError(
        f"TTS provider '{settings.tts_provider}' is not wired yet. Implement synthesis in tts.py."
    )


def synthesize_reply(reply_id: str, text: str, speed: float = 1.0) -> str:
    """Synthesize a single-host voice answer for push-to-talk Q&A."""
    return synthesize_dialogue(
        episode_id=f"reply_{reply_id}",
        turns=[DialogueTurn(speaker="host_a", text=text)],
        speed=speed,
    )
