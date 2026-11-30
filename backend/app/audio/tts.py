"""Two-host Text-to-Speech (TTS) synthesizer and audio stitcher (Rishi).

Supports:
- 'sapi': Offline Windows System.Speech two-voice synthesis (Zira + David), ideal for local POC demos.
- 'openai': OpenAI Audio Speech API ('nova' + 'onyx') via httpx.
- 'elevenlabs': ElevenLabs two-voice synthesis via httpx.
- 'mock': Fast deterministic chime WAV for automated tests.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import math
import os
import platform
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

import httpx

from app.config import settings
from app.contracts import DialogueTurn


def _write_chime_wav(output_path: Path, turns: list[DialogueTurn], speed: float = 1.0) -> None:
    """Generate a valid multi-segment WAV file with distinct pitches for Host A vs Host B."""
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
        frames.extend(b"\x00\x00" * int(sample_rate * 0.12))

    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def _stitch_wav_segments(segment_paths: list[Path], output_path: Path, pause_sec: float = 0.25) -> None:
    """Concatenate PCM WAV segments into one audio file with natural conversational pauses."""
    if not segment_paths:
        raise ValueError("No audio segments to stitch.")

    frames = bytearray()
    params = None

    for idx, seg in enumerate(segment_paths):
        with wave.open(str(seg), "rb") as wf:
            if params is None:
                params = wf.getparams()
            frames.extend(wf.readframes(wf.getnframes()))
            if idx < len(segment_paths) - 1:
                silence_frames = int(params.framerate * pause_sec) * params.nchannels * params.sampwidth
                frames.extend(b"\x00" * silence_frames)

    assert params is not None
    with wave.open(str(output_path), "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        out.writeframes(bytes(frames))


def _synthesize_sapi_wav(output_path: Path, turns: list[DialogueTurn], speed: float) -> None:
    """Synthesize two distinct voices offline via Windows System.Speech."""
    # Map speed 0.75..1.5 to SAPI rate -3..+4
    sapi_rate = max(-5, min(5, round((speed - 1.0) * 8)))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        manifest = []
        for idx, turn in enumerate(turns):
            seg_path = tmp_dir / f"turn_{idx}.wav"
            manifest.append(
                {
                    "speaker": turn.speaker,
                    "text": turn.text,
                    "out": str(seg_path),
                }
            )
        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        ps_script = f"""
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = $synth.GetInstalledVoices() | ForEach-Object {{ $_.VoiceInfo.Name }}
$voiceA = if ($voices -contains 'Microsoft Zira Desktop') {{ 'Microsoft Zira Desktop' }} else {{ $voices[0] }}
$voiceB = if ($voices -contains 'Microsoft David Desktop') {{ 'Microsoft David Desktop' }} else {{ $voices[-1] }}
$synth.Rate = {sapi_rate}
$items = Get-Content -Raw -Encoding UTF8 '{manifest_path}' | ConvertFrom-Json
foreach ($item in $items) {{
    $targetVoice = if ($item.speaker -eq 'host_a') {{ $voiceA }} else {{ $voiceB }}
    $synth.SelectVoice($targetVoice)
    $synth.SetOutputToWaveFile($item.out)
    $synth.Speak($item.text)
    $synth.SetOutputToNull()
}}
$synth.Dispose()
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"SAPI TTS failed: {proc.stderr.strip()}")

        segments = [Path(item["out"]) for item in manifest if Path(item["out"]).exists()]
        _stitch_wav_segments(segments, output_path)


def _synthesize_openai_wav(output_path: Path, turns: list[DialogueTurn], speed: float) -> None:
    """Synthesize two-host dialogue via OpenAI Speech API ('nova' + 'onyx')."""
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when TTS_PROVIDER=openai.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        segments: list[Path] = []
        with httpx.Client(timeout=60.0) as client:
            for idx, turn in enumerate(turns):
                voice = "nova" if turn.speaker == "host_a" else "onyx"
                resp = client.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={
                        "model": "tts-1",
                        "voice": voice,
                        "input": turn.text,
                        "speed": max(0.75, min(1.5, speed)),
                        "response_format": "wav",
                    },
                )
                resp.raise_for_status()
                seg_path = tmp_dir / f"turn_{idx}.wav"
                # Validate readable wav buffer
                with wave.open(io.BytesIO(resp.content), "rb"):
                    pass
                seg_path.write_bytes(resp.content)
                segments.append(seg_path)
        _stitch_wav_segments(segments, output_path)


def _synthesize_elevenlabs_mp3(output_path: Path, turns: list[DialogueTurn]) -> None:
    """Synthesize two-host dialogue via ElevenLabs API and concatenate MP3 chunks."""
    if not settings.elevenlabs_api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is required when TTS_PROVIDER=elevenlabs.")

    voice_a = settings.host_a_voice_id or "21m00Tcm4TlvDq8ikWAM"
    voice_b = settings.host_b_voice_id or "ErXwobaYiN019PkySvjV"
    audio_bytes = bytearray()

    with httpx.Client(timeout=60.0) as client:
        for turn in turns:
            voice_id = voice_a if turn.speaker == "host_a" else voice_b
            resp = client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": settings.elevenlabs_api_key,
                    "Accept": "audio/mpeg",
                    "Content-Type": "application/json",
                },
                json={"text": turn.text, "model_id": "eleven_multilingual_v2"},
            )
            resp.raise_for_status()
            audio_bytes.extend(resp.content)

    output_path.write_bytes(bytes(audio_bytes))


def _synthesize_edge_mp3(output_path: Path, turns: list[DialogueTurn], speed: float = 1.0) -> None:
    """Synthesize two-host Indian neural voices concurrently via edge-tts (zero API keys)."""
    import edge_tts

    pct = round((max(0.75, min(1.5, speed)) - 1.0) * 100)
    rate_str = f"{pct:+d}%"
    per_call_timeout = 6.0 if os.environ.get("VERCEL") else 30.0

    async def _one_turn(turn: DialogueTurn) -> bytes:
        voice = "en-IN-NeerjaExpressiveNeural" if turn.speaker == "host_a" else "en-IN-PrabhatNeural"
        comm = edge_tts.Communicate(turn.text, voice=voice, rate=rate_str)
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    async def _run() -> bytes:
        parts = await asyncio.wait_for(
            asyncio.gather(*(_one_turn(t) for t in turns)),
            timeout=per_call_timeout,
        )
        return b"".join(parts)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        data = pool.submit(asyncio.run, _run()).result(timeout=per_call_timeout + 2.0)
    if not data:
        raise RuntimeError("edge-tts returned empty audio.")
    output_path.write_bytes(data)


def effective_tts_provider() -> str:
    """Return active TTS provider after resolving 'auto' for the host environment."""
    provider = settings.tts_provider.lower()
    if provider == "auto":
        try:
            import edge_tts  # noqa: F401
            return "edge"
        except ImportError:
            return "sapi" if platform.system() == "Windows" else "mock"
    return provider


def _format_audio_url(file_path: Path, media_url: str, mime: str) -> str:
    """Return inline data URI on stateless serverless (Vercel), or static /media path locally."""
    if os.environ.get("VERCEL"):
        encoded = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    return media_url


def synthesize_dialogue(
    episode_id: str, turns: list[DialogueTurn], speed: float = 1.0
) -> str:
    """Convert a two-host dialogue script into a stitched audio file and return its URL path."""
    audio_dir = settings.storage_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    provider = effective_tts_provider()

    if provider == "elevenlabs":
        output_file = audio_dir / f"{episode_id}.mp3"
        _synthesize_elevenlabs_mp3(output_file, turns)
        return _format_audio_url(output_file, f"/media/audio/{episode_id}.mp3", "audio/mpeg")

    if provider == "edge":
        output_file = audio_dir / f"{episode_id}.mp3"
        try:
            _synthesize_edge_mp3(output_file, turns, speed=speed)
            return _format_audio_url(output_file, f"/media/audio/{episode_id}.mp3", "audio/mpeg")
        except Exception:
            pass  # Fall back to local SAPI or mock chime if offline

    output_file = audio_dir / f"{episode_id}.wav"
    if provider in ("auto", "edge", "sapi"):
        try:
            _synthesize_sapi_wav(output_file, turns, speed=speed)
        except Exception:
            _write_chime_wav(output_file, turns, speed=speed)
    elif provider == "openai":
        _synthesize_openai_wav(output_file, turns, speed=speed)
    elif provider == "mock":
        _write_chime_wav(output_file, turns, speed=speed)
    else:
        raise ValueError(f"Unsupported TTS_PROVIDER '{settings.tts_provider}'.")

    return _format_audio_url(output_file, f"/media/audio/{episode_id}.wav", "audio/wav")


def synthesize_reply(reply_id: str, text: str, speed: float = 1.0) -> str:
    """Synthesize a single-host voice answer for push-to-talk Q&A."""
    return synthesize_dialogue(
        episode_id=f"reply_{reply_id}",
        turns=[DialogueTurn(speaker="host_a", text=text)],
        speed=speed,
    )
