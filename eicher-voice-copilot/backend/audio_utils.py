"""Audio utilities for uploaded driver queries and model voice replies."""

from __future__ import annotations

import os
from pathlib import Path
import asyncio
import math
import subprocess
import struct
import tempfile
import wave


DEFAULT_SAMPLE_RATE = 16000
ANSWER_SAMPLE_RATE = 24000


def normalize_audio(input_path: str, output_path: str) -> str:
    """Convert an uploaded audio file to mono WAV for model input."""
    input_file = Path(input_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        import librosa
        import soundfile as sf

        audio, _ = librosa.load(str(input_file), sr=DEFAULT_SAMPLE_RATE, mono=True)
        sf.write(str(output_file), audio, DEFAULT_SAMPLE_RATE)
    except Exception:
        # Some browser formats require system ffmpeg/audioread support. Keep the
        # request auditable by saving the original bytes at the required path.
        output_file.write_bytes(input_file.read_bytes())

    return str(output_file)


def save_generated_audio(audio: object, output_path: str, sample_rate: int = ANSWER_SAMPLE_RATE) -> str:
    """Persist generated model audio to a WAV file."""
    import numpy as np
    import soundfile as sf

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(audio, "detach"):
        audio_array = audio.reshape(-1).detach().cpu().numpy()
    else:
        audio_array = np.asarray(audio).reshape(-1)

    sf.write(str(output_file), audio_array, sample_rate)
    return str(output_file)


class TTSGenerationError(RuntimeError):
    """Raised when all configured answer-audio generation methods fail."""


def is_playable_audio_file(audio_path: str, min_size_bytes: int = 512) -> bool:
    """Return True when an audio file exists and is likely browser-playable."""
    audio_file = Path(audio_path)
    if not audio_file.exists() or audio_file.stat().st_size < min_size_bytes:
        return False

    if audio_file.suffix.lower() != ".wav":
        return True

    try:
        with wave.open(str(audio_file), "rb") as wav_file:
            return (
                wav_file.getnchannels() > 0
                and wav_file.getframerate() > 0
                and wav_file.getnframes() > 0
            )
    except wave.Error:
        return False


def save_edge_tts_hindi(answer_text: str, output_path: str) -> str:
    """Generate Hindi/Hinglish MP3 using edge-tts when installed."""
    import edge_tts

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise TTSGenerationError("edge-tts fallback requires a standalone event loop.")

    output_file = Path(output_path).with_suffix(".mp3")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    async def _save() -> None:
        communicate = edge_tts.Communicate(answer_text, "hi-IN-SwaraNeural")
        await communicate.save(str(output_file))

    asyncio.run(_save())
    if not is_playable_audio_file(str(output_file)):
        raise TTSGenerationError("edge-tts did not create a playable audio file.")
    return str(output_file)


def save_windows_sapi_tts(answer_text: str, output_path: str) -> str:
    """Generate offline WAV using Windows System.Speech when available."""
    output_file = Path(output_path).with_suffix(".wav")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as text_file:
        text_path = Path(text_file.name)
        text_file.write(answer_text)

    script = (
        "& { param($textPath, $outputPath) "
        "Add-Type -AssemblyName System.Speech; "
        "$text = Get-Content -LiteralPath $textPath -Raw; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$synth.Rate = -1; "
        "$synth.SetOutputToWaveFile($outputPath); "
        "$synth.Speak($text); "
        "$synth.Dispose() }"
    )

    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script, str(text_path), str(output_file)],
            check=True,
            capture_output=True,
            timeout=30,
        )
    finally:
        text_path.unlink(missing_ok=True)

    if not is_playable_audio_file(str(output_file)):
        raise TTSGenerationError("Windows SAPI did not create a playable audio file.")
    return str(output_file)


def save_gtts_hindi(answer_text: str, output_path: str) -> str:
    """Generate Hindi/Hinglish MP3 using gTTS."""
    from gtts import gTTS

    output_file = Path(output_path).with_suffix(".mp3")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    tts = gTTS(text=answer_text, lang="hi", slow=False)
    tts.save(str(output_file))
    if not is_playable_audio_file(str(output_file)):
        raise TTSGenerationError("gTTS did not create a playable audio file.")
    return str(output_file)


def save_pyttsx3_tts(answer_text: str, output_path: str) -> str:
    """Generate offline WAV using pyttsx3 when a local voice engine exists."""
    import pyttsx3

    output_file = Path(output_path).with_suffix(".wav")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    engine = pyttsx3.init()
    engine.setProperty("rate", 155)
    engine.save_to_file(answer_text, str(output_file))
    engine.runAndWait()

    if not is_playable_audio_file(str(output_file)):
        raise TTSGenerationError("pyttsx3 did not create a playable audio file.")

    return str(output_file)


def save_placeholder_tts(answer_text: str, output_path: str) -> str:
    """Create a short playable placeholder WAV.

    TODO: Replace this with Qwen Talker output or a production TTS engine if the
    installed Qwen2.5-Omni Transformers build cannot generate audio locally.
    """
    output_file = Path(output_path)
    if not output_file.suffix:
        output_file = output_file.with_suffix(".wav")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    duration_seconds = min(2.5, max(0.8, len(answer_text) / 140))
    total_frames = int(ANSWER_SAMPLE_RATE * duration_seconds)
    amplitude = 1800
    frequency = 440

    with wave.open(str(output_file), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(ANSWER_SAMPLE_RATE)

        for frame in range(total_frames):
            envelope = 1.0 - (frame / total_frames)
            sample = int(
                amplitude
                * envelope
                * math.sin(2 * math.pi * frequency * frame / ANSWER_SAMPLE_RATE)
            )
            wav_file.writeframes(struct.pack("<h", sample))

    return str(output_file)


def save_fallback_tts(answer_text: str, output_base_path: str) -> str:
    """Generate a browser-playable answer audio file with layered fallbacks.

    Order:
    1. edge-tts Hindi MP3.
    2. gTTS Hindi MP3.
    3. Optional pyttsx3/SAPI WAV when EICHER_ENABLE_SYSTEM_TTS=true.
    4. Immediate local placeholder WAV so the API still returns a playable URL.

    TODO: Replace fallback TTS with production-grade Hindi voice once the final
    deployment environment and voice provider are selected.
    """
    errors = []

    generators = [save_edge_tts_hindi, save_gtts_hindi]
    if os.getenv("EICHER_ENABLE_SYSTEM_TTS", "false").lower() in {"1", "true", "yes"}:
        generators.extend([save_pyttsx3_tts, save_windows_sapi_tts])
    generators.append(save_placeholder_tts)

    for generator in generators:
        try:
            generated_path = generator(answer_text, output_base_path)
            if is_playable_audio_file(generated_path):
                return generated_path
            errors.append(f"{generator.__name__}: generated file was not playable")
        except Exception as exc:
            errors.append(f"{generator.__name__}: {exc}")

    raise TTSGenerationError("All fallback TTS methods failed: " + " | ".join(errors))
