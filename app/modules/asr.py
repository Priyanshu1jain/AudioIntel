import numpy as np
# whisper moved inside transcribe_audio()

# Global variable to store the loaded model.
_model = None
MAX_ASR_DURATION = 60


def transcribe_audio(audio: np.ndarray, sr: int, fast_mode: bool = True) -> str:
    """
    Transcribe the given audio waveform using OpenAI Whisper tiny.en model.

    Args:
        audio: Preprocessed audio array (float32, normalized).
        sr: Sample rate. Whisper expects 16000 Hz.
        fast_mode: If True, uses optimizations for faster CPU inference.

    Returns:
        Transcribed text string.
    """
    global _model

    if _model is None:
        import whisper
        print("Loading Whisper 'tiny.en' model for speed...", flush=True)
        _model = whisper.load_model("tiny.en", device="cpu")
        print("Whisper 'tiny.en' model loaded.", flush=True)

    audio = audio.astype(np.float32)

    if len(audio) > int(MAX_ASR_DURATION * sr):
        audio = audio[: int(MAX_ASR_DURATION * sr)]
        print(f"[asr] Limiting audio to {MAX_ASR_DURATION}s for speed", flush=True)

    try:
        result = _model.transcribe(
            audio,
            language="en",
            task="transcribe",
            temperature=0.0,
            verbose=False,
            no_speech_threshold=0.6
        )
    except Exception as e:
        print(f"[asr] Error during transcription: {e}, retrying with default settings...", flush=True)
        result = _model.transcribe(audio, language="en")

    return result.get("text", "").strip()
