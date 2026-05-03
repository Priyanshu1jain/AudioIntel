"""
preprocessing.py — Phase 2: Audio Preprocessing Module
-------------------------------------------------------
Handles all audio loading, normalization, resampling, and feature extraction.
This module is the first step in the AudioIntel pipeline.

Every audio file received from the user passes through here before
being sent to Model A (noise removal) or any other module.
"""

import librosa
import numpy as np
import soundfile as sf
import os

# Target sample rate for all models in our pipeline
TARGET_SR = 16000


def load_audio(filepath: str) -> tuple[np.ndarray, int]:
    """
    Load an audio file from disk.
    Supports WAV, MP3, FLAC, OGG, and most common formats via librosa.

    Args:
        filepath: Absolute path to the audio file.

    Returns:
        (audio_array, sample_rate) — numpy float32 array (mono), integer sr.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    # mono=True forces single channel, sr=None preserves original sample rate
    audio, sr = librosa.load(filepath, sr=None, mono=True)
    return audio, sr


def normalize(audio: np.ndarray) -> np.ndarray:
    """
    Normalize audio amplitude to the range [-1, 1].
    Prevents clipping and ensures consistent input levels for all models.

    Args:
        audio: Raw float32 audio array.

    Returns:
        Normalized float32 audio array.
    """
    if audio is None or len(audio) == 0:
        return audio
    max_val = np.max(np.abs(audio))
    if max_val < 1e-7:
        return audio  # Silence — return as-is to avoid division by zero
    return audio / max_val


def resample(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """
    Resample audio to the pipeline's target sample rate (default 16kHz).
    All models (Whisper, SER, etc.) expect 16kHz input.

    Args:
        audio:     Float32 audio array.
        orig_sr:   Original sample rate of the audio.
        target_sr: Desired sample rate (default: 16000 Hz).

    Returns:
        Resampled float32 audio array.
    """
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def extract_mel_spectrogram(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Extract a Log-Mel Spectrogram from the audio.
    Used as input for models that consume image-like feature maps (e.g., Model A or B).

    Args:
        audio: Float32 audio array at 16kHz.
        sr:    Sample rate (should be TARGET_SR).

    Returns:
        Log-Mel Spectrogram as a 2D numpy array (n_mels x time_frames).
    """
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128,
        fmax=8000
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel


def preprocess(filepath: str, max_duration_sec: int = 120) -> dict:
    """
    Full preprocessing pipeline.
    Runs load → normalize → resample → mel spectrogram in one call.
    This is what routes.py calls.

    Args:
        filepath: Path to the uploaded audio file.

    Returns:
        dict with keys:
            'audio'      — float32 numpy array at 16kHz (for Whisper, SER, Model A)
            'sr'         — int, sample rate (always TARGET_SR = 16000)
            'mel'        — 2D numpy array, log-mel spectrogram (for Model A/B if needed)
            'duration'   — float, duration in seconds
            'orig_sr'    — int, original sample rate before resampling
    """
    audio_raw, orig_sr = load_audio(filepath)
    audio_norm = normalize(audio_raw)
    audio_resampled = resample(audio_norm, orig_sr, TARGET_SR)
    duration = len(audio_resampled) / TARGET_SR

    # OPTIMIZATION: Limit to max_duration for faster processing
    if duration > max_duration_sec:
        max_samples = int(max_duration_sec * TARGET_SR)
        audio_resampled = audio_resampled[:max_samples]
        duration = max_duration_sec
        print(f"[preprocessing] Limited audio to {max_duration_sec}s for speed", flush=True)

    return {
        'audio': audio_resampled,
        'sr': TARGET_SR,
        'duration': round(duration, 2),
        'orig_sr': orig_sr
    }
