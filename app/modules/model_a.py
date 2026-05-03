"""
model_a.py — Teammate's Noise Removal / Source Separation Model
--------------------------------------------------------------------------
This module uses the 'htdemucs' model from the demucs package to isolate
clean speech (vocals) from background noise.

Input:  audio (np.ndarray, float32, 16kHz mono), sr (int)
Output: np.ndarray — clean speech audio (float32, 16kHz mono)
"""

import numpy as np
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

# Load model globally to avoid reloading on every API request
# Note: First time running, this will download the htdemucs weights.
# print("[model_a] Loading htdemucs model... (This may take a moment)")
# DEMUCS_MODEL = get_model("htdemucs")
# DEMUCS_MODEL.eval()

def separate_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Remove background noise and extract clean speech using Demucs.

    Args:
        audio: Float32 numpy array — raw audio at 16kHz (from preprocessing).
        sr:    Sample rate (should always be 16000).

    Returns:
        Float32 numpy array — clean speech audio (16kHz mono).
    """
    if audio is None or len(audio) == 0:
        return audio

    # Demucs expects a torch tensor of shape (batch, channels, length)
    # Our input is (length,) mono numpy array
    wav = torch.from_numpy(audio).float()
    
    # Add channel dimension (channels, length)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    
    # htdemucs expects stereo (2 channels)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
        
    # Add batch dimension (batch, channels, length)
    wav = wav.unsqueeze(0)
    
    print("[model_a] Running source separation via htdemucs...", flush=True)
    with torch.inference_mode():
        # apply_model handles chunking if the audio is long
        # Returns shape: (batch, num_sources, channels, length)
        sources = apply_model(DEMUCS_MODEL, wav, device='cpu')[0]
        
        # Demucs source order for htdemucs: drums, bass, other, vocals
        # Vocals is index 3
        vocals = sources[3]
        
    # Convert stereo back to mono by averaging the two channels
    vocals_mono = vocals.mean(dim=0).numpy()
    
    return vocals_mono
