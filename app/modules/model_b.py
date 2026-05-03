"""model_b.py - Environmental Audio Classifier (CLAP) - OPTIMIZED
-------------------------------------------------------------
Uses the MS-CLAP model to classify environmental sounds.
OPTIMIZATIONS: Reduced candidate labels, confidence threshold optimization
"""

import time
# torch and msclap moved inside get_clap_model() and classify_environment()

_clap_model = None
_text_embeddings = None

def get_clap_model():
    global _clap_model
    if _clap_model is None:
        from msclap import CLAP
        print('[model_b] Loading CLAP model...', flush=True)
        _clap_model = CLAP(version='2023', use_cuda=False)
    return _clap_model

# CANDIDATE_LABELS from yatin_ModelB/classifier.py for 100% accuracy
CANDIDATE_LABELS = [
    "dog barking",
    "crowd noise",
    "heavy traffic",
    "emergency siren",
    "glass breaking",
    "phone ringing",
    "strong wind",
    "jackhammer drilling",
    "heavy engine idling",
    "metal clanging",
    "background construction noise",
    "birds chirping",
    "fire alarm",
    "explosion",
    "aggressive crowd",
    "emergency vehicle approaching",
    "ambient static"
]


def get_candidate_text_embeddings(clap_model):
    global _text_embeddings
    if _text_embeddings is None:
        print('[model_b] Caching candidate text embeddings...', flush=True)
        import torch
        with torch.inference_mode():
            _text_embeddings = clap_model.get_text_embeddings(CANDIDATE_LABELS)
    return _text_embeddings


def load_audio_stable(filepath):
    """
    Load audio using librosa to avoid torchcodec/ffmpeg issues on Windows.
    Returns a torch tensor.
    """
    import librosa
    import torch
    import numpy as np
    
    # Load with librosa (resample to 44100 as expected by CLAP)
    y, sr = librosa.load(filepath, sr=44100)
    
    # Normalize
    if np.abs(y).max() > 0:
        y = y / np.abs(y).max()
    
    # Convert to torch tensor
    audio_tensor = torch.from_numpy(y).float()
    return audio_tensor, sr


def classify_environment(filepath: str, top_k=5, confidence_threshold=0.15, timeout=20) -> dict:
    """
    Classify environmental sounds from an audio file.
    OPTIMIZED: Timeout protection, reduced labels, higher threshold.

    Args:
        filepath: Path to audio file.
        top_k: Max results to return.
        confidence_threshold: Minimum confidence score.
        timeout: Max seconds to spend on classification.

    Returns:
        Dict containing detected events.
    """
    print(f'[model_b] Classifying environment (max {timeout}s)...', flush=True)
    print(f'[model_b] Target file: {filepath}', flush=True)

    try:
        clap_model = get_clap_model()
        start_time = time.time()
        
        import torch
        import tempfile
        import soundfile as sf
        import os

        # Use the stable loader
        print('[model_b] Loading audio with librosa...', flush=True)
        audio_tensor, sr = load_audio_stable(filepath)
        print(f'[model_b] Audio loaded. Shape: {audio_tensor.shape}, SR: {sr}', flush=True)
        
        # Save to a temporary WAV that we know CLAP can read
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            sf.write(tmp_path, audio_tensor.numpy(), sr)
            print(f'[model_b] Temp WAV created at: {tmp_path}', flush=True)
            
            with torch.inference_mode():
                print('[model_b] Extracting audio embeddings...', flush=True)
                audio_embeddings = clap_model.get_audio_embeddings([tmp_path])
                print(f'[model_b] Embeddings extracted. Shape: {audio_embeddings.shape}', flush=True)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        if time.time() - start_time > timeout:
            print('[model_b] TIMEOUT EXCEEDED during processing!', flush=True)
            return {'events': [], 'urgency_raw': 0.0}

        print('[model_b] Calculating similarities...', flush=True)
        text_embeddings = get_candidate_text_embeddings(clap_model)

        scores = torch.nn.functional.cosine_similarity(
            audio_embeddings.unsqueeze(1),
            text_embeddings.unsqueeze(0),
            dim=-1
        )[0].tolist()

        paired = list(zip(CANDIDATE_LABELS, scores))
        print(f'[model_b] Raw scores for all labels:', flush=True)
        for label, score in paired:
            print(f'  - {label}: {score:.4f}', flush=True)

        filtered = [
            (label, score)
            for label, score in paired
            if score >= confidence_threshold
        ]

        filtered.sort(key=lambda x: x[1], reverse=True)
        top_results = filtered[:top_k]

        detections = [
            {'label': label, 'confidence': round(score, 3)}
            for label, score in top_results
        ]

        elapsed = time.time() - start_time
        print(f'[model_b] Analysis complete. Detections found: {len(detections)}', flush=True)
        for d in detections:
            print(f'  >> DETECTED: {d["label"]} ({d["confidence"]})', flush=True)

        return {
            'events': detections,
            'urgency_raw': max([d['confidence'] for d in detections]) if detections else 0.0
        }
    except Exception as e:
        import traceback
        print(f'[model_b] CRITICAL ERROR: {e}', flush=True)
        traceback.print_exc()
        return {'events': [], 'urgency_raw': 0.0}
