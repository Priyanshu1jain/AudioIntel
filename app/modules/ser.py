import numpy as np
# torch and transformers moved inside get_ser_model()

_feature_extractor = None
_model = None
MAX_SER_DURATION = 30

def get_ser_model():
    global _feature_extractor, _model
    if _model is None:
        import torch
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        print("[ser] Loading wav2vec2 emotion model (superb/wav2vec2-base-superb-er)...", flush=True)
        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("superb/wav2vec2-base-superb-er")
        _model = Wav2Vec2ForSequenceClassification.from_pretrained("superb/wav2vec2-base-superb-er")
        _model.eval()
        torch.set_grad_enabled(False)
    return _feature_extractor, _model

# Mapping from class index to label (from the dataset documentation)
_LABELS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]

def recognize_emotion(audio: np.ndarray, sr: int) -> tuple[str, float]:
    """Return (label, confidence) for the given mono audio.

    Parameters
    ----------
    audio: np.ndarray
        Float32 mono waveform at 16kHz.
    sr: int
        Sample rate (must be 16000).
    """
    if sr != 16000:
        raise ValueError(f"[ser] Expected sample rate 16000 Hz, got {sr}")
    if audio.ndim != 1:
        raise ValueError("[ser] Expected mono audio array")

    try:
        if len(audio) > MAX_SER_DURATION * sr:
            audio = audio[: int(MAX_SER_DURATION * sr)]
            print(f"[ser] Limiting audio to {MAX_SER_DURATION}s for speed", flush=True)

        feature_extractor, model = get_ser_model()
        inputs = feature_extractor(audio, sampling_rate=sr, return_tensors="pt")

        import torch
        with torch.inference_mode():
            logits = model(**inputs).logits

        probs = torch.nn.functional.softmax(logits, dim=-1).squeeze()
        confidence, idx = torch.max(probs, dim=0)
        label = _LABELS[int(idx)]
        return label, float(confidence)
    except Exception as e:
        print(f"[ser] Warning: Emotion recognition failed: {e}. Defaulting to neutral.", flush=True)
        return "neutral", 0.5
