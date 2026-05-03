import json
import torch
from msclap import CLAP

# ── Load model ────────────────────────────────────────────────────────────────
# use_cuda=False means it runs on CPU — works on all machines
# First run downloads weights (~400MB) and caches them automatically
clap_model = CLAP(version="2023", use_cuda=False)

# ── Sound categories to detect ────────────────────────────────────────────────
# This is the list CLAP scores your audio against.
# You can add, remove, or edit any label here freely.
# Keep labels as short natural phrases (what you would say to describe the sound).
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

# ── Labels to exclude (speech-related) ───────────────────────────────────────
# Any candidate label containing these words will be removed from output.
# This prevents speech sounds from appearing in the environmental output
# since speech is handled by the other module.
SPEECH_KEYWORDS = [
    "speech", "talking", "conversation", "whispering",
    "narration", "speaking", "voice", "singing"
]

def classify_environmental_sounds(audio_path, top_k=5, confidence_threshold=0.20):
    """
    Classify environmental sounds in an audio file using CLAP.

    Parameters:
        audio_path (str)           : path to audio file (.wav or .mp3)
        top_k (int)                : maximum number of results to return
        confidence_threshold (float): only return results above this score (0.0–1.0)
                                      0.15 is a good default; raise to 0.20 to be stricter

    Returns:
        str: JSON string with detected environmental sounds
    """

    # Get audio embedding from CLAP
    audio_embeddings = clap_model.get_audio_embeddings([audio_path])

    # Get text embeddings for all candidate labels
    text_embeddings = clap_model.get_text_embeddings(CANDIDATE_LABELS)

    # Compute cosine similarity between audio and each label
    scores = torch.nn.functional.cosine_similarity(
        audio_embeddings.unsqueeze(1),
        text_embeddings.unsqueeze(0),
        dim=-1
    )[0].tolist()

    # Pair each label with its score
    paired = list(zip(CANDIDATE_LABELS, scores))

    # Filter: remove low-confidence and speech-related results
    filtered = [
        (label, score) for label, score in paired
        if score >= confidence_threshold
        and not any(keyword in label.lower() for keyword in SPEECH_KEYWORDS)
    ]

    # Sort by confidence, highest first
    filtered.sort(key=lambda x: x[1], reverse=True)

    # Take top_k results
    top_results = filtered[:top_k]

    detections = [
        {
            "label": label,
            "confidence": round(score, 3)
        }
        for label, score in top_results
    ]

    output = {
        "module": "environmental_sound",
        "audio_file": audio_path,
        "detections": detections
    }

    return json.dumps(output, indent=2)