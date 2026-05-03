import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# MASTER PATCH: Force torchaudio to use librosa for loading to bypass broken torchcodec on Windows
try:
    import torchaudio
    import librosa
    import torch
    import numpy as np
    def stable_load(filepath, frame_offset=0, num_frames=-1, normalize=True, channels_first=True):
        # Handle list of paths if passed (though load usually takes one)
        if isinstance(filepath, list): filepath = filepath[0]
        y, sr = librosa.load(filepath, sr=None)
        # Convert to tensor and ensure correct shape (C, T)
        if y.ndim == 1: y = y[np.newaxis, :]
        return torch.from_numpy(y).float(), sr
    torchaudio.load = stable_load
    print("[patch] Torchaudio.load patched with stable Librosa backend.", flush=True)
except Exception as e:
    print(f"[patch] Failed to apply torchaudio patch: {e}", flush=True)

from app import create_app

if __name__ == '__main__':
    print("[run] Initializing Flask app...", flush=True)
    app = create_app()
    print("[run] Starting server on http://127.0.0.1:5000", flush=True)
    app.run(debug=False, port=5000, use_reloader=False)
