# 🚦 AudioIntel Startup Guide

To ensure the application runs smoothly without "stalling" or freezing during the loading of heavy Machine Learning models, please follow this guide.

## ⚡ The Recommended Way to Start
Always run the application using the master entry point:

```bash
python run.py
```

## 🔍 Why we do this?

### 1. Reloader Suppression (`use_reloader=False`)
Flask's default behavior is to restart the server every time a file changes. For AI projects, this is dangerous because:
- It tries to load models twice, which can exceed your RAM/VRAM.
- It causes the app to "hang" for 30-60 seconds during startup.
- **Solution:** Our `run.py` disables this to ensure a clean, one-time boot.

### 2. Stable Audio Patching
Windows often has issues with `torchaudio` and `torchcodec`. 
- **Solution:** `run.py` includes a "Master Patch" that forces the system to use `librosa` for audio loading. This is 100% stable and avoids the common "Broken Pipe" or "Driver Not Found" errors.

### 3. Eager Module Loading
Instead of waiting for you to upload a file to start loading models, the app prints `[init] Loading...` messages in the console during startup.
- **Wait for it:** When you see `[run] Starting server on http://127.0.0.1:5000`, it means all AI models are warm and ready for instant analysis.

## 🛠 Troubleshooting
- **App feels slow on first upload?** Check the terminal. If it's still printing `[init]` logs, wait for them to finish.
- **Out of Memory?** Close other heavy apps (like Chrome or Photoshop) before running the server, as Whisper and CLAP require ~4GB of free RAM.
