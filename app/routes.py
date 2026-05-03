from flask import Blueprint, jsonify, request, render_template
import os
import time
import threading
from werkzeug.utils import secure_filename
from flask import current_app

# Top-level imports — these are lightweight (no model loading at import time)
# Eagerly load modules (this ensures they are ready before the first request)
print("[init] Loading Preprocessing module...", flush=True)
from app.modules.preprocessing import preprocess
print("[init] Loading Model B (CLAP)...", flush=True)
from app.modules.model_b import classify_environment
print("[init] Loading ASR (Whisper)...", flush=True)
from app.modules.asr import transcribe_audio
print("[init] Loading SER (Emotion)...", flush=True)
from app.modules.ser import recognize_emotion
print("[init] Loading Fusion layer...", flush=True)
from app.modules.fusion import fuse_features
print("[init] Loading LLM Reasoning module...", flush=True)
from app.modules.llm import generate_summary
print("[init] All modules loaded successfully.", flush=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a', 'webm'}

main_bp = Blueprint('main', __name__)

# Global progress tracker for real-time status updates
_progress = {"stage": "idle", "detail": "", "percent": 0}
_progress_lock = threading.Lock()

def _set_progress(stage, detail="", percent=0):
    global _progress
    with _progress_lock:
        _progress = {"stage": stage, "detail": detail, "percent": percent}
    print(f"[api] [{percent}%] {stage}: {detail}", flush=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@main_bp.route('/')
def index():
    return render_template('index.html')


@main_bp.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


@main_bp.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "AudioIntel API is healthy"})


@main_bp.route('/api/progress', methods=['GET'])
def progress():
    """Real-time progress endpoint for the frontend to poll."""
    with _progress_lock:
        return jsonify(_progress)


@main_bp.route('/api/analyze', methods=['POST'])
def analyze():

    request_start = time.time()
    print(f"[api] Received POST request to /api/analyze from {request.remote_addr}", flush=True)
    _set_progress("uploading", "Receiving audio file...", 5)

    # ── 1. Validate file ──────────────────────────────────────────────────────
    if 'audio' not in request.files:
        _set_progress("error", "No audio file provided", 0)
        return jsonify({"error": "No audio file provided. Send file with key 'audio'"}), 400

    file = request.files['audio']
    if file.filename == '' or not allowed_file(file.filename):
        _set_progress("error", "Invalid file type", 0)
        return jsonify({"error": "Invalid or unsupported file type. Supported: wav, mp3, flac, ogg, m4a, webm"}), 400

    # Check if LLM mode is requested (optional, defaults to LLM mode)
    use_llm = request.args.get('use_llm', 'false').lower() == 'true'

    # ── 2. Save to disk ───────────────────────────────────────────────────────
    filename = secure_filename(file.filename)
    filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    _set_progress("preprocessing", "Loading & normalizing audio...", 10)

    try:
        from concurrent.futures import ThreadPoolExecutor

        # ── 3. Preprocessing ─────────────────────────────────────────────────
        preprocessed = preprocess(filepath, max_duration_sec=60)
        audio = preprocessed['audio']
        sr    = preprocessed['sr']
        _set_progress("models", f"Running 3 ML models in parallel (Whisper + SER + CLAP)...", 25)

        # ── 4. Stage 1: Parallel Model Execution (fast mode) ────────────────
        with ThreadPoolExecutor(max_workers=3) as executor:
            env_future = executor.submit(classify_environment, filepath)
            asr_future = executor.submit(transcribe_audio, audio, sr)
            ser_future = executor.submit(recognize_emotion, audio, sr)

            # Wait for results, updating progress as they finish
            ser_done = asr_done = env_done = False
            while not (ser_done and asr_done and env_done):
                if not ser_done and ser_future.done():
                    ser_done = True
                    _set_progress("models", "SER done, waiting for ASR & CLAP...", 40)
                if not asr_done and asr_future.done():
                    asr_done = True
                    _set_progress("models", "ASR done, waiting for remaining...", 55)
                if not env_done and env_future.done():
                    env_done = True
                    _set_progress("models", "CLAP done, waiting for remaining...", 65)
                time.sleep(0.3)

            env_result = env_future.result()
            transcript = asr_future.result()
            emotion_label, emotion_score = ser_future.result()

        _set_progress("fusion", "Fusing features & calculating urgency...", 80)

        # ── 8. Feature Fusion & Urgency Scoring (Phase 8) ───────────────────
        emotion_dict = {"label": emotion_label, "score": float(emotion_score)}
        fused_data = fuse_features(transcript, emotion_dict, env_result)
        
        # ── 9. LLM Reasoning (Phase 9) ──────────────────────────────────────
        _set_progress("summary", f"Generating summary ({'LLM' if use_llm else 'fast'} mode)...", 90)
        
        events_str = ", ".join([e['label'] for e in fused_data.get('events', [])]) if fused_data.get('events') else "None detected"
        
        summary = generate_summary(
            context_prompt=fused_data["context_prompt"],
            transcript=transcript,
            emotion=emotion_label,
            events_str=events_str,
            urgency_level=fused_data['urgency_level'],
            use_llm=use_llm
        )

        elapsed = round(time.time() - request_start, 2)
        _set_progress("done", f"Analysis complete in {elapsed}s", 100)

        result = {
            "status": "success",
            "message": "Analysis complete.",
            "processing_time_s": elapsed,
            "audio_info": {
                "filename":   filename,
                "duration_s": preprocessed['duration'],
                "orig_sr":    preprocessed['orig_sr'],
                "target_sr":  sr
            },
            "transcript":   fused_data["transcript"],
            "emotion":      fused_data["emotion"],
            "events":       fused_data["events"],
            "urgency":      fused_data["urgency_level"],
            "urgency_score": fused_data["urgency_score"],
            "summary":      summary,
            "llm_used":     use_llm
        }
        
        # ── Save results to summary.txt ───────────────────────────────────
        try:
            from datetime import datetime
            summary_file = os.path.join(os.path.dirname(current_app.instance_path), 'summary_results.txt')
            with open(summary_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'='*80}\n")
                f.write(f"ANALYSIS: {filename}\n")
                f.write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Duration: {preprocessed['duration']}s\n")
                f.write(f"Transcript: {transcript}\n")
                f.write(f"Emotion: {emotion_label} ({emotion_score:.2f})\n")
                f.write(f"Events Detected: {len(fused_data.get('events', []))}\n")
                if fused_data.get('events'):
                    for event in fused_data['events']:
                        f.write(f"  - {event['label']} ({event['confidence']:.2f})\n")
                f.write(f"Urgency Level: {fused_data['urgency_level']} ({fused_data['urgency_score']:.3f})\n")
                f.write(f"Summary: {summary}\n")
                f.write(f"Processing Time: {elapsed}s\n")
                f.write(f"{'='*80}\n")
            print("[api] [OK] Results saved to summary_results.txt", flush=True)
        except Exception as e:
            print(f"[api] Warning: Could not save to summary file: {e}", flush=True)
        
        return jsonify(result)

    except Exception as e:
        import traceback
        print("[api] ERROR in /api/analyze:")
        traceback.print_exc()
        _set_progress("error", str(e), 0)
        return jsonify({"error": str(e)}), 500

