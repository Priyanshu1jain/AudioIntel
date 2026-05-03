# AudioIntel: Multimodal Audio Intelligence & Environmental Audit

AudioIntel is a state-of-the-art multimodal audio intelligence platform designed for real-time environmental auditing and acoustic scene analysis. By fusing multiple deep learning architectures, the system provides a comprehensive understanding of complex audio environments, ranging from speech semantics to background event detection.

---

## 🌟 Overview

The project implements a "Multimodal Fusion" approach to audio analysis. Instead of just transcribing speech, AudioIntel simultaneously analyzes:
1.  **What is being said** (ASR - Whisper)
2.  **How it is being said** (SER - Emotion Recognition)
3.  **Where it is happening** (Environmental Classification - CLAP)

The system then correlates these data points to assess the **Urgency** and **Context** of the situation, generating an AI-driven summary for decision-makers.

---

## 🚀 Core Features

### 1. High-Fidelity ASR (Automatic Speech Recognition)
*   Utilizes **OpenAI Whisper** for robust transcription even in noisy environments.
*   Supports multiple languages and provides time-coded text output.

### 2. Deep SER (Speech Emotion Recognition)
*   Detects emotional states (e.g., Calm, Angry, Happy, Fearful) from vocal tonality.
*   Helps in identifying high-stress situations or emotional distress in real-time.

### 3. Environmental Scene Analysis (CLAP)
*   Uses **Contrastive Language-Audio Pretraining (CLAP)** to detect over 50+ specific environmental events.
*   Specialized in identifying construction sounds, sirens, alarms, and emergency signals.

### 4. Multimodal Fusion Layer
*   A proprietary logic layer that "fuses" the outputs of all models.
*   Calculates an **Urgency Score (0.0 to 1.0)** based on the combination of stressful emotions and critical environmental triggers.

### 5. LLM Reasoning & Summarization
*   Integrates an LLM (Large Language Model) to provide human-readable executive summaries.
*   Explains *why* a specific urgency level was assigned based on the detected context.

---

## 🛠️ System Architecture

```mermaid
graph TD
    A[Audio Input] --> B[Preprocessing]
    B --> C[Whisper ASR]
    B --> D[Emotion Recognition]
    B --> E[CLAP Scene Analysis]
    C --> F[Fusion Layer]
    D --> F
    E --> F
    F --> G[Urgency Scoring]
    G --> H[LLM Summarization]
    H --> I[Web Dashboard]
```

### Technical Stack:
*   **Backend:** Python 3.x with Flask
*   **Deep Learning:** PyTorch, Transformers, MS-CLAP
*   **Signal Processing:** Librosa, Torchaudio
*   **Frontend:** HTML5, CSS3 (Glassmorphic Design), Vanilla JavaScript
*   **Real-time:** Threaded processing with progress polling endpoints

---

## 📦 Project Structure

```text
Audio_mlmp/
├── app/                  # Main Flask application
│   ├── modules/          # AI Model implementations (ASR, SER, CLAP, LLM)
│   ├── static/           # CSS, JS, and UI assets
│   └── templates/        # HTML views
├── ayush_modelA/         # Specialized Model A components
├── yatin_ModelB/         # Specialized Model B components
├── models/               # Local model weights/checkpoints (ignored by Git)
├── config.py             # Application configuration
├── requirements.txt      # Python dependencies
├── run.py                # Main entry point
└── README.md             # Project Documentation
```

---

## 🚦 Getting Started

### Prerequisites
*   Python 3.10+
*   FFmpeg (for audio processing)
*   NVIDIA GPU (Optional, but recommended for faster model execution)

### Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/Priyanshu1jain/Audio_mlmp.git
    cd Audio_mlmp
    ```

2.  **Set up Virtual Environment**
    ```bash
    python -m venv .venv
    # On Windows:
    .venv\Scripts\activate
    # On Linux/Mac:
    source .venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

### Running the Application

> [!IMPORTANT]
> To prevent the application from stalling during model loading, please follow the [**STARTUP_GUIDE.md**](./STARTUP_GUIDE.md).

1.  Start the Flask server:
    ```bash
    python run.py
    ```
2.  Open your browser and navigate to: `http://localhost:5000`
3.  Upload an audio file (`.wav`, `.mp3`) and watch the real-time analysis pipeline in action.

---

## 📄 License

This project is developed as part of a Multimodal Audio Intelligence Mini-Project. All rights reserved.
