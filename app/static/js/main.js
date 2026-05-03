document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const dropZone = document.getElementById('drop-zone');
    const audioInput = document.getElementById('audio-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const llmToggle = document.getElementById('llm-toggle');
    const loader = document.getElementById('loader');
    const results = document.getElementById('results');
    const cursorGlow = document.getElementById('cursor-glow');

    // Data Elements
    const elTranscript = document.getElementById('transcript-text');
    const elEmotion = document.getElementById('emotion-text');
    const elEvents = document.getElementById('events-text');
    const elUrgency = document.getElementById('urgency-badge');
    const elSummary = document.getElementById('llm-summary');

    // 1. Cursor movement effect (Antigravity Style)
    document.addEventListener('mousemove', (e) => {
        const x = e.clientX;
        const y = e.clientY;
        cursorGlow.style.left = `${x}px`;
        cursorGlow.style.top = `${y}px`;
    });

    // 2. File Upload Interaction
    dropZone.addEventListener('click', () => audioInput.click());

    audioInput.addEventListener('change', () => {
        if (audioInput.files[0]) {
            dropZone.querySelector('p').innerText = `Selected: ${audioInput.files[0].name}`;
            dropZone.style.borderColor = '#38bdf8';
        }
    });

    // Drag and Drop
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.style.background = 'rgba(56, 189, 248, 0.1)';
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.style.background = 'transparent';
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.style.background = 'transparent';
        if (e.dataTransfer.files.length) {
            audioInput.files = e.dataTransfer.files;
            dropZone.querySelector('p').innerText = `Dropped: ${audioInput.files[0].name}`;
        }
    });

    // ── Progress Polling ─────────────────────────────────────────────────────
    let progressInterval = null;
    const loaderText = loader ? loader.querySelector('p') : null;

    function startProgressPolling() {
        if (progressInterval) clearInterval(progressInterval);
        progressInterval = setInterval(async () => {
            try {
                const res = await fetch('/api/progress');
                const data = await res.json();
                if (loaderText && data.detail) {
                    loaderText.innerText = `${data.detail}  (${data.percent}%)`;
                }
                if (data.stage === 'done' || data.stage === 'error') {
                    stopProgressPolling();
                }
            } catch (e) {
                // Ignore polling errors
            }
        }, 800);
    }

    function stopProgressPolling() {
        if (progressInterval) {
            clearInterval(progressInterval);
            progressInterval = null;
        }
    }

    // 3. Analysis Trigger
    analyzeBtn.addEventListener('click', async () => {
        const file = audioInput.files[0];
        if (!file) {
            alert('Please select or drop an audio file first.');
            return;
        }

        // State Reset
        results.style.display = 'none';
        loader.style.display = 'block';
        analyzeBtn.disabled = true;
        analyzeBtn.innerText = 'Analyzing...';
        if (loaderText) loaderText.innerText = 'Processing Audio Intelligence...';

        const formData = new FormData();
        formData.append('audio', file);
        
        const useLLM = llmToggle.checked;

        // Start polling for progress updates
        startProgressPolling();

        try {
            const response = await fetch(`/api/analyze?use_llm=${useLLM}`, {
                method: 'POST',
                body: formData
            });

            stopProgressPolling();

            const data = await response.json();

            if (data.error) throw new Error(data.error);

            // Store results in sessionStorage for the results page
            const resultsData = {
                filename: file.name,
                timestamp: new Date().toISOString(),
                transcript: data.transcript || "No speech detected.",
                emotion: data.emotion,
                events: data.events || [],
                urgency: data.urgency,
                urgency_score: data.urgency_score,
                summary: data.summary,
                llm_used: data.llm_used,
                processing_time: data.processing_time_s
            };

            console.log('[main.js] Analysis complete, storing results:', resultsData);
            sessionStorage.setItem('analysisResults', JSON.stringify(resultsData));
            console.log('[main.js] Results stored, redirecting to /dashboard');
            
            // Small delay to ensure sessionStorage is saved before redirect
            setTimeout(() => {
                window.location.href = '/dashboard';
            }, 100);

        } catch (err) {
            stopProgressPolling();
            alert(`Error: ${err.message}`);
            loader.style.display = 'none';
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.innerText = 'Analyze Audio';
        }
    });
});
