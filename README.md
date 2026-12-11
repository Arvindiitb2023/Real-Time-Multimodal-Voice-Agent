# Streaming multimodal voice assistant (prototype)

Webcam + mic -> WebSocket -> VAD -> ASR -> VLM (token stream) -> TTS (audio-chunk stream) -> speaker, with barge-in.

## Run (zero downloads, mock models)
    pip install -r requirements.txt
    uvicorn server:app --port 8000          # open http://localhost:8000 (localhost allows mic/camera)
    python bench.py --trials 5              # headless latency benchmark (starts its own server)

## Run with real models
    pip install -r requirements.txt
    export OPENAI_API_KEY=...
    uvicorn server:app --port 8000          # uses OpenAI whisper-1 (ASR), gpt-4o-mini (VLM), tts-1/nova (TTS)
    # local Whisper/espeak/Claude: pip install faster-whisper anthropic webrtcvad-wheels && sudo apt install espeak-ng
    # local VLM (needed to approach 500 ms): VLM_BACKEND=openai OPENAI_BASE_URL=http://localhost:11434/v1 VLM_MODEL=<model>

Files: `vad.py` (Phase 1) · `vision.py` (Phase 2) · `models.py` + `session.py` (Phase 3) · `session.interrupt` (Phase 4) · `static/index.html` client · `bench.py`.
Metrics are appended to `metrics.jsonl`.
