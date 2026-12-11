# Report: low-latency streaming multimodal voice assistant

## Architecture
Browser sends 20 ms PCM16/16 kHz mic frames and 320 px JPEG frames over one WebSocket (binary type prefix 1 / 2).
The server (FastAPI/asyncio) returns JSON events plus TTS audio chunks (prefix 3 + turn id). Everything runs as asyncio
tasks; blocking ASR runs in an executor so the receive loop (VAD) is never blocked.

## Phases
1. **Streaming ingestion & VAD.** AudioWorklet resamples to 16 kHz. `Endpointer` is a state machine over per-frame VAD
   (webrtcvad, or adaptive-noise-floor energy VAD) with a 300 ms pre-roll. Events: start (60 ms confirm), spec_end, resume, end.
2. **Dynamic visual buffering.** Every frame is hashed (64-bit dHash). A frame becomes a *keyframe* only if it differs from the
   last keyframe (Hamming >= 8) or 4 s passed. At query time: latest frame + farthest-point selection of diverse keyframes
   (max 3, min distance 6, <= 1200 image tokens, older than 30 s ignored). Images go only into the current turn, never history.
   The server also asks the client for 4/2/1 fps depending on listening/speaking/idle.
3. **Pipelined inference.** ASR -> VLM token stream -> `ClauseChunker` (first chunk after 4 words, then clauses) -> TTS stream.
   VLM and TTS run concurrently via a queue; audio is sent in 20-40 ms chunks, paced to <= 250 ms ahead of playback.
   Speculative turn start: the turn begins after 150 ms of silence; if the user resumes, it is cancelled. This hides most of the
   endpointing hangover.
4. **Barge-in.** Sustained speech (60 ms) while a turn is active: (a) send `interrupt` to the client *first* (client stops
   all scheduled audio and drops chunks of that turn id), (b) cancel the asyncio task (VLM stream, TTS subprocess), (c) store only
   the text actually spoken + "[interrupted by user]" in context. The client also stops playback locally on its own VAD.
   VAD threshold is raised 1.8x while the assistant talks to reduce echo-triggered false barge-ins.

## Measured results (mock ASR/VLM/TTS, local loopback, 4 trials, `bench.py`)
| Metric | Result | Target |
|---|---|---|
| TTFAB, from last speech frame sent | ~157 ms (server-side view ~185 ms) | < 500 ms |
| Barge-in speech start -> interrupt received | ~41 ms (includes 60 ms VAD confirm window as measured at the client; server cancel itself 0.4 ms) | < 150 ms |
| Stale audio chunks after interrupt | 0 | 0 |

**These numbers measure pipeline overhead only.** Real models add: ASR (faster-whisper tiny.en int8: roughly 100-300 ms on a modern CPU, not
measured here), VLM time-to-first-token and TTS first-byte. A cloud VLM typically has a 300-800 ms TTFT, so the 500 ms goal is
realistic only with a small local VLM (vLLM/Ollama via `VLM_BACKEND=openai`), a streaming TTS, and a GPU. I did not benchmark real models in this environment.

## Limitations / next steps
- ASR is utterance-level (no streaming partials); next step is streaming Whisper/Parakeet with prefix-cached prefill.
- Speculative start can cause a short audible false start if the user pauses 150-300 ms mid-sentence (tunable via `VAD_SPEC_MS`).
- No acoustic echo cancellation beyond the browser's; headphones recommended. Resampling in the worklet has no anti-alias filter.
- Tone/espeak TTS is for demonstration; swap in Piper/Kokoro/Cartesia-style streaming TTS by implementing `async stream(text)`.
- Single-user prototype; no auth.

## Demo video
Not produced here. To record: run with real backends, screen-record the browser, show (1) a question about what the camera sees,
(2) changing the scene and asking again, (3) interrupting mid-answer, (4) the stats panel and `metrics.jsonl`.
