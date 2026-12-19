# Real-Time WebSocket Streaming Detection Architecture
- **Endpoint**: `ws://<host>:<port>/ws/stream` managed by `streamingService.js`.
- **Audio Framing**: Browser `AudioContext` captures 16 kHz mono Float32 PCM in 0.5-second chunks (8,000 samples) and streams binary frames continuously.
- **Rolling Window**: Server maintains a 3.0-second (48,000-sample) sliding buffer and evaluates once >= 2.5s of audio is buffered.
- **Persistent Worker**: `stream_worker.py` keeps `AudioDeepfakeDetector`, `AntiSpoofCNNPredictor`, and `SpeakerVerificationEngine` warm in memory, eliminating Python cold-start latency.
