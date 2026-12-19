import io
import os
import sys
import json
import time
import base64
import logging
import numpy as np
import soundfile as sf

# Redirect logging to stderr so stdout stays strictly JSON-lines
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("TRUETONEStreamWorker")

from detector import AudioDeepfakeDetector
from speaker_verifier import SpeakerVerificationEngine


def decode_pcm_payload(req: dict) -> tuple[np.ndarray, int]:
    sr = int(req.get("sampleRate", 16000))
    if "pcmBase64" in req and req["pcmBase64"]:
        raw = base64.b64decode(req["pcmBase64"])
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        return arr, sr
    pcm = req.get("pcm") or []
    arr = np.asarray(pcm, dtype=np.float32)
    return arr, sr


def main():
    logger.info("Initializing persistent TRUETONE streaming worker...")
    detector = AudioDeepfakeDetector()
    verifier = SpeakerVerificationEngine()
    logger.info("Streaming worker ready (stdout JSON-lines protocol).")

    # Signal readiness on stdout
    sys.stdout.write(json.dumps({"type": "ready"}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t0 = time.perf_counter()
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            arr, sr = decode_pcm_payload(req)

            if len(arr) < 1600:
                resp = {
                    "id": req_id,
                    "status": "buffering",
                    "verdict": "BUFFERING",
                    "processingMs": round((time.perf_counter() - t0) * 1000, 1),
                }
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            # Write in-memory WAV for detector.predict (fast BytesIO -> temp-free or BytesIO)
            buf = io.BytesIO()
            sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
            buf.seek(0)
            wav_bytes = buf.read()

            # Write to a fast in-memory / temp file path if needed or pass BytesIO?
            # detector.predict expects a file path, so use a tiny per-worker temp wav
            tmp_path = os.path.join(
                os.path.dirname(__file__), f".stream_chunk_{os.getpid()}.wav"
            )
            with open(tmp_path, "wb") as f:
                f.write(wav_bytes)

            det_res = detector.predict(tmp_path)

            spk_res = None
            claimed_id = req.get("claimedSpeakerId")
            if claimed_id:
                try:
                    spk_res = verifier.verify_speaker(claimed_id, wav_bytes)
                except Exception as spk_exc:
                    logger.warning("Stream speaker verify error: %s", spk_exc)

            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

            # Determine suspicious alert
            verdict = det_res.get("verdict", "UNKNOWN")
            conf = det_res.get("confidenceScore")
            cnn_res = det_res.get("antiSpoofCNN") or {}
            is_suspicious = verdict == "DEEPFAKE" or (
                cnn_res.get("available") and cnn_res.get("verdict") == "DEEPFAKE"
            )
            if spk_res and spk_res.get("match_decision") == "NO MATCH" and spk_res.get("status") == "MISMATCH":
                is_suspicious = True

            resp = {
                "id": req_id,
                "status": det_res.get("status", "success"),
                "verdict": verdict,
                "verdictText": det_res.get("verdictText"),
                "verdictSeverity": det_res.get("verdictSeverity"),
                "confidenceScore": conf,
                "authenticityScore": det_res.get("authenticityScore"),
                "probabilities": det_res.get("probabilities"),
                "antiSpoofCNN": cnn_res if cnn_res else None,
                "acousticMetrics": det_res.get("acousticMetrics"),
                "speakerVerification": spk_res,
                "suspiciousAlert": bool(is_suspicious),
                "processingMs": round((time.perf_counter() - t0) * 1000, 1),
            }
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
        except Exception as exc:
            logger.error("Stream worker error: %s", exc)
            sys.stdout.write(
                json.dumps(
                    {
                        "id": req_id,
                        "status": "error",
                        "error": str(exc),
                        "processingMs": round((time.perf_counter() - t0) * 1000, 1),
                    }
                )
                + "\n"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
