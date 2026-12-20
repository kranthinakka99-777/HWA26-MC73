import os
import sys
import json
import time
import argparse
import numpy as np
import soundfile as sf

BASE_DIR = os.path.dirname(__file__)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from anti_spoof_model import extract_mfcc_and_mel, AntiSpoofCNNPredictor, TARGET_SAMPLE_RATE
from speaker_verifier import SpeakerVerificationEngine


def downsample_matrix(mat: np.ndarray, max_rows: int = 32, max_cols: int = 48) -> list:
    """Downsample a 2D (rows x cols) feature matrix for lightweight JSON heatmap rendering."""
    r, c = mat.shape
    r_idx = np.linspace(0, r - 1, min(r, max_rows)).astype(int)
    c_idx = np.linspace(0, c - 1, min(c, max_cols)).astype(int)
    sub = mat[np.ix_(r_idx, c_idx)]
    return [[round(float(v), 3) for v in row] for row in sub]


def decode_audio(file_path: str) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(file_path, always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data.astype(np.float32), int(sr)
    except Exception:
        from detector import AudioDeepfakeDetector
        det = AudioDeepfakeDetector.__new__(AudioDeepfakeDetector)
        det.target_sample_rate = TARGET_SAMPLE_RATE
        return det._decode_with_ffmpeg(file_path)


def inspect_features(file_path: str, speaker_id: str = None) -> dict:
    t_total0 = time.perf_counter()
    audio, sr = decode_audio(file_path)

    t_prep0 = time.perf_counter()
    mel_feat, mfcc_feat = extract_mfcc_and_mel(audio, sr)
    preprocess_ms = round((time.perf_counter() - t_prep0) * 1000.0, 2)

    t_cnn0 = time.perf_counter()
    predictor = AntiSpoofCNNPredictor()
    cnn_res = predictor.predict_waveform(audio, sr)
    cnn_ms = round((time.perf_counter() - t_cnn0) * 1000.0, 2)

    spk_res = None
    embedding_preview = []
    embedding_dim = 0
    speaker_ms = 0.0

    if speaker_id:
        t_spk0 = time.perf_counter()
        verifier = SpeakerVerificationEngine()
        emb = verifier.extract_embedding(file_path)
        embedding_dim = int(len(emb))
        embedding_preview = [round(float(x), 4) for x in emb[:32]]
        spk_res = verifier.verify_speaker(speaker_id, file_path)
        speaker_ms = round((time.perf_counter() - t_spk0) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)

    return {
        "success": True,
        "durationSeconds": round(len(audio) / max(1, sr), 2),
        "sampleRate": sr,
        "mfccMatrix": downsample_matrix(mfcc_feat[0], max_rows=20, max_cols=48),
        "melSpectrogramMatrix": downsample_matrix(mel_feat[0], max_rows=24, max_cols=48),
        "featureShapes": {
            "mfcc": list(mfcc_feat.shape),
            "melSpectrogram": list(mel_feat.shape),
        },
        "antiSpoof": cnn_res,
        "speakerVerification": spk_res,
        "embeddingDim": embedding_dim,
        "embeddingPreview": embedding_preview,
        "timingsMs": {
            "preprocessMs": preprocess_ms,
            "cnnInferenceMs": cnn_ms,
            "speakerVerifyMs": speaker_ms,
            "totalMs": total_ms,
        },
    }


def run_live_benchmark() -> dict:
    sample_path = os.path.join(BASE_DIR, "data", "eval_dataset_10", "fake", "ds6_mms_en_000.wav")
    if not os.path.exists(sample_path):
        return {"success": False, "error": "Benchmark audio sample not found."}

    audio, sr = decode_audio(sample_path)

    # 1. Measure Preprocessing
    t0 = time.perf_counter()
    extract_mfcc_and_mel(audio, sr)
    preprocess_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # 2. Measure DualBranchAntiSpoofCNN (warm)
    predictor = AntiSpoofCNNPredictor()
    t1 = time.perf_counter()
    predictor.predict_waveform(audio, sr)
    cnn_warm_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    # 3. Measure ECAPA-TDNN Speaker Verification (warm)
    verifier = SpeakerVerificationEngine()
    verifier.extract_embedding(sample_path)  # warm up encoder once
    t2 = time.perf_counter()
    verifier.verify_speaker("USR-101", sample_path)
    speaker_warm_ms = round((time.perf_counter() - t2) * 1000.0, 2)

    return {
        "success": True,
        "sampleFile": "ds6_mms_en_000.wav",
        "preprocessMs": preprocess_ms,
        "cnnInferenceMs": cnn_warm_ms,
        "speakerVerifyMs": speaker_warm_ms,
        "optimizedTotalMs": round(preprocess_ms + cnn_warm_ms + speaker_warm_ms, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TRUETONE Jury Demo Diagnostics")
    parser.add_argument("--inspect", action="store_true", help="Inspect MFCC, Mel, CNN, and optional speaker verification")
    parser.add_argument("--benchmark", action="store_true", help="Run live measured component benchmark")
    parser.add_argument("--file", type=str, default="")
    parser.add_argument("--speaker-id", type=str, default="")
    args = parser.parse_args()

    if args.benchmark:
        print(json.dumps(run_live_benchmark()))
    elif args.inspect:
        print(json.dumps(inspect_features(args.file, args.speaker_id or None)))
    else:
        print(json.dumps({"error": "Specify --inspect or --benchmark"}))
