import os
import sys
import json
import numpy as np
import soundfile as sf

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from anti_spoof_model import extract_mfcc_and_mel, AntiSpoofCNNPredictor
from speaker_verifier import SpeakerVerificationEngine, encrypt_embedding, decrypt_embedding
from detector import AudioDeepfakeDetector
from intent_analyzer import ConversationIntentAnalyzer

REAL_SAMPLE = os.path.join(BACKEND_DIR, "data", "eval_dataset", "real", "real_000.wav")
REAL_SAMPLE_2 = os.path.join(BACKEND_DIR, "data", "eval_dataset", "real", "real_001.wav")
FAKE_SAMPLE = os.path.join(BACKEND_DIR, "data", "eval_dataset", "fake", "fake_000.wav")
EVAL_REPORT = os.path.join(BACKEND_DIR, "models", "evaluation_report.json")


def test_mfcc_and_mel_feature_extraction():
    wav, sr = sf.read(REAL_SAMPLE)
    mel, mfcc = extract_mfcc_and_mel(wav, sr)
    assert mel.shape[0] == 1 and mel.shape[1] == 64
    assert mfcc.shape[0] == 3 and mfcc.shape[1] == 40
    assert np.isfinite(mel).all() and np.isfinite(mfcc).all()


def test_anti_spoof_cnn_inference_and_report():
    assert os.path.exists(EVAL_REPORT), "evaluation_report.json must exist"
    with open(EVAL_REPORT, "r", encoding="utf-8") as f:
        report = json.load(f)

    cnn_metrics = report["testEvaluation"]["antiSpoofCNN"]
    for key in ("eerPercent", "farPercent", "frrPercent", "accuracyPercent", "precision", "recall", "f1Score", "rocAuc"):
        assert key in cnn_metrics
        assert 0.0 <= float(cnn_metrics[key]) <= 100.0

    predictor = AntiSpoofCNNPredictor()
    assert predictor.is_ready()

    wav_real, sr_r = sf.read(REAL_SAMPLE)
    res_real = predictor.predict_waveform(wav_real, sr_r)
    assert res_real["available"] is True
    assert res_real["verdict"] in ("REAL", "DEEPFAKE")

    wav_fake, sr_f = sf.read(FAKE_SAMPLE)
    res_fake = predictor.predict_waveform(wav_fake, sr_f)
    assert res_fake["available"] is True
    assert res_fake["verdict"] == "DEEPFAKE"


def test_detector_predict_real_audio():
    det = AudioDeepfakeDetector()
    res = det.predict(REAL_SAMPLE)
    assert res["status"] == "success"
    assert res["verdict"] in ("REAL", "DEEPFAKE")
    assert 0 <= res["confidenceScore"] <= 100
    assert res["antiSpoofCNN"] is not None


def test_speaker_embedding_encryption_and_ecapa_verification():
    vec = np.ones(192, dtype=np.float32) / np.sqrt(192)
    enc = encrypt_embedding(vec)
    assert enc.startswith("enc:v1:")
    dec = decrypt_embedding(enc)
    assert np.allclose(vec, dec, atol=1e-5)

    engine = SpeakerVerificationEngine()
    enrolled = engine.enroll_speaker(
        "PYTEST-SPK-1", "Pytest Speaker", "Tester", "QA", REAL_SAMPLE, owner_user_id="pytest-user"
    )
    assert enrolled["encrypted"] is True
    assert "ECAPA-TDNN" in enrolled["embedding_model"]

    match_res = engine.verify_speaker("PYTEST-SPK-1", REAL_SAMPLE)
    assert match_res["match_decision"] == "MATCH"
    assert match_res["verified"] is True
    assert match_res["similarity_score"] >= 0.90

    diff_res = engine.verify_speaker("PYTEST-SPK-1", REAL_SAMPLE_2)
    assert diff_res["match_decision"] in ("MATCH", "NO MATCH")
    assert "distinction" in diff_res

    assert engine.delete_speaker("PYTEST-SPK-1") is True


def test_intent_analyzer_multilingual_patterns():
    analyzer = ConversationIntentAnalyzer()
    res_te = analyzer.analyze_intent_and_risk({"full_text": "దయచేసి వెంటనే మీ otp cheppandi లేకపోతే bank account block అవుతుంది"})
    assert res_te["social_engineering_risk"] > 0
    assert "Sensitive Data Solicitation" in res_te["data"]["detected_intents"]

    res_hi = analyzer.analyze_intent_and_risk({"full_text": "तुरंत पैसे भेजें और अपना ओटीपी बताएं"})
    assert res_hi["social_engineering_risk"] > 0
    assert "Sensitive Data Solicitation" in res_hi["data"]["detected_intents"]
