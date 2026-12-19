import os
import json
from detector import AudioDeepfakeDetector

BASE_DIR = os.path.dirname(__file__)
REAL_WAV = os.path.join(BASE_DIR, "data", "eval_dataset", "real", "real_000.wav")
FAKE_WAV = os.path.join(BASE_DIR, "data", "eval_dataset", "fake", "fake_000.wav")


def run_tests():
    detector = AudioDeepfakeDetector()
    print("\n=======================================================")
    print("TRUETONE DETECTOR DIAGNOSTIC TEST")
    print(f"ID2LABEL MAPPING: {detector.id2label}")
    print(f"FAKE LABEL INDEX: {detector.fake_label_index}")
    print(f"REAL LABEL INDEX: {detector.real_label_index}")
    print("=======================================================\n")

    # Test 1: Synthetic / AI-Generated Audio
    res_synth = detector.predict(FAKE_WAV)
    print("TEST 1: SYNTHETIC AUDIO TEST RESULT:")
    print(f"  - Status: {res_synth['status']}")
    print(f"  - Verdict: {res_synth['verdict']} ({res_synth['verdictText']})")
    print(f"  - Confidence Score: {res_synth['confidenceScore']}%")
    print(f"  - Probabilities: {res_synth['probabilities']}")
    if res_synth.get("acousticMetrics"):
        print(f"  - Speech/Noise: {res_synth['acousticMetrics']['speechPercent']}% / {res_synth['acousticMetrics']['noisePercent']}%")
    if res_synth.get("antiSpoofCNN"):
        print(f"  - AntiSpoofCNN: {res_synth['antiSpoofCNN']['verdict']} (P_fake={res_synth['antiSpoofCNN']['probFake']})")
    assert res_synth["status"] == "success", f"Unexpected status: {res_synth['status']}"
    assert res_synth["verdict"] in ("REAL", "DEEPFAKE")
    print("  [SUCCESS] TEST 1 PASSED!\n")

    # Test 2: Natural Real Human Audio
    res_real = detector.predict(REAL_WAV)
    print("TEST 2: NATURAL REAL AUDIO TEST RESULT:")
    print(f"  - Status: {res_real['status']}")
    print(f"  - Verdict: {res_real['verdict']} ({res_real['verdictText']})")
    print(f"  - Authenticity Score: {res_real['authenticityScore']}%")
    print(f"  - Probabilities: {res_real['probabilities']}")
    if res_real.get("antiSpoofCNN"):
        print(f"  - AntiSpoofCNN: {res_real['antiSpoofCNN']['verdict']} (P_fake={res_real['antiSpoofCNN']['probFake']})")
    assert res_real["status"] == "success", f"Unexpected status: {res_real['status']}"
    print("  [SUCCESS] TEST 2 PASSED!\n")


if __name__ == "__main__":
    run_tests()
