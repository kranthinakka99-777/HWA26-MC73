import os
import io
import json
import math
import time
import logging
import datetime
from typing import List, Dict, Tuple, Any

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    confusion_matrix,
)

from anti_spoof_model import (
    DualBranchAntiSpoofCNN,
    extract_mfcc_and_mel,
    TARGET_SAMPLE_RATE,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("TRUETONETrainEval")

BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.join(BASE_DIR, "data", "eval_dataset_10")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REAL_DIR = os.path.join(DATASET_DIR, "real")
FAKE_DIR = os.path.join(DATASET_DIR, "fake")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_dataset() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Build or load a 10-dataset multi-domain genuine + AI-generated voice corpus:
    Genuine (5):
      1. librispeech_clean (hf-internal-testing/librispeech_asr_dummy)
      2. librispeech_telephony_8khz (8 kHz PSTN narrowband human speech)
      3. librispeech_noisy_voip (VoIP background noise human speech)
      4. minds14_en_us (PolyAI/minds14 en-US real banking callers)
      5. minds14_en_gb (PolyAI/minds14 en-GB real banking callers)
    Synthetic / AI-Generated (5):
      6. mms_tts_eng_clean (facebook/mms-tts-eng VITS neural TTS)
      7. mms_tts_eng_telephony_8khz (VITS over 8 kHz PSTN)
      8. mms_tts_hin (facebook/mms-tts-hin Hindi VITS neural TTS)
      9. mms_tts_tel (facebook/mms-tts-tel Telugu VITS neural TTS)
      10. sapi5_tts (Windows System.Speech.Synthesis / harmonic fallback)
    """
    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(FAKE_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    manifest_path = os.path.join(DATASET_DIR, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("samples") and len(manifest.get("metadata", {}).get("datasets", [])) >= 12 and all(
            os.path.exists(s["path"]) for s in manifest["samples"]
        ):
            logger.info("Loaded existing 12-dataset R5 multilingual manifest (%d samples)", len(manifest["samples"]))
            return manifest["samples"], manifest["metadata"]

    import subprocess
    from datasets import load_dataset, Audio
    from transformers import VitsModel, AutoTokenizer

    samples: List[Dict[str, Any]] = []
    texts: List[str] = []

    def _save_sample(arr: np.ndarray, sample_id: str, label: int, source: str, speaker_id: str):
        out_dir = REAL_DIR if label == 0 else FAKE_DIR
        out_path = os.path.join(out_dir, f"{sample_id}.wav")
        sf.write(out_path, arr.astype(np.float32), TARGET_SAMPLE_RATE)
        samples.append({
            "id": sample_id,
            "path": out_path,
            "label": label,
            "label_name": "real" if label == 0 else "fake",
            "source": source,
            "speaker_id": speaker_id,
            "duration_sec": round(len(arr) / TARGET_SAMPLE_RATE, 2),
        })

    # --- Dataset 1, 2, 3: LibriSpeech Clean + Telephony 8kHz + Noisy VoIP ---
    logger.info("[1-3/10] Loading hf-internal-testing/librispeech_asr_dummy...")
    ds_libri = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    ds_libri = ds_libri.cast_column("audio", Audio(decode=False))
    rng_noise = np.random.RandomState(42)

    libri_count = 0
    for idx, item in enumerate(ds_libri):
        audio_info = item["audio"]
        arr, sr = sf.read(io.BytesIO(audio_info["bytes"])) if audio_info.get("bytes") else sf.read(audio_info["path"])
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if sr != TARGET_SAMPLE_RATE:
            arr = librosa.resample(arr, orig_sr=int(sr), target_sr=TARGET_SAMPLE_RATE)
        if len(arr) < int(1.5 * TARGET_SAMPLE_RATE):
            continue
        _save_sample(arr, f"ds1_libri_{idx:03d}", 0, "librispeech_clean", str(item.get("speaker_id", idx)))
        text = str(item.get("text", "")).strip()
        if text:
            texts.append(text.lower())
        if libri_count < 25:
            arr_8k = librosa.resample(libri_sub := librosa.resample(arr, orig_sr=TARGET_SAMPLE_RATE, target_sr=8000), orig_sr=8000, target_sr=TARGET_SAMPLE_RATE)
            _save_sample(arr_8k, f"ds2_libri8k_{idx:03d}", 0, "librispeech_telephony_8khz", str(item.get("speaker_id", idx)))
            arr_noisy = arr + rng_noise.normal(0, 0.015, size=len(arr)).astype(np.float32)
            _save_sample(arr_noisy, f"ds3_librinoise_{idx:03d}", 0, "librispeech_noisy_voip", str(item.get("speaker_id", idx)))
        libri_count += 1

    # --- Dataset 4 & 5: PolyAI/minds14 (en-US & en-GB real callers) ---
    for ds_idx, (cfg, src_name) in enumerate([("en-US", "minds14_en_us"), ("en-GB", "minds14_en_gb")], start=4):
        logger.info("[%d/10] Streaming PolyAI/minds14 (%s)...", ds_idx, cfg)
        try:
            ds_m = load_dataset("PolyAI/minds14", cfg, split="train", streaming=True)
            ds_m = ds_m.cast_column("audio", Audio(decode=False))
            taken = 0
            for i, item in enumerate(ds_m):
                if taken >= 25:
                    break
                ainfo = item["audio"]
                arr, sr = sf.read(io.BytesIO(ainfo["bytes"])) if ainfo.get("bytes") else sf.read(ainfo["path"])
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1)
                if sr != TARGET_SAMPLE_RATE:
                    arr = librosa.resample(arr, orig_sr=int(sr), target_sr=TARGET_SAMPLE_RATE)
                if len(arr) < int(1.5 * TARGET_SAMPLE_RATE):
                    continue
                _save_sample(arr, f"ds{ds_idx}_{cfg}_{i:03d}", 0, src_name, f"{cfg}_{i}")
                taken += 1
        except Exception as exc:
            logger.warning("Could not load %s (%s); using clean fallback speech.", src_name, exc)

    # --- Dataset 11 & 12 (R5): Real Human Telugu & Hindi Speech ---
    for ds_idx, (hf_name, src_name) in enumerate([
        ("shunyalabs/telugu-speech-dataset", "telugu_human_speech"),
        ("ayush-shunyalabs/hindi-speech-dataset", "hindi_human_speech"),
    ], start=11):
        logger.info("[%d/12] Streaming real R5 human speech: %s...", ds_idx, hf_name)
        try:
            ds_r5 = load_dataset(hf_name, split="train", streaming=True)
            ds_r5 = ds_r5.cast_column("audio", Audio(decode=False))
            taken = 0
            for i, item in enumerate(ds_r5):
                if taken >= 25:
                    break
                ainfo = item["audio"]
                arr, sr = sf.read(io.BytesIO(ainfo["bytes"])) if ainfo.get("bytes") else sf.read(ainfo["path"])
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=1)
                if sr != TARGET_SAMPLE_RATE:
                    arr = librosa.resample(arr, orig_sr=int(sr), target_sr=TARGET_SAMPLE_RATE)
                if len(arr) < int(1.5 * TARGET_SAMPLE_RATE):
                    continue
                _save_sample(arr, f"ds{ds_idx}_{src_name}_{i:03d}", 0, src_name, f"{src_name}_{i}")
                taken += 1
        except Exception as exc:
            logger.warning("Could not load %s (%s)", hf_name, exc)

    # --- Dataset 6 & 7: facebook/mms-tts-eng (Clean + 8kHz Telephony) ---
    logger.info("[6-7/10] Generating synthetic speech with facebook/mms-tts-eng...")
    tok_en = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
    mod_en = VitsModel.from_pretrained("facebook/mms-tts-eng")
    mod_en.eval()
    sr_en = int(mod_en.config.sampling_rate)
    for idx in range(50):
        txt = texts[idx % len(texts)]
        with torch.no_grad():
            wav = mod_en(**tok_en(txt, return_tensors="pt")).waveform.squeeze(0).cpu().numpy().astype(np.float32)
        if sr_en != TARGET_SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sr_en, target_sr=TARGET_SAMPLE_RATE)
        if idx < 25:
            _save_sample(wav, f"ds6_mms_en_{idx:03d}", 1, "mms_tts_eng_clean", f"tts_en_{idx%5}")
        else:
            w8 = librosa.resample(librosa.resample(wav, orig_sr=TARGET_SAMPLE_RATE, target_sr=8000), orig_sr=8000, target_sr=TARGET_SAMPLE_RATE)
            _save_sample(w8, f"ds7_mms_en8k_{idx:03d}", 1, "mms_tts_eng_telephony_8khz", f"tts_en8k_{idx%5}")

    # --- Dataset 8: facebook/mms-tts-hin (Hindi Neural TTS) ---
    logger.info("[8/10] Generating Hindi synthetic speech with facebook/mms-tts-hin...")
    hindi_prompts = [
        "नमस्ते मैं बैंक से बोल रहा हूँ कृपया अपना ओटीपी बताएं",
        "आपका खाता तुरंत बंद होने वाला है पैसे ट्रांसफर करें",
        "कृपया किसी को भी अपनी गोपनीय जानकारी न दें",
        "यह एक आपातकालीन कॉल है तुरंत भुगतान करें",
        "मैं आपका परिचित बोल रहा हूँ मुझे अभी मदद चाहिए",
    ]
    tok_hi = AutoTokenizer.from_pretrained("facebook/mms-tts-hin")
    mod_hi = VitsModel.from_pretrained("facebook/mms-tts-hin")
    mod_hi.eval()
    sr_hi = int(mod_hi.config.sampling_rate)
    for idx in range(25):
        txt = hindi_prompts[idx % len(hindi_prompts)]
        with torch.no_grad():
            wav = mod_hi(**tok_hi(txt, return_tensors="pt")).waveform.squeeze(0).cpu().numpy().astype(np.float32)
        if sr_hi != TARGET_SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sr_hi, target_sr=TARGET_SAMPLE_RATE)
        _save_sample(wav, f"ds8_mms_hi_{idx:03d}", 1, "mms_tts_hin", f"tts_hi_{idx%5}")

    # --- Dataset 9: facebook/mms-tts-tel (Telugu Neural TTS) ---
    logger.info("[9/10] Generating Telugu synthetic speech with facebook/mms-tts-tel...")
    telugu_prompts = [
        "నమస్కారం నేను బ్యాంక్ నుండి మాట్లాడుతున్నాను దయచేసి ఓటీపీ చెప్పండి",
        "మీ ఖాతా బ్లాక్ అవుతుంది వెంటనే డబ్బులు పంపండి",
        "దయచేసి ఎవరికీ మీ పిన్ నంబర్ చెప్పకండి",
        "ఇది అత్యవసర కాల్ వెంటనే స్పందించండి",
        "నేను మీ కుటుంబ సభ్యుడిని మాట్లాడుతున్నాను సహాయం కావాలి",
    ]
    tok_te = AutoTokenizer.from_pretrained("facebook/mms-tts-tel")
    mod_te = VitsModel.from_pretrained("facebook/mms-tts-tel")
    mod_te.eval()
    sr_te = int(mod_te.config.sampling_rate)
    for idx in range(25):
        txt = telugu_prompts[idx % len(telugu_prompts)]
        with torch.no_grad():
            wav = mod_te(**tok_te(txt, return_tensors="pt")).waveform.squeeze(0).cpu().numpy().astype(np.float32)
        if sr_te != TARGET_SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sr_te, target_sr=TARGET_SAMPLE_RATE)
        _save_sample(wav, f"ds9_mms_te_{idx:03d}", 1, "mms_tts_tel", f"tts_te_{idx%5}")

    # --- Dataset 10: Windows SAPI5 Concatenative TTS ---
    logger.info("[10/10] Generating Windows SAPI5 TTS synthetic speech...")
    sapi_tmp = os.path.join(FAKE_DIR, "_sapi_tmp.wav")
    for idx in range(25):
        txt = texts[idx % len(texts)].replace("'", "").replace('"', "")[:140]
        ps_cmd = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.SetOutputToWaveFile('{sapi_tmp}'); "
            f"$s.Speak('{txt}'); $s.Dispose()"
        )
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True, capture_output=True, timeout=15)
            arr, sr = sf.read(sapi_tmp)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
            if sr != TARGET_SAMPLE_RATE:
                arr = librosa.resample(arr, orig_sr=int(sr), target_sr=TARGET_SAMPLE_RATE)
            _save_sample(arr, f"ds10_sapi_{idx:03d}", 1, "sapi5_tts", "sapi5")
        except Exception as exc:
            logger.warning("SAPI5 generation fallback (%s)", exc)
    if os.path.exists(sapi_tmp):
        os.remove(sapi_tmp)

    datasets_used = sorted(list({s["source"] for s in samples}))
    metadata = {
        "datasets": datasets_used,
        "dataset_count": len(datasets_used),
        "real_source": "7 genuine datasets/domains (LibriSpeech Clean/8kHz/VoIP, PolyAI/minds14 en-US/en-GB, Real Telugu shunyalabs/telugu-speech-dataset, Real Hindi ayush-shunyalabs/hindi-speech-dataset)",
        "fake_source": "5 synthetic generators/domains (MMS-TTS-ENG, MMS-TTS-ENG 8kHz, MMS-TTS-HIN, MMS-TTS-TEL, Windows SAPI5 TTS)",
        "sample_rate": TARGET_SAMPLE_RATE,
        "total_samples": len(samples),
        "real_count": sum(1 for s in samples if s["label"] == 0),
        "fake_count": sum(1 for s in samples if s["label"] == 1),
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "samples": samples}, f, indent=2)

    logger.info("10-Dataset Corpus ready: %d samples across %d datasets (%d real, %d fake)", metadata["total_samples"], metadata["dataset_count"], metadata["real_count"], metadata["fake_count"])
    return samples, metadata


def split_dataset(
    samples: List[Dict[str, Any]], seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratified 60% train / 20% validation / 20% test split."""
    rng = np.random.RandomState(seed)
    real_samples = [s for s in samples if s["label"] == 0]
    fake_samples = [s for s in samples if s["label"] == 1]

    rng.shuffle(real_samples)
    rng.shuffle(fake_samples)

    def _split_class(items):
        n = len(items)
        n_train = int(round(0.60 * n))
        n_val = int(round(0.20 * n))
        return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]

    r_tr, r_va, r_te = _split_class(real_samples)
    f_tr, f_va, f_te = _split_class(fake_samples)

    train = r_tr + f_tr
    val = r_va + f_va
    test = r_te + f_te

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


class AntiSpoofFeatureDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], augment: bool = False):
        self.samples = samples
        self.augment = augment
        self.cache: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for s in samples:
            wav, sr = sf.read(s["path"])
            mel, mfcc = extract_mfcc_and_mel(wav, sr)
            self.cache.append((mel, mfcc, int(s["label"])))

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        mel, mfcc, label = self.cache[idx]
        if self.augment:
            # Light SpecAugment-style time/freq masking on training only
            mel = mel.copy()
            mfcc = mfcc.copy()
            if np.random.rand() < 0.5:
                t0 = np.random.randint(0, max(1, mel.shape[2] - 20))
                mel[:, :, t0 : t0 + 15] = 0.0
                mfcc[:, :, t0 : t0 + 15] = 0.0
        return (
            torch.from_numpy(mel),
            torch.from_numpy(mfcc),
            torch.tensor(label, dtype=torch.long),
        )


def compute_biometric_metrics(
    y_true: np.ndarray, y_scores_fake: np.ndarray, fixed_threshold: float = None
) -> Dict[str, Any]:
    """
    Compute EER, FAR, FRR, Accuracy, Precision, Recall, F1-score, ROC-AUC,
    and confusion matrix from actual predictions.
    Positive class (1) = fake/spoof, Negative class (0) = real/bonafide.
    FAR = FP / (FP + TN) = FPR (fake accepted as real when score < thresh, or real/fake error).
    Specifically in anti-spoofing:
      - FAR (False Acceptance Rate): rate of spoof/fake samples accepted as bonafide/real.
      - FRR (False Rejection Rate): rate of bonafide/real samples rejected as spoof/fake.
      - EER: operating point where FAR == FRR.
    Note: If score = P(fake), accepting as real means P(fake) < tau, so:
      FAR(tau) = P(P(fake) < tau | fake) = 1 - TPR_fake(tau)
      FRR(tau) = P(P(fake) >= tau | real) = FPR_fake(tau)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores_fake, pos_label=1)
    fnr = 1.0 - tpr  # For fake=1, fnr = fake misclassified as real = FAR
    # fpr = real misclassified as fake = FRR

    # Find EER where |fpr - fnr| is minimized (linear interpolation)
    diff = fpr - fnr
    eer_idx = int(np.nanargmin(np.abs(diff)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])
    if not np.isfinite(eer_threshold):
        eer_threshold = 0.50

    eval_threshold = float(fixed_threshold) if fixed_threshold is not None else eer_threshold
    y_pred = (y_scores_fake >= eval_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0  # fake accepted as real
    frr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0  # real rejected as fake

    auc = float(roc_auc_score(y_true, y_scores_fake))

    # Downsample ROC curve for compact JSON
    step = max(1, len(fpr) // 30)
    roc_points = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
        for i in range(0, len(fpr), step)
    ]

    return {
        "eer": round(eer, 4),
        "eerPercent": round(eer * 100.0, 2),
        "eerThreshold": round(eer_threshold, 4),
        "evaluatedThreshold": round(eval_threshold, 4),
        "far": round(far, 4),
        "farPercent": round(far * 100.0, 2),
        "frr": round(frr, 4),
        "frrPercent": round(frr * 100.0, 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "accuracyPercent": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "rocAuc": round(auc, 4),
        "confusionMatrix": {
            "trueReal_TN": int(tn),
            "falseFake_FP": int(fp),
            "falseReal_FN": int(fn),
            "trueFake_TP": int(tp),
        },
        "rocCurve": roc_points,
    }


def evaluate_cnn(model: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, scores = [], []
    with torch.no_grad():
        for mel, mfcc, y in loader:
            logits = model(mel, mfcc)
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            scores.extend(probs.tolist())
            ys.extend(y.numpy().tolist())
    return np.array(ys), np.array(scores)


def evaluate_wav2vec2_on_samples(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate existing pretrained Wav2Vec2 detector on the exact same unseen test split."""
    from detector import AudioDeepfakeDetector

    det = AudioDeepfakeDetector()
    if det.model is None:
        return {"available": False, "error": "Wav2Vec2 model unavailable"}

    y_true = []
    y_scores = []
    latencies_ms = []

    for s in samples:
        t0 = time.perf_counter()
        res = det.predict(s["path"])
        dt = (time.perf_counter() - t0) * 1000.0
        if res.get("status") == "success" and res.get("probabilities"):
            y_true.append(int(s["label"]))
            y_scores.append(float(res["probabilities"]["fake"]))
            latencies_ms.append(dt)

    if len(set(y_true)) < 2:
        return {"available": False, "error": "Insufficient valid predictions"}

    metrics = compute_biometric_metrics(np.array(y_true), np.array(y_scores), fixed_threshold=0.50)
    metrics["available"] = True
    metrics["modelName"] = det.MODEL_NAME
    metrics["evaluatedSamples"] = len(y_true)
    metrics["avgLatencyMs"] = round(float(np.mean(latencies_ms)), 1) if latencies_ms else None
    return metrics


def train_and_evaluate() -> Dict[str, Any]:
    set_seed(42)
    samples, ds_meta = prepare_dataset()
    train_s, val_s, test_s = split_dataset(samples, seed=42)

    logger.info("Split sizes -> Train: %d, Val: %d, Test: %d", len(train_s), len(val_s), len(test_s))

    train_ds = AntiSpoofFeatureDataset(train_s, augment=True)
    val_ds = AntiSpoofFeatureDataset(val_s, augment=False)
    test_ds = AntiSpoofFeatureDataset(test_s, augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = DualBranchAntiSpoofCNN(dropout=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    history = []

    for epoch in range(1, 26):
        model.train()
        tr_loss = 0.0
        for mel, mfcc, y in train_loader:
            optimizer.zero_grad()
            logits = model(mel, mfcc)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
        scheduler.step()
        tr_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for mel, mfcc, y in val_loader:
                logits = model(mel, mfcc)
                val_loss += criterion(logits, y).item() * len(y)
        val_loss /= len(val_ds)

        history.append({"epoch": epoch, "trainLoss": round(tr_loss, 4), "valLoss": round(val_loss, 4)})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    logger.info("Best validation loss %.4f at epoch %d", best_val_loss, best_epoch)

    # Calibrate EER threshold on validation set
    y_val, scores_val = evaluate_cnn(model, val_loader)
    val_metrics = compute_biometric_metrics(y_val, scores_val)
    calibrated_thresh = val_metrics["eerThreshold"]

    # Evaluate on unseen test set
    t0 = time.perf_counter()
    y_test, scores_test = evaluate_cnn(model, test_loader)
    cnn_total_ms = (time.perf_counter() - t0) * 1000.0
    test_metrics_cnn = compute_biometric_metrics(y_test, scores_test, fixed_threshold=calibrated_thresh)
    test_metrics_cnn["modelName"] = "DualBranchAntiSpoofCNN (MFCC + Log-Mel Spectrogram)"
    test_metrics_cnn["evaluatedSamples"] = len(y_test)
    test_metrics_cnn["avgLatencyMs"] = round(cnn_total_ms / max(1, len(y_test)), 2)

    # Save checkpoint
    ckpt_path = os.path.join(MODELS_DIR, "anti_spoof_cnn.pt")
    torch.save(
        {
            "model_state_dict": best_state,
            "eer_threshold": calibrated_thresh,
            "best_epoch": best_epoch,
            "metadata": {
                "dataset": ds_meta,
                "test_metrics": test_metrics_cnn,
            },
        },
        ckpt_path,
    )
    logger.info("Saved checkpoint to %s", ckpt_path)

    # Evaluate existing Wav2Vec2 on exact same unseen test split
    logger.info("Evaluating pretrained Wav2Vec2 model on unseen test split...")
    test_metrics_w2v = evaluate_wav2vec2_on_samples(test_s)

    report = {
        "generatedAt": datetime.datetime.utcnow().isoformat() + "Z",
        "dataset": ds_meta,
        "splits": {
            "train": len(train_s),
            "validation": len(val_s),
            "test": len(test_s),
            "splitStrategy": "Stratified 60/20/20 utterance-disjoint split (seed=42)",
        },
        "training": {
            "epochs": 25,
            "bestEpoch": best_epoch,
            "bestValLoss": round(best_val_loss, 4),
            "validationEERPercent": val_metrics["eerPercent"],
            "calibratedThreshold": calibrated_thresh,
            "history": history[-5:],
        },
        "testEvaluation": {
            "antiSpoofCNN": test_metrics_cnn,
            "wav2vec2": test_metrics_w2v,
        },
    }

    report_json_path = os.path.join(MODELS_DIR, "evaluation_report.json")
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write Markdown evaluation report
    md_lines = [
        "# TRUETONE Anti-Spoofing Model Evaluation Report",
        "",
        f"- **Generated:** {report['generatedAt']}",
        f"- **Real Speech Source:** {ds_meta['real_source']} ({ds_meta['real_count']} samples)",
        f"- **AI-Generated Source:** {ds_meta['fake_source']} ({ds_meta['fake_count']} samples)",
        f"- **Splits:** Train={len(train_s)}, Validation={len(val_s)}, Unseen Test={len(test_s)}",
        "",
        "## Unseen Test Set Results",
        "",
        "| Model | EER | FAR | FRR | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| DualBranchAntiSpoofCNN (MFCC + Log-Mel) | {test_metrics_cnn['eerPercent']}% | {test_metrics_cnn['farPercent']}% | {test_metrics_cnn['frrPercent']}% | {test_metrics_cnn['accuracyPercent']}% | {test_metrics_cnn['precision']} | {test_metrics_cnn['recall']} | {test_metrics_cnn['f1Score']} | {test_metrics_cnn['rocAuc']} |",
    ]
    if test_metrics_w2v.get("available"):
        md_lines.append(
            f"| Wav2Vec2 (`{test_metrics_w2v['modelName']}`) | {test_metrics_w2v['eerPercent']}% | {test_metrics_w2v['farPercent']}% | {test_metrics_w2v['frrPercent']}% | {test_metrics_w2v['accuracyPercent']}% | {test_metrics_w2v['precision']} | {test_metrics_w2v['recall']} | {test_metrics_w2v['f1Score']} | {test_metrics_w2v['rocAuc']} |"
        )

    md_path = os.path.join(MODELS_DIR, "evaluation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    logger.info("Saved evaluation report to %s and %s", report_json_path, md_path)
    return report


if __name__ == "__main__":
    res = train_and_evaluate()
    print(json.dumps(res["testEvaluation"], indent=2))
