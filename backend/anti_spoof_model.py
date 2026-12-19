import os
import json
import logging
from typing import Dict, Any, Optional, Tuple

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("TRUETONEAntiSpoofCNN")

TARGET_SAMPLE_RATE = 16000
WINDOW_SECONDS = 3.0
TARGET_SAMPLES = int(TARGET_SAMPLE_RATE * WINDOW_SECONDS)


def preprocess_audio_waveform(
    audio: np.ndarray,
    sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
    target_samples: int = TARGET_SAMPLES,
) -> np.ndarray:
    """Convert to mono, resample to 16 kHz, peak-normalize, and pad/crop to fixed length."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = audio.astype(np.float32)

    if sr != target_sr and sr > 0:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    peak = np.max(np.abs(audio)) if len(audio) > 0 else 0.0
    if peak > 1e-6:
        audio = audio / peak

    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")
    elif len(audio) > target_samples:
        # Center crop for deterministic evaluation
        start = (len(audio) - target_samples) // 2
        audio = audio[start : start + target_samples]

    return audio


def extract_mfcc_and_mel(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mfcc: int = 40,
    n_mels: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract normalized MFCC (+ delta + delta-delta) and Log-Mel Spectrogram features.

    Returns:
        mel_feat: (1, n_mels, T) float32
        mfcc_feat: (3, n_mfcc, T) float32 (MFCC, delta, delta-delta)
    """
    waveform = preprocess_audio_waveform(audio, sr)

    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=TARGET_SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=n_mels,
        fmin=20,
        fmax=8000,
    )
    log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)
    log_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=TARGET_SAMPLE_RATE,
        n_mfcc=n_mfcc,
        n_fft=512,
        hop_length=160,
        win_length=400,
    )
    delta1 = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    mfcc_stack = np.stack([mfcc, delta1, delta2], axis=0)
    for c in range(3):
        m = mfcc_stack[c]
        mfcc_stack[c] = (m - np.mean(m)) / (np.std(m) + 1e-6)

    return log_mel[np.newaxis, :, :].astype(np.float32), mfcc_stack.astype(np.float32)


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: Tuple[int, int] = (2, 2)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualBranchAntiSpoofCNN(nn.Module):
    """
    Dual-branch 2D-CNN for audio anti-spoofing using both Log-Mel Spectrograms
    and MFCC (+ delta + delta-delta) acoustic features.
    Output logits: index 0 = real (bonafide), index 1 = fake (spoof/AI-generated).
    """

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.mel_branch = nn.Sequential(
            ConvBlock2D(1, 32),
            ConvBlock2D(32, 64),
            ConvBlock2D(64, 128),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.mfcc_branch = nn.Sequential(
            ConvBlock2D(3, 32),
            ConvBlock2D(32, 64),
            ConvBlock2D(64, 64),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128 + 64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 2),
        )

    def forward(self, mel: torch.Tensor, mfcc: torch.Tensor) -> torch.Tensor:
        mel_emb = self.mel_branch(mel).flatten(1)
        mfcc_emb = self.mfcc_branch(mfcc).flatten(1)
        fused = torch.cat([mel_emb, mfcc_emb], dim=1)
        return self.classifier(fused)


class AntiSpoofCNNPredictor:
    """Loads trained DualBranchAntiSpoofCNN checkpoint for inference."""

    DEFAULT_CKPT = os.path.join(
        os.path.dirname(__file__), "models", "anti_spoof_cnn.pt"
    )

    def __init__(self, ckpt_path: Optional[str] = None):
        self.ckpt_path = ckpt_path or self.DEFAULT_CKPT
        self.model: Optional[DualBranchAntiSpoofCNN] = None
        self.calibrated_threshold: float = 0.50
        self.metadata: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.ckpt_path):
            logger.info("AntiSpoofCNN checkpoint not found at %s", self.ckpt_path)
            return
        try:
            payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            model = DualBranchAntiSpoofCNN()
            model.load_state_dict(payload["model_state_dict"])
            model.eval()
            self.model = model
            self.calibrated_threshold = float(payload.get("eer_threshold", 0.50))
            self.metadata = payload.get("metadata", {})
            logger.info(
                "Loaded AntiSpoofCNN (threshold=%.4f)", self.calibrated_threshold
            )
        except Exception as exc:
            logger.warning("Failed to load AntiSpoofCNN checkpoint: %s", exc)
            self.model = None

    def is_ready(self) -> bool:
        return self.model is not None

    def predict_waveform(
        self, audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE
    ) -> Dict[str, Any]:
        if self.model is None:
            return {"available": False}

        mel_np, mfcc_np = extract_mfcc_and_mel(audio, sr)
        mel_t = torch.from_numpy(mel_np).unsqueeze(0)
        mfcc_t = torch.from_numpy(mfcc_np).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(mel_t, mfcc_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).numpy()

        prob_real = float(probs[0])
        prob_fake = float(probs[1])
        verdict = "DEEPFAKE" if prob_fake >= self.calibrated_threshold else "REAL"

        return {
            "available": True,
            "model": "DualBranchAntiSpoofCNN (MFCC + Log-Mel)",
            "probReal": round(prob_real, 4),
            "probFake": round(prob_fake, 4),
            "verdict": verdict,
            "calibratedThreshold": round(self.calibrated_threshold, 4),
            "featureStats": {
                "melBins": int(mel_np.shape[1]),
                "mfccCoeffs": int(mfcc_np.shape[1]),
                "frames": int(mel_np.shape[2]),
            },
        }
