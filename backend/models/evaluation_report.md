# TRUETONE Anti-Spoofing Model Evaluation Report

- **Generated:** 2026-12-19T03:34:03.508504Z
- **Real Speech Source:** 7 genuine datasets/domains (LibriSpeech Clean/8kHz/VoIP, PolyAI/minds14 en-US/en-GB, Real Telugu shunyalabs/telugu-speech-dataset, Real Hindi ayush-shunyalabs/hindi-speech-dataset) (223 samples)
- **AI-Generated Source:** 5 synthetic generators/domains (MMS-TTS-ENG, MMS-TTS-ENG 8kHz, MMS-TTS-HIN, MMS-TTS-TEL, Windows SAPI5 TTS) (125 samples)
- **Splits:** Train=209, Validation=70, Unseen Test=69

## Unseen Test Set Results

| Model | EER | FAR | FRR | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DualBranchAntiSpoofCNN (MFCC + Log-Mel) | 3.14% | 4.0% | 2.27% | 97.1% | 0.96 | 0.96 | 0.96 | 0.9991 |
| Wav2Vec2 (`garystafford/wav2vec2-deepfake-voice-detector`) | 46.0% | 16.0% | 45.0% | 66.15% | 0.5385 | 0.84 | 0.6562 | 0.665 |
