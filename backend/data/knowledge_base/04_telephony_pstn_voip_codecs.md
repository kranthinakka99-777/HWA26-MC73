# Telephony PSTN & VoIP Codec Forensics
- **Narrowband Telephony (8 kHz)**: PSTN and GSM codecs band-limit audio below ~3.4–4.0 kHz. Naive detectors that treat missing >4 kHz energy as a vocoder cutoff produce high False Rejection Rates on genuine phone calls.
- **Mitigation**: TRUETONE includes 8 kHz-resampled genuine speech and 8 kHz-resampled synthetic speech in its 10-dataset training corpus so `DualBranchAntiSpoofCNN` learns codec-invariant anti-spoofing cues rather than mistaking narrowband bandwidth for AI synthesis.
- **VoIP Jitter & Noise**: Packet loss and background noise are measured separately via `acousticMetrics` (`speechPercent`, `noisePercent`, `silencePercent`) and never added directly to deepfake probability.
