# Acoustic Feature Forensics: MFCC & Log-Mel Spectrograms
- **Log-Mel Spectrogram (64 bins)**: Captures perceptual frequency energy across 20 Hz to 8000 Hz (16 kHz sample rate, 512-point FFT, 160-sample hop). Neural vocoders often exhibit unnatural harmonic smoothing or high-frequency checkerboard artifacts in upper Mel bands.
- **MFCC (40 coefficients + Delta + Delta-Delta)**: Captures vocal tract spectral envelope and frame-to-frame temporal dynamics. Synthetic TTS frequently shows overly regular micro-prosody and missing natural glottal jitter/shimmer in delta-delta trajectories.
- **DualBranchAntiSpoofCNN**: Processes Log-Mel and 3-channel MFCC tensors in parallel 2D-CNN branches, fusing 128-dim and 64-dim representations before classification.
