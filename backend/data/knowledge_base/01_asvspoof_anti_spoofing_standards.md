# ASVspoof & Anti-Spoofing Evaluation Standards
- **Equal Error Rate (EER)**: The operating threshold where False Acceptance Rate (FAR) equals False Rejection Rate (FRR). Lower EER indicates stronger separation between bonafide human speech and synthetic/spoofed audio.
- **FAR (False Acceptance Rate)**: Fraction of AI-generated/spoofed calls mistakenly accepted as genuine human speech. High FAR exposes victims to voice-cloning fraud.
- **FRR (False Rejection Rate)**: Fraction of genuine human speakers mistakenly flagged as deepfakes.
- **Logical Access (LA)** covers neural TTS and voice conversion (VITS, Tacotron, WaveNet, Diffusion vocoders) transmitted over VoIP/telephony.
- **TRUETONE Calibration**: Thresholds are calibrated on a held-out validation split and evaluated strictly on an unseen test split without data leakage.
