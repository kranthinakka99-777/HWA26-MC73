# NIST AI RMF & OWASP AI Security Controls
- **Measure & Map**: All anti-spoofing models are evaluated on strictly separated train/validation/test splits with real measured EER, FAR, FRR, Precision, Recall, F1-Score, and ROC-AUC.
- **No Fabricated Metrics**: If a neural detector cannot run (e.g., <2.5s usable speech), TRUETONE returns `INSUFFICIENT_SPEECH` or `DETECTOR_UNAVAILABLE` instead of inventing a score.
- **Access Control & Least Privilege**: Sensitive endpoints enforce JWT authentication (`scrypt` + `HS256`) and role checks, preventing unauthorized biometric data exfiltration.
