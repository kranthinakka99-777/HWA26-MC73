# ECAPA-TDNN Biometric Speaker Verification
- **Architecture**: SpeechBrain `spkrec-ecapa-voxceleb` (Emphasized Channel Attention, Propagation and Aggregation in TDNN) extracts a 192-dimensional L2-normalized speaker embedding.
- **Decision Boundary**: Cosine similarity >= 0.72 yields `MATCH` (`VERIFIED`), 0.50–0.71 yields `NO MATCH` (`UNCERTAIN`), and < 0.50 yields `NO MATCH` (`MISMATCH`).
- **Critical Distinction**:
  1. *Voice Authenticity Detection*: Answers "Is this audio AI-generated or human?"
  2. *Speaker Verification*: Answers "Does this voice match the enrolled person?"
  A deepfake can clone a target's voice timbre (high similarity) while still failing anti-spoofing authenticity checks. Both signals must be evaluated together.
