# Elderly Accessibility & Incident Triage SOP
- **Plain-Language Alerts**: Elder Shield Mode avoids technical terms (no raw logits or EER jargon) and displays clear color-coded verdicts: `REAL HUMAN VOICE` vs `WARNING: FAKE / AI VOICE DETECTED!`.
- **High-Contrast Mobile UI**: Minimum 48–72px touch targets, large readable typography, and spoken voice alerts via Web Speech API (`en-IN`, `te-IN`, `hi-IN`).
- **Triage Steps on Suspicious Call**:
  1. Advise the user to hang up immediately and never share OTP/PIN/CVV.
  2. Verify identity via an out-of-band callback to a known saved family/bank number.
  3. Trigger Step-Up Challenge or escalate the incident in the SOC Alert Drawer.
