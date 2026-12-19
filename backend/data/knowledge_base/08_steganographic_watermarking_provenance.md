# Steganographic Watermarking & Chain of Custody
- **RIFF Watermark (`vgwd` chunk)**: TRUETONE Voice Studio embeds an HMAC-SHA256 signed JSON metadata chunk inside generated WAV files to prove synthetic provenance.
- **Verification**: `/api/verify-watermark` extracts the `vgwd` chunk, recomputes the audio payload SHA-256 hash, and validates the HMAC signature.
- **Forensic Chain of Custody**: `forensicReporter.js` computes SHA-256 and MD5 file digests, audio metadata, and an HMAC-sealed PDF forensic report for legal/SOC escalation.
