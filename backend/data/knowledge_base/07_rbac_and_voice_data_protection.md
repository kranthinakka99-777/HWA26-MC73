# RBAC & Voice Data Protection Policy
- **Roles**:
  - `Administrator`: Full system access, user role management (`/api/auth/users`), audit log inspection, speaker deletion.
  - `Security Analyst`: SOC incident triage, audit log inspection (`/api/audit-logs`), forensic analysis.
  - `Registered User`: Isolated personal voiceprint enrollment and private voice sample storage; blocked (`403 Forbidden`) from reading or deleting another user's private voice samples.
- **Encryption at Rest**: All speaker embeddings (`enc:v1:...` in `speaker_db.sqlite`) and uploaded private voice samples (`protected_voice_samples` in `security.db`) are encrypted with **AES-256-GCM** using random 96-bit IVs and authentication tags.
- **Audit Logging**: Logins, registrations, role changes, enrollments, deletions, and `DENIED` unauthorized/forbidden attempts are recorded in `audit_logs`.
