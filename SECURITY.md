# Security Policy

Supported security fixes target the latest release on `main`.

Use GitHub private vulnerability reporting when available. Never place private photographs, secrets, exploit payloads, or personal data in public issues.

The demo service decodes uploads in memory. Production deployers must add authentication where appropriate, rate limits, reverse-proxy size limits, TLS, dependency scanning, and isolated temporary storage.
