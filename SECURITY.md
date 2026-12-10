# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **Lookpress** (for example, API key leakage, path traversal in file uploads, or unsafe handling of external responses), please **do not open a public issue**.

Instead, report it privately using GitHub's **Security Advisories** feature (`Security` → `Report a vulnerability` on this repository).

We will acknowledge your report and work on a fix as quickly as possible.

## Best Practices for Users

- Never commit `.env` or share logs containing `FAL_KEY`, `OPENROUTER_API_KEY`, `STABILITY_API_KEY`, or `XAI_API_KEY`.
- Keep `DAILY_BUDGET_USD` set to a comfortable cap in `.env`.
- Lookpress binds to `127.0.0.1` by default for local use. If you expose it on a network (e.g. via Docker), place it behind authentication and HTTPS.
