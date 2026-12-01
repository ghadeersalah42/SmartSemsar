# R4.3.5 Secrets: gitleaks report

**Tool:** gitleaks 8.30.1, official Windows release (SHA-256 `d29144de…afc4e`, matches the release checksums file)
**Date:** 2026-12-01
**Scope:** every branch and tag (`--log-opts="--all"`): 112 commits with changes, about 101 MB. Output is redacted (`--redact`).

## Result

| Run | Findings |
|---|---|
| Full history, no ignore file | 3 |
| Full history, with `.gitleaksignore` | **0, "no leaks found"** |

## The 3 findings, each checked by hand

| Rule | File : line | Commit | What it is | Decision |
|---|---|---|---|---|
| telegram-bot-api-token | `.env.example:43` | da7e68c (2026-11-21) | The real Telegram bot token | **Revoked** in BotFather on 2026-11-27. Replaced with a placeholder in fc0dcb2; the bot now runs on a new token kept only in the local `.env`. The old token stays in history, but it no longer works. |
| generic-api-key | `tests/test_keys_and_fallbacks.py:12` | d199ac3 | A made-up `hf_…` string in a unit test | Not a secret |
| generic-api-key | `tests/test_keys_and_fallbacks.py:12` | 2907fc1 | The same test line | Not a secret |

All three fingerprints are listed in `.gitleaksignore`, with the reason for each.

## Working tree
`gitleaks dir .` also finds keys in `.env`, `credentials.json` and `token.json`. These are local files: `.gitignore` excludes all three, and none has ever been committed (the history scan above shows no finding in them).

## Rotation
Any key ever committed must be rotated. The Telegram token is the only real key that was committed, and it was rotated. No Groq, Gemini, LangSmith, Hugging Face, OpenAI or Google key appears anywhere in the history.

## How to re-run
```
gitleaks git . --log-opts="--all" --redact --gitleaks-ignore-path .gitleaksignore
```
