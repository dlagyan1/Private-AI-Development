# Deployment Guide

## Honest hosting assessment

The Telegram bot uses **long polling**, which requires a persistent process.
GitHub Actions is NOT a permanent server: its jobs have a time limit and are
not suitable for hosting the bot continuously. What GitHub Actions is used
for here: CI (tests + secret scan), scheduled daily health checks, and
optional failure notifications.

Free options for the persistent bot/web process (no paid plan required):

1. **Home/iPhone-driven Raspberry Pi or any always-on machine you own**:
   run `python -m botbvision.telegram_bot` under systemd or Docker.
2. **Oracle Cloud Always Free / Fly.io free allowances / Railway trial**:
   deploy with the same start command; provide env vars, and mount a volume
   for `storage/` (SQLite + archived images must persist).
3. **GitHub Codespaces (free tier hours)**: good for interactive testing
   sessions, not for 24/7 hosting.

## Persistent storage requirements

- `storage/originals/` - archived original images (never deleted)
- `storage/analysis/` - analysis copies and tiles (safe to prune)
- `storage/annotated/` - annotated outputs
- `storage/botbvision.db` - SQLite database; back it up periodically, e.g.
  `sqlite3 storage/botbvision.db ".backup backup-$(date +%F).db"`

## Steps for a typical small host

```bash
git clone https://github.com/dlagyan1/Private-AI-Development.git
cd Private-AI-Development
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in secrets; .env is git-ignored
python scripts/selftest.py
python -m botbvision.telegram_bot    # bot
python -m botbvision.webapp          # web UI on :8000 (iPhone-friendly)
```

## GitHub Actions

- `ci.yml` - on every push/PR: secret scan, syntax check, 44-test suite,
  then an integration self-test that honestly reports BLOCKED components.
- `scheduled-health.yml` - daily self-test; sends a Telegram alert on failure
  if Telegram secrets are configured.

## Required repository secrets

Settings > Secrets and variables > Actions > New repository secret:
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ZAI_API_KEY`,
`BOTB_EMAIL`, `BOTB_PASSWORD` (and optionally `GITHUB_TOKEN`).
