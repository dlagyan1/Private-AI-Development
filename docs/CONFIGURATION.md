# Configuration Guide

## Environment variables

| Variable | Required for | Notes |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | Telegram bot | from @BotFather; rotate if exposed |
| `TELEGRAM_CHAT_ID` | Telegram bot | your numeric user/chat ID (owner lock) |
| `ZAI_API_KEY` | AI analysis | from https://z.ai/manage-apikey/apikey-list |
| `BOTB_EMAIL` / `BOTB_PASSWORD` | BOTB integration | manual-upload mode needs neither |
| `BOTB_AUTOMATION_ENABLED` | automated BOTB access | default `false`; keep off unless BOTB's terms permit automation |
| `GITHUB_TOKEN` | CI/CD scripting only | not used by the application itself |
| `DATABASE_URL` | app | default `sqlite:///storage/botbvision.db` |
| `STORAGE_DIR` | app | where originals/analysis copies are archived |
| `WEB_ACCESS_TOKEN` | web UI | when set, required on every web request |
| `ZAI_PRIMARY_MODEL` | app | default `glm-5.3-flashx`; fallback `glm-5.3-flash` |

## Setup steps

1. Copy `.env.example` to `.env` and fill values locally, **or** set the same
   names as GitHub repository secrets for Actions.
2. For the Telegram bot on a persistent host, export the variables in the
   service environment (systemd `EnvironmentFile=`, Docker `-e`, etc.).
3. Run `python scripts/selftest.py`. Expected honest results before secrets
   are configured: database PASS, telegram/zai/botb BLOCKED with exact
   instructions.

## Validation before starting services

`botbvision.config.validate_requirements(config, component)` checks required
secrets per component and returns a report; `telegram_bot.main()` refuses to
start the bot without `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
