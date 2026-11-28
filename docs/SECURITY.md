# Security Policy

## Incident record: plaintext credentials in the supplied ZIP

The ZIP originally supplied with this project (`Untitled document.pdf 4.zip`)
contained **no source code** - only a PDF listing live credentials in
plaintext: a GitHub personal access token, a Telegram bot token and BOTB
account email/password.

**Required remediation before any live integration testing:**

1. Rotate every exposed credential immediately:
   - GitHub: delete the fine-grained token and create a new one with the
     minimum scopes needed (e.g. `repo: Private-AI-Development` only).
   - Telegram: revoke the bot token via @BotFather (/revoke) and store the new
     one as a secret.
   - BOTB: change the account password.
2. Store secrets ONLY in:
   - GitHub repository secrets (Settings > Secrets and variables > Actions)
     for workflows: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `ZAI_API_KEY`,
     `BOTB_EMAIL`, `BOTB_PASSWORD`, optional `GITHUB_TOKEN`.
   - Environment variables on the host running the bot/web app.
3. Never commit `.env`; `.gitignore` blocks it and `scripts/check_no_secrets.py`
   fails CI if credential-shaped strings are committed.

Until rotation is confirmed, this project does not use the values from the
supplied PDF for any live call, and no results from this project may claim
live integration success.

## Design guarantees

- No secret is printed in logs, exceptions, Telegram messages, reports or
  commits; `botbvision.config.redact()` masks credential-shaped strings and
  every error path uses it.
- Config objects hide secrets from `repr()`.
- The web interface requires `WEB_ACCESS_TOKEN` when configured.
- Telegram commands are restricted to the owner (`TELEGRAM_CHAT_ID`).
- Minimum permissions: the GitHub token only needs access to this one
  repository; no account-wide scopes.

## BOTB access rules (enforced in code)

`botbvision/botb_client.py` never bypasses CAPTCHA, MFA, bot protection or
rate limits. If the login page presents any security challenge, the client
aborts and reports BLOCKED. The default workflow is **manual image upload**.
Automated account access is off by default (`BOTB_AUTOMATION_ENABLED=false`)
and may only be enabled after you confirm BOTB's terms permit it. No purchases,
entries or paid actions are ever performed by this system.
