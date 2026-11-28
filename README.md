# BOTB Vision AI

A private, AI-powered Spot-the-Ball analysis system. You upload (or send via
Telegram) the original competition image; the system archives it unchanged,
measures it, analyses it with a multi-stage computer-vision engine plus a Z.ai
GLM vision model, and returns **ranked candidate ball positions** with
confidence, supporting evidence, contradictory evidence and an annotated image.

**Important honesty statement:** every coordinate is an AI estimate with
uncertainty. The system never claims a candidate is the true ball position and
never invents ground truth.

## Components

| Component | File | Status |
|---|---|---|
| Secure config & secret redaction | `botbvision/config.py` | implemented + tested |
| Database (SQLite, migrations) | `botbvision/database.py` | implemented + tested |
| Image pipeline (archive, hash, tile, transforms) | `botbvision/image_pipeline.py` | implemented + tested |
| CV engine (OpenCV stages + fusion) | `botbvision/cv_engine.py` | implemented + tested |
| Z.ai vision provider | `botbvision/providers/zai_vlm.py` | implemented; live call needs `ZAI_API_KEY` |
| Analysis service + annotator | `botbvision/analysis.py`, `botbvision/annotator.py` | implemented + tested |
| BOTB integration (restricted) | `botbvision/botb_client.py` | manual-upload fallback active |
| Telegram bot | `botbvision/telegram_bot.py` | implemented; needs tokens to run |
| Mobile web interface | `botbvision/webapp.py` | implemented + tested |
| Self-test | `scripts/selftest.py` | honest PASS/PARTIAL/BLOCKED reporting |

## Quick start

```bash
cp .env.example .env        # fill in your values - .env is git-ignored
pip install -r requirements.txt
python scripts/selftest.py  # honest integration check
python -m botbvision.telegram_bot   # run the Telegram bot (long polling)
python -m botbvision.webapp         # run the web interface on :8000
```

## Telegram commands

`/start /help /status /health /competitions /analyse /upload /history
/settings /retry /botb_status /botb_login /rounds /sync /logout`

All commands are restricted to the owner account configured in
`TELEGRAM_CHAT_ID`. Photo messages are analysed automatically.

## Architecture

- **Config** loads secrets only from environment variables; every diagnostic
  string passes through `redact()`.
- **Image pipeline** archives the original byte-for-byte (SHA-256 recorded),
  measures dimensions per image, classifies thumbnails by measurement, and
  tiles large images with exact tile-to-original coordinate mapping.
- **CV engine** runs OpenCV stages (saliency hotspots, circular blobs, head
  detection) locally, then fuses them with Z.ai GLM vision results.
  Duplicated candidates are merged and confidences blended; model-inferred
  confidence is capped below certainty.
- **Z.ai provider** uses the verified endpoint
  `https://api.z.ai/api/paas/v4/chat/completions` with `Authorization: Bearer`,
  image input via `image_url` content blocks, verified vision models
  (`glm-5.3-flashx` primary, `glm-5.3-flash` fallback), timeouts, retries with
  backoff and rate-limit handling.
- **BOTB client** is deliberately restricted: it aborts on any CAPTCHA/MFA/
  bot-protection marker and defaults to the manual-upload workflow. See
  `docs/SECURITY.md`.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

44 automated tests cover redaction, owner checks, migrations, persistence,
coordinate transforms, tile mapping, fusion, response parsing, the restricted
BOTB client and the web interface.

## Repository layout

```
botbvision/            application package
  providers/           AI provider layer (Z.ai)
tests/                 pytest suite
scripts/               selftest.py, check_no_secrets.py
docs/                  SECURITY, DEPLOYMENT, CONFIGURATION, ARCHITECTURE
.github/workflows/     CI and scheduled health check
```

> Note: the two workflow files under `.github/workflows/` are included in the
> project ZIP but must be added to GitHub manually (via web UI or a token with
> the `workflow` permission), because the integration token used for this
> automated push does not carry the Workflows permission.
