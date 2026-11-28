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
| BOTB integration (authorised) | `botbvision/botb_client.py` | GUID-based live picture retrieval (robots-allowed endpoint); competition identity from owner capture metadata |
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

`/this_week /competition /latest /start /help /status /health /competitions
/analyse /upload /history /settings /retry /botb_status /botb_login /rounds
/sync /logout`

All commands are restricted to the owner account configured in
`TELEGRAM_CHAT_ID`. Photo messages are analysed automatically. `/this_week`
performs a fresh live check every time; a previous result is reused only
when the competition ID and image hash are identical, and is then explicitly
labelled "previously computed".

## Live BOTB verification (real requests)

```bash
python scripts/live_check.py
# optional: verify a known image GUID live
BOTB_CHECK_IMAGE_GUID=<competitionpictureguid> python scripts/live_check.py
```

Verified live against www.botb.com (2026-11-28/29):

- **robots.txt compliance: PASS** - `/umbraco/botb/spottheball/getcompetitionpicture/`
  is EXPLICITLY ALLOWED; all other `/umbraco` data endpoints are disallowed, so
  competition-data scraping is REFUSED by design (`fetch_current_competition`
  raises with the honest explanation).
- **Picture endpoint: PASS** - anonymous GET of the allowed picture endpoint
  returns HTTP 200 image/jpeg; for the registered competition image the
  retrieved bytes were byte-for-byte identical to the owner-supplied original
  (SHA-256 `6c4312a0...5b6b4e`, status CONFIRMED_MATCHES_LIVE).
- **Competition identity: owner capture** - the current competition GUID and
  expected image identity come from the owner's Spot-the-Ball page-capture
  JSON (sent to the bot as a document); nothing is scraped or guessed.
- **Photograph access** - the playable game session is authenticated; the
  owner uploads the original image (Telegram photo/document or web UI), and
  it is archived byte-for-byte, verified against the registered identity and
  analysed against the real pixels.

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

76 automated tests cover redaction, owner checks, migrations, persistence,
image identity (12 regression cases incl. wrong-image rejection), coordinate
transforms, tile mapping, bounded-resolution CV, fusion, response parsing,
the authorised BOTB client (robots compliance, owner-capture parsing,
login-required and challenge classification, verified live picture
retrieval), competition-change detection, freshness reuse, restart
persistence and the web interface (including `/health`).

## Deployment

```bash
cp .env.example .env   # fill in your values - .env is git-ignored
docker compose up -d --build   # persistent volume + auto-restart + healthcheck
```

or run the bare process under systemd (`deploy/botb-vision.service`). See
`docs/DEPLOYMENT.md` for both routes and the storage layout.

```
botbvision/            application package
  providers/           AI provider layer (Z.ai)
tests/                 pytest suite (+ real BOTB fixtures in tests/fixtures/)
scripts/               selftest, live_check, e2e_real_test, check_no_secrets
docs/                  SECURITY, DEPLOYMENT, CONFIGURATION, ARCHITECTURE
deploy/                systemd unit
Dockerfile             container image (secrets injected at runtime only)
docker-compose.yml     persistent volume, auto-restart, healthchecks
.github/workflows/     CI and scheduled health check
```

> Note: the two workflow files under `.github/workflows/` are included in the
> project ZIP but must be added to GitHub manually (via web UI or a token with
> the `workflow` permission), because the integration token used for this
> automated push does not carry the Workflows permission. The real BOTB
> competition-image fixture (tests/fixtures/botb_f148370b_img1.jpg) is included
> in the distribution ZIP; tests skip gracefully when it is absent from a
> checkout.

## Image identity system (anti-substitution)

Every competition image carries a full verifiable identity
(`botbvision/image_identity.py`): competition GUID, image GUID, SHA-256 of the
exact bytes, 64-bit dHash perceptual hash, original dimensions, file size,
MIME type, source URL, capture timestamp, a source classification
(`BOTB_LIVE_RETRIEVED` / `USER_SUPPLIED_ORIGINAL` / `SCREENSHOT` /
`TEST_FIXTURE` / `DEMONSTRATION_IMAGE` / `UNKNOWN_SOURCE`) and a verification
status. These are persisted on the `images` table (schema v2) and every
analysis stores `input_sha256` alongside its results.

Rules enforced in code:

- A `BOTB_LIVE_RETRIEVED` label is refused unless real retrieval metadata
  (source URL + hash + timestamp of an application-performed GET) exists.
- If an expected identity is registered (e.g. from owner-supplied BOTB page
  capture metadata), an image that does not match it exactly stops the
  analysis BEFORE any CV/AI work and produces an explicit mismatch warning.
- `TEST_FIXTURE`, `DEMONSTRATION_IMAGE` and `UNKNOWN_SOURCE` images are never
  analysed by production code.
- `/this_week` reports the registered image identity for the current
  competition, or states that none exists - it never assumes an image.
- `/analyse` names the exact image (hash, dims, classification, competition)
  before analysing; it never silently picks an unrelated stored image.
- Verified live retrieval: `BotbClient.fetch_competition_picture(image_guid)`
  performs one plain GET of BOTB's public, robots.txt-authorised
  `getcompetitionpicture` endpoint and verifies the response is a real JPEG;
  the returned hash lets the app confirm (or refuse) that an owner-supplied
  image is byte-identical to BOTB's own copy (status
  `CONFIRMED_MATCHES_LIVE`). A GUID alone is never treated as proof that an
  image belongs to the currently active competition.
- The BOTB page crosshair readout (e.g. "X:2208 Y:1664") is recorded only as
  UI state and is never treated as a judging coordinate.
