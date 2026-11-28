"""BOTB account integration client.

DESIGN RESTRICTIONS (enforced in code, not just documentation):
- Only normal, authenticated browser-style access is attempted, and only when
  BOTB_AUTOMATION_ENABLED=true AND credentials are present.
- If a login page presents CAPTCHA, MFA, bot-protection or any interactive
  challenge, this client ABORTS immediately and reports BLOCKED. It never
  attempts to bypass security controls, rate limits or undocumented endpoints.
- The default mode is MANUAL: original competition images are uploaded by the
  account owner via Telegram or the web interface.

Every integration test result must be real. Until a live, permitted session is
verified, `BotbClient.status()` reports "manual_upload_fallback".
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import httpx

from .config import Config, redact_exception

log = logging.getLogger(__name__)

GUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")

BOTB_LOGIN_URL = "https://www.botb.com/login"
# robots.txt compliance (verified live 2026-11-28):
#
#     user-agent: *
#     disallow: /umbraco
#     ...
#     allow: /umbraco/botb/spottheball/getcompetitionpicture/
#     disallow: /spot-the-ball?*
#
# The competition PICTURE endpoint is EXPLICITLY ALLOWED (the allow rule
# overrides the /umbraco disallow for that path). The dynamic-content data
# endpoints under /umbraco (e.g. GetCompetitionCategories) remain DISALLOWED,
# so automated competition identification via those endpoints is refused by
# design; the current competition comes from owner-supplied page-capture
# metadata instead (BotbClient.snapshot_from_owner_capture).
BOTB_PICTURE_URL_TEMPLATE = (
    "https://www.botb.com/umbraco/botb/spottheball/getcompetitionpicture/"
    "?competitionpictureguid={image_guid}&size=source")
BOTB_STB_PAGE_URL = "https://www.botb.com/spot-the-ball"
# Login-gated page markers (verified live: the spot-the-ball page redirects
# anonymous visitors to the login page, so the playable photograph cannot be
# retrieved without an authenticated session).
LOGIN_PAGE_MARKERS = [
    re.compile(r'og:url["\s]+content=["\'][^"\']*/login', re.I),
    re.compile(r"<title>\s*Login\s*</title>", re.I),
    re.compile(r"returnUrl=%2fspot-the-ball", re.I),
]

CHALLENGE_MARKERS = [
    re.compile(r"(?i)captcha"),
    re.compile(r"(?i)recaptcha"),
    re.compile(r"(?i)hcaptcha"),
    re.compile(r"(?i)turnstile"),
    re.compile(r"(?i)two[-_ ]?factor"),
    re.compile(r"(?i)2fa"),
    re.compile(r"(?i)mfa"),
    re.compile(r"(?i)verification code"),
    re.compile(r"(?i)bot[-_ ]?protect"),
    re.compile(r"(?i)cloudflare"),
]

# Distinctive interstitial / hard-block phrases for scanning rendered HTML
# pages. Deliberately NOT naive substrings like "captcha" or "cloudflare":
# normal BOTB pages embed a "Powered by reCAPTCHA" footer attribution and
# cdnjs.cloudflare.com script URLs, which are not challenges (verified live
# 2026-11-28 against the public Spot-the-Ball page).
PAGE_CHALLENGE_MARKERS = [
    re.compile(r"(?i)just a moment"),
    re.compile(r"(?i)attention required"),
    re.compile(r"(?i)checking your browser"),
    re.compile(r"(?i)verify you are (a )?human"),
    re.compile(r"(?i)please complete the security check"),
    re.compile(r"(?i)cf[-_]chl"),
    re.compile(r"(?i)challenge[-_]platform"),
    re.compile(r"(?i)hcaptcha\.com/1/api\.js"),
    re.compile(r"(?i)captcha-delivery\.com"),
    re.compile(r"(?i)px-captcha"),
]


@dataclass
class BotbStatus:
    mode: str  # "manual_upload_fallback" | "session_active" | "blocked" | "not_configured"
    connected: bool
    detail: str
    competitions: List[Dict] = None

    def __post_init__(self) -> None:
        if self.competitions is None:
            self.competitions = []


@dataclass
class FetchedPicture:
    """A competition picture retrieved live from BOTB's public endpoint,
    with the verified response metadata needed for identity checks."""

    image_guid: str
    source_url: str
    data: bytes
    mime_type: str
    sha256: str
    content_length: int
    retrieved_at_utc: str
    http_status: int

    def to_retrieval_metadata(self) -> Dict:
        return {
            "retrieved_by": "application_self_retrieved",
            "image_guid": self.image_guid,
            "source_url": self.source_url,
            "sha256": self.sha256,
            "mime_type": self.mime_type,
            "content_length": self.content_length,
            "retrieved_at_utc": self.retrieved_at_utc,
            "http_status": self.http_status,
        }


@dataclass
class CompetitionSnapshot:
    """Identified live competition, from BOTB's own public data endpoint."""

    competition_id: str
    title: str
    picture_type_id: Optional[int]
    end_time_utc: Optional[str]
    page_url: Optional[str]
    card_image_url: Optional[str]
    retrieved_at_utc: str
    source: str = "public_api"
    note: str = ""

    def to_dict(self) -> Dict:
        return {
            "competition_id": self.competition_id,
            "title": self.title,
            "picture_type_id": self.picture_type_id,
            "end_time_utc": self.end_time_utc,
            "page_url": self.page_url,
            "card_image_url": self.card_image_url,
            "retrieved_at_utc": self.retrieved_at_utc,
            "source": self.source,
            "note": self.note,
        }


class BotbClient:
    """Restricted BOTB integration. Honours website rules by design."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client: Optional[httpx.Client] = None
        self._logged_in = False

    # -- capability reporting --------------------------------------------------
    def status(self) -> BotbStatus:
        base = ("The competition picture endpoint is anonymously retrievable "
                "and explicitly allowed by robots.txt (verified 2026-11-28/29: "
                "retrieved bytes matched the owner-supplied original exactly). "
                "Competition-data scraping is refused because robots.txt "
                "disallows /umbraco data endpoints; the current competition "
                "comes from owner-supplied page-capture metadata, and original "
                "images arrive by owner upload or GUID-based live retrieval. ")
        if not self.config.botb_credentials_present():
            return BotbStatus(
                mode="manual_upload_fallback", connected=False,
                detail=base + "BOTB_EMAIL / BOTB_PASSWORD not set; manual image "
                       "upload is the active workflow.")
        if not self.config.botb_automation_enabled:
            return BotbStatus(
                mode="manual_upload_fallback", connected=False,
                detail=base + "Credentials present but BOTB_AUTOMATION_ENABLED=false. "
                       "Manual upload workflow is active. Automated access requires "
                       "confirmation that BOTB permits it in their terms.")
        return BotbStatus(
            mode="manual_upload_fallback", connected=False,
            detail=base + "Automation flag set, but no verified session yet. Run "
                   "scripts/selftest.py --component botb to attempt a permitted "
                   "login check; the client aborts on any security challenge.")

    # -- plain browser-style GET helpers ----------------------------------------
    @staticmethod
    def _browser_headers() -> Dict[str, str]:
        return {
            "User-Agent": "Mozilla/5.0 (compatible; botb-vision-ai/0.2; private owner tool)",
            "Accept": "application/json, text/html",
        }

    # -- competition identity: owner-supplied page-capture metadata -------------
    @staticmethod
    def snapshot_from_owner_capture(meta: Dict) -> CompetitionSnapshot:
        """Build a CompetitionSnapshot from OWNER-SUPPLIED page-capture JSON
        (the Spot-the-Ball page's own metadata, captured by the owner's
        browser session while playing).

        This is the compliant source of the current competition: robots.txt
        disallows /umbraco (except the picture endpoint), so the application
        does not scrape competition data; the owner provides the capture and
        the app verifies facts against it (GUIDs, dimensions, image hash).

        Only source-derived facts are used; nothing is invented.
        """
        competition_guid = (meta.get("competitionGuid") or "").strip().lower()
        if not competition_guid or not GUID_RE.match(competition_guid):
            raise RuntimeError(
                "owner capture metadata has no valid competitionGuid; refusing "
                "to register an unidentified competition")
        image = meta.get("image") or {}
        image_guid = ""
        src = image.get("src") or ""
        m = re.search(r"competitionpictureguid=([0-9a-fA-F-]{36})", src)
        if m:
            image_guid = m.group(1).lower()
        now = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        note_bits = [f"captured {meta.get('savedAt') or 'unknown time'}"]
        if image_guid:
            note_bits.append(f"image GUID {image_guid}")
        if image.get("naturalWidth"):
            note_bits.append(
                f"source image {image.get('naturalWidth')}x{image.get('naturalHeight')}")
        counter = meta.get("imageCounter") or {}
        if counter.get("text"):
            note_bits.append(f"image counter {counter['text']}")
        return CompetitionSnapshot(
            competition_id=competition_guid,
            title=str(meta.get("pageTitle") or "Spot The Ball"),
            picture_type_id=None,
            end_time_utc=None,  # capture metadata does not contain the close time
            page_url=meta.get("pageUrl"),
            card_image_url=src or None,
            retrieved_at_utc=now,
            source="owner_capture_metadata",
            note="; ".join(note_bits),
        )

    def fetch_current_competition(self, timeout: float = 30.0) -> CompetitionSnapshot:
        """REFUSED BY DESIGN.

        BOTB's robots.txt (verified 2026-11-28) disallows /umbraco, where the
        dynamic-content competition-data endpoints live; only
        /umbraco/botb/spottheball/getcompetitionpicture/ is explicitly
        allowed. This client honours website rules, so it does not scrape
        competition data from the disallowed surface. The current competition
        is identified from owner-supplied page-capture metadata instead -
        see snapshot_from_owner_capture().
        """
        raise RuntimeError(
            "automated competition-data retrieval is refused: BOTB robots.txt "
            "disallows /umbraco (only /umbraco/botb/spottheball/"
            "getcompetitionpicture/ is explicitly allowed; verified 2026-11-28). "
            "Register the current competition from owner-supplied page-capture "
            "metadata (snapshot_from_owner_capture) or a manual reference.")

    def probe_stb_page_access(self, timeout: float = 30.0) -> BotbStatus:
        """One plain GET of the public Spot-the-Ball page to classify access.

        Verified live behaviour: anonymous requests receive the LOGIN page,
        which means the playable photograph requires an authenticated session.
        The result is reported honestly; nothing is retried, bypassed or
        brute-forced.
        """
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True,
                              headers=self._browser_headers()) as client:
                resp = client.get(BOTB_STB_PAGE_URL)
        except httpx.HTTPError as exc:
            return BotbStatus(mode="blocked", connected=False,
                              detail=f"network error reaching BOTB: {redact_exception(exc)}")
        page = resp.text
        # Classification order matters: the login page embeds reCAPTCHA and
        # "verification code" strings in its own scripts, so the login-page
        # identity must be checked FIRST to classify it as login_required
        # rather than a generic hard block.
        for marker in LOGIN_PAGE_MARKERS:
            if marker.search(page):
                return BotbStatus(
                    mode="login_required", connected=False,
                    detail="The Spot-the-Ball page requires an authenticated "
                           "session (anonymous requests receive the login page) "
                           "and the login form is protected by reCAPTCHA, so "
                           "automated retrieval is refused by design. Please "
                           "upload the original competition image or screenshot; "
                           "it will be verified against the live competition ID "
                           "and analysed.")
        for marker in PAGE_CHALLENGE_MARKERS:
            if marker.search(page):
                return BotbStatus(
                    mode="blocked", connected=False,
                    detail=f"page presents a bot-protection interstitial "
                           f"({marker.pattern}); access refused by design.")
        if resp.status_code != 200:
            return BotbStatus(mode="blocked", connected=False,
                              detail=f"page returned HTTP {resp.status_code}.")
        title_match = re.search(r"<title>([^<]{0,120})</title>", page, re.I)
        title = (title_match.group(1).strip() if title_match else "")
        if "spot the ball" in title.lower():
            return BotbStatus(
                mode="page_public", connected=False,
                detail=f"Public page reachable (title: '{title}') but it embeds "
                       "no competition photograph: the playable image is "
                       "delivered by the authenticated game session, which is "
                       "not accessed automatically. Please upload the original "
                       "competition image or screenshot for analysis.")
        return BotbStatus(
            mode="manual_upload_fallback", connected=False,
            detail="Page reachable without login challenge but no competition "
                   "photograph markup was recognised; upload remains the route.")

    # -- verified live picture retrieval (robots.txt-authorised) -----------------
    def fetch_competition_picture(self, image_guid: str,
                                  timeout: float = 30.0) -> "FetchedPicture":
        """Retrieve a competition picture from BOTB's public, robots.txt-
        authorised image endpoint and verify the response.

        The caller supplies the image GUID (typically from owner-provided
        page capture metadata). A GUID alone does NOT prove the image belongs
        to the currently active competition - the returned FetchedPicture
        carries the retrieval metadata and SHA-256 so callers can verify it
        against an expected identity before any analysis.

        No bypass of any kind: one plain GET, anonymous, public endpoint. If
        BOTB responds with an error, HTML, or a challenge, the failure is
        reported honestly and no image is fabricated.
        """
        if not image_guid or not GUID_RE.match(image_guid):
            raise RuntimeError("invalid competitionpictureguid; refusing to guess")
        url = BOTB_PICTURE_URL_TEMPLATE.format(image_guid=image_guid.lower())
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True,
                              headers=self._browser_headers()) as client:
                resp = client.get(url)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"BOTB picture endpoint unreachable: {redact_exception(exc)}") from exc
        body = resp.content or b""
        # A challenge / login page arrives as HTML, never as an image.
        if resp.status_code != 200 or not body.startswith(b"\xff\xd8\xff"):
            marker_hit = None
            for marker in PAGE_CHALLENGE_MARKERS:
                if marker.search(resp.text[:4000]):
                    marker_hit = marker.pattern
                    break
            raise RuntimeError(
                f"BOTB picture endpoint did not return a JPEG image "
                f"(HTTP {resp.status_code}"
                + (f", challenge marker: {marker_hit}" if marker_hit else "")
                + "); live retrieval refused, no image fabricated.")
        mime = (resp.headers.get("content-type") or "").split(";")[0].strip()
        return FetchedPicture(
            image_guid=image_guid.lower(),
            source_url=url,
            data=body,
            mime_type=mime or "image/jpeg",
            sha256=hashlib.sha256(body).hexdigest(),
            content_length=int(resp.headers.get("content-length") or len(body)),
            retrieved_at_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            http_status=resp.status_code,
        )

    # -- restricted automated access (opt-in) -----------------------------------
    def attempt_login_probe(self) -> BotbStatus:
        """Attempt ONLY a plain GET of the login page to classify whether
        automated login is even possible without touching security controls.

        If any challenge marker is found, the result is BLOCKED and no
        credentials are submitted. This is a probe, not a bypass.
        """
        if not self.config.botb_credentials_present():
            return self.status()
        try:
            with httpx.Client(timeout=30, follow_redirects=True,
                              headers={"User-Agent": "botb-vision-ai/0.1 (owner-authorized)"}) as client:
                resp = client.get(BOTB_LOGIN_URL)
            page = resp.text.lower()
            for marker in CHALLENGE_MARKERS:
                if marker.search(page):
                    return BotbStatus(
                        mode="blocked", connected=False,
                        detail=f"Login page presents a security challenge "
                               f"(matched: {marker.pattern}); automated login is "
                               f"refused by design. Manual upload remains available.")
            if resp.status_code != 200:
                return BotbStatus(
                    mode="blocked", connected=False,
                    detail=f"Login page returned HTTP {resp.status_code}; "
                           f"automated access not attempted.")
            return BotbStatus(
                mode="manual_upload_fallback", connected=False,
                detail="Login page reachable with no obvious challenge markers; "
                       "interactive login requires a real browser session, which "
                       "is not attempted without explicit owner confirmation that "
                       "BOTB permits automated access.")
        except httpx.HTTPError as exc:
            return BotbStatus(mode="blocked", connected=False,
                              detail=f"network error reaching BOTB: {redact_exception(exc)}")

    # -- manual workflow helpers --------------------------------------------------
    @staticmethod
    def parse_competition_hint(text: str) -> Optional[str]:
        """Extract a competition identifier from owner-typed text.

        A full competition GUID (from the owner's page capture) takes
        precedence; otherwise a standalone decimal id ('BOTB #12345').
        Digit runs inside GUIDs / hex tokens are never treated as ids."""
        guid = re.search(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
            text or "")
        if guid:
            return guid.group(0).lower()
        match = re.search(r"(?<![0-9A-Za-z])#?(\d{3,10})(?![0-9A-Za-z])", text or "")
        return match.group(1) if match else None
