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

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from .config import Config, redact_exception

log = logging.getLogger(__name__)

BOTB_LOGIN_URL = "https://www.botb.com/login"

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


@dataclass
class BotbStatus:
    mode: str  # "manual_upload_fallback" | "session_active" | "blocked" | "not_configured"
    connected: bool
    detail: str
    competitions: List[Dict] = None

    def __post_init__(self) -> None:
        if self.competitions is None:
            self.competitions = []


class BotbClient:
    """Restricted BOTB integration. Honours website rules by design."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._client: Optional[httpx.Client] = None
        self._logged_in = False

    # -- capability reporting --------------------------------------------------
    def status(self) -> BotbStatus:
        if not self.config.botb_credentials_present():
            return BotbStatus(
                mode="not_configured", connected=False,
                detail="BOTB_EMAIL / BOTB_PASSWORD not set; manual image upload is the active workflow.")
        if not self.config.botb_automation_enabled:
            return BotbStatus(
                mode="manual_upload_fallback", connected=False,
                detail="Credentials present but BOTB_AUTOMATION_ENABLED=false. "
                       "Manual upload workflow is active. Automated access requires "
                       "confirmation that BOTB permits it in their terms.")
        return BotbStatus(
            mode="manual_upload_fallback", connected=False,
            detail="Automation flag set, but no verified session yet. Run "
                   "scripts/selftest.py --component botb to attempt a permitted "
                   "login check; the client aborts on any security challenge.")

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
        """Extract a competition identifier from owner-typed text, e.g.
        'BOTB #12345 weekend' -> '12345'. Purely local parsing."""
        match = re.search(r"#?(\d{3,10})", text)
        return match.group(1) if match else None
