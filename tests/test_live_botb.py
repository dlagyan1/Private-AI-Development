"""Tests for the live BOTB integration: public-API competition
identification, honest page-access classification, competition-change
detection, freshness reuse and restart persistence.

Network-dependent behaviour is exercised with httpx MockTransport; a separate
opt-in live check (scripts/live_check.py) performs real requests.
"""

from __future__ import annotations

import json

import httpx
import pytest
from sqlalchemy import select

from botbvision.botb_client import (
    BOTB_LOGIN_URL,
    BOTB_STB_PAGE_URL,
    BotbClient,
    CompetitionSnapshot,
)
from botbvision.config import Config
from botbvision.database import Database

# Real API shape captured from BOTB's public GetCompetitionCategories
# endpoint (2026-11-28); trimmed to the fields the parser reads. The endpoint
# itself is robots.txt-DISALLOWED (verified 2026-11-28), so the client refuses
# to scrape it; this fixture is retained only as reference documentation.
CATEGORIES_FIXTURE = [
    {
        "type": "featured",
        "title": "Featured Competitions",
        "competitions": [
            {
                "Title": "Dream Car",
                "CompetitionId": 7777,
                "CompetitionPictureTypeId": 1,
                "EndDateTime": "2026-11-29T23:59:00",
                "PageUrl": "/prizes/cars",
                "ImageUrl": "https://cdn.botb.com/media/5dvoo11r/card.webp",
            }
        ],
    },
    {
        "type": "endsToday",
        "title": "Ends Today",
        "competitions": [
            {
                "Title": "BMW M2 for 9p",
                "CompetitionId": 7731,
                "CompetitionPictureTypeId": 203,
                "EndDateTime": "2026-11-28T23:59:00",
                "PageUrl": "/prizes/2winbig",
                "ImageUrl": "https://cdn.botb.com/media/itvornpu/card.webp",
            }
        ],
    },
]

LOGIN_PAGE_FIXTURE = (
    "<!DOCTYPE html><html lang='en'><head><title>Login</title>"
    "<meta property='og:url' content='https://www.botb.com/login' />"
    "<meta name='apple-itunes-app' content='app-id=528229538, "
    "app-argument=https://www.botb.com/login?returnUrl=%2fspot-the-ball%3fcguid%3dabc' />"
    "</head><body>Powered by reCAPTCHA</body></html>"
)


@pytest.fixture()
def patch_http(monkeypatch):
    """Install an httpx MockTransport for every httpx.Client created during
    the test; automatically reverted by monkeypatch at teardown."""
    def _install(handler):
        original_init = httpx.Client.__init__

        def patched_init(self, *args, **kwargs):
            kwargs.pop("transport", None)
            original_init(self, *args, transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx.Client, "__init__", patched_init)
    return _install


# ---------------------------------------------------------------------------
# Live competition identification via the public API
# ---------------------------------------------------------------------------

def test_fetch_current_competition_refused_by_robots(patch_http):
    """Automated competition-data scraping is refused: robots.txt disallows
    /umbraco (verified 2026-11-28). The refusal must happen WITHOUT any
    network request being made."""
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no network request may be made")

    patch_http(handler)
    with pytest.raises(RuntimeError, match="robots.txt"):
        BotbClient(Config()).fetch_current_competition()


def test_snapshot_from_owner_capture_parses_real_fixture():
    """The compliant source of the current competition is owner-supplied
    page-capture metadata (the real fixture = the supplied Attachment 2)."""
    import os
    fixture = os.path.join(os.path.dirname(__file__), "fixtures",
                           "botb_capture_metadata.json")
    with open(fixture, encoding="utf-8") as f:
        meta = json.load(f)
    snap = BotbClient.snapshot_from_owner_capture(meta)
    assert snap.competition_id == "f148370b-5f2b-479a-92ac-b411bdfc4103"
    assert snap.source == "owner_capture_metadata"
    assert "16b896bb-a02f-4872-b20a-49b03cdfd4e9" in snap.note
    assert "2208x1668" in snap.note
    assert "1/73" in snap.note
    assert snap.page_url == meta["pageUrl"]


def test_snapshot_from_owner_capture_requires_valid_guid():
    with pytest.raises(RuntimeError, match="competitionGuid"):
        BotbClient.snapshot_from_owner_capture({"competitionGuid": "not-a-guid"})
    with pytest.raises(RuntimeError, match="competitionGuid"):
        BotbClient.snapshot_from_owner_capture({})


def test_register_competition_persists_capture_source(db):
    """An owner-capture-registered competition keeps its source attribution."""
    import os
    from botbvision.analysis import AnalysisService
    fixture = os.path.join(os.path.dirname(__file__), "fixtures",
                           "botb_capture_metadata.json")
    with open(fixture, encoding="utf-8") as f:
        meta = json.load(f)
    svc = AnalysisService(Config(), db)
    snap = BotbClient.snapshot_from_owner_capture(meta)
    svc.register_competition(snap)
    with db.session() as s:
        from botbvision.database import Competition
        row = s.execute(
            select(Competition).where(
                Competition.competition_id == "f148370b-5f2b-479a-92ac-b411bdfc4103")
        ).scalar_one()
    assert row.source == "owner_capture_metadata"
    assert row.title == "Spot The Ball"


# ---------------------------------------------------------------------------
# Honest page-access classification
# ---------------------------------------------------------------------------

def test_probe_stb_page_login_required(patch_http):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=LOGIN_PAGE_FIXTURE)

    patch_http(handler)
    st = BotbClient(Config()).probe_stb_page_access()
    assert st.mode == "login_required"
    assert "upload" in st.detail.lower()


def test_probe_stb_page_blocked_on_hard_challenge(patch_http):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="Just a moment... | Cloudflare interstitial")

    patch_http(handler)
    st = BotbClient(Config()).probe_stb_page_access()
    assert st.mode == "blocked"


def test_probe_stb_page_public_game_page_not_blocked(patch_http):
    """The real public Spot-the-Ball page embeds a 'Powered by reCAPTCHA'
    footer attribution and cdnjs.cloudflare.com script URLs; these are NOT
    challenges and must not be misclassified as blocks (verified live)."""
    page = ("<!DOCTYPE html><html><head><title>Spot The Ball</title></head>"
            "<body><script src='https://cdnjs.cloudflare.com/ajax/libs/gsap/3.10.3/gsap.min.js'>"
            "</script><footer>Powered by <a href='https://www.google.com/recaptcha'>"
            "reCAPTCHA</a></footer></body></html>")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=page)

    patch_http(handler)
    st = BotbClient(Config()).probe_stb_page_access()
    assert st.mode == "page_public"
    assert "upload" in st.detail.lower()


def test_login_probe_refuses_challenge(patch_http):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><title>Login</title>g-recaptcha</html>")

    patch_http(handler)
    # The probe only runs when BOTB credentials are present; synthetic values.
    config = Config(botb_email="owner@example.com", botb_password="not-real")
    st = BotbClient(config).attempt_login_probe()
    assert st.mode == "blocked"
    assert "captcha" in st.detail.lower()


# ---------------------------------------------------------------------------
# Competition-change detection and freshness reuse
# ---------------------------------------------------------------------------

@pytest.fixture()
def db(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/live.sqlite3", str(tmp_path / "storage"))
    db.migrate()
    return db


def _snap(cid: str, end_time: str = "2026-11-29T23:59:00") -> CompetitionSnapshot:
    return CompetitionSnapshot(
        competition_id=cid, title=f"Competition {cid}", picture_type_id=1,
        end_time_utc=end_time, page_url="/prizes/cars",
        card_image_url="https://cdn.botb.com/media/x/card.webp",
        retrieved_at_utc="2026-11-28T12:00:00+00:00", source="public_api")


def test_competition_change_creates_new_row(db):
    from sqlalchemy import select
    from botbvision.database import Competition
    from botbvision.analysis import AnalysisService

    svc = AnalysisService(Config(), db)
    svc.register_competition(_snap("7777"))
    svc.register_competition(_snap("8123", "2026-12-06T23:59:00"))
    with db.session() as s:
        rows = s.execute(select(Competition).order_by(Competition.id)).scalars().all()
    assert [r.competition_id for r in rows] == ["7777", "8123"]
    assert all(r.source == "public_api" for r in rows)


def test_register_competition_upserts_same_id(db):
    from sqlalchemy import select
    from botbvision.database import Competition
    from botbvision.analysis import AnalysisService

    svc = AnalysisService(Config(), db)
    svc.register_competition(_snap("7777"))
    svc.register_competition(_snap("7777"))
    with db.session() as s:
        rows = s.execute(select(Competition)).scalars().all()
    assert len(rows) == 1


def test_freshness_reuse_only_for_same_competition(db, tmp_path):
    """A completed analysis is reused only for the same live competition;
    a changed competition must NOT reuse the previous result."""
    import cv2
    import numpy as np
    from botbvision.analysis import AnalysisService

    svc = AnalysisService(Config(), db)
    svc.register_competition(_snap("7777"))
    svc.register_competition(_snap("8123"))

    img = (np.random.default_rng(7).integers(0, 255, (240, 320, 3))).astype("uint8")
    path = str(tmp_path / "pitch.png")
    cv2.imwrite(path, img)

    a1 = svc.run(path, competition_id="7777", source="upload")
    assert a1.status in ("completed", "no_candidates")
    if a1.status != "completed":
        pytest.skip("local CV engine produced no completed analysis on noise image")

    assert svc.latest_completed_analysis_for_competition("7777") == a1.id
    assert svc.latest_completed_analysis_for_competition("8123") is None


def test_database_persists_across_restart(tmp_path):
    """Simulate a service restart: close the engine, reopen the database file,
    verify competition rows and analyses survive."""
    from botbvision.analysis import AnalysisService
    from botbvision.database import Competition

    url = f"sqlite:///{tmp_path}/persist.sqlite3"
    db1 = Database(url, str(tmp_path / "storage"))
    db1.migrate()
    AnalysisService(Config(), db1).register_competition(_snap("7777"))

    del db1  # close the first "process"

    db2 = Database(url, str(tmp_path / "storage"))
    db2.migrate()
    with db2.session() as s:
        rows = s.execute(select(Competition)).scalars().all()
    assert len(rows) == 1
    assert rows[0].competition_id == "7777"
    assert rows[0].retrieved_at is not None


# ---------------------------------------------------------------------------
# Telegram bot: new commands registered
# ---------------------------------------------------------------------------

def test_bot_registers_required_commands():
    from botbvision.telegram_bot import BotbVisionBot

    class Recorder:
        def __init__(self):
            self.names = set()

        def add_handler(self, handler):
            commands = getattr(handler, "commands", None)
            if commands:
                self.names.update(commands)

    bot = BotbVisionBot.__new__(BotbVisionBot)  # skip __init__ (no secrets needed)
    app = Recorder()
    bot._register(app)
    for required in ("start", "help", "this_week", "analyse", "latest",
                     "botb_status", "competition", "history", "competitions"):
        assert required in app.names, f"missing command /{required}"


# ---------------------------------------------------------------------------
# Verified live picture retrieval (robots.txt-authorised public endpoint)
# ---------------------------------------------------------------------------

def test_fetch_competition_picture_verifies_jpeg_response():
    """With a mocked transport returning a real JPEG, the client must return
    a FetchedPicture carrying sha256 + retrieval metadata."""
    import hashlib as _hl

    from botbvision.botb_client import BOTB_PICTURE_URL_TEMPLATE, FetchedPicture

    jpeg = b"\xff\xd8\xff" + b"fakejpegdata" * 10 + b"\xff\xd9"
    guid = "16b896bb-a02f-4872-b20a-49b03cdfd4e9"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "www.botb.com"
        assert "getcompetitionpicture" in request.url.path
        return httpx.Response(200, content=jpeg,
                              headers={"content-type": "image/jpeg",
                                       "content-length": str(len(jpeg))})

    client = BotbClient(Config())
    import botbvision.botb_client as bc
    original_client = httpx.Client

    def patched(**kwargs):
        kwargs.pop("transport", None)
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    httpx.Client = patched
    try:
        fetched = client.fetch_competition_picture(guid)
    finally:
        httpx.Client = original_client
    assert isinstance(fetched, FetchedPicture)
    assert fetched.sha256 == _hl.sha256(jpeg).hexdigest()
    assert fetched.mime_type == "image/jpeg"
    assert fetched.http_status == 200
    assert fetched.to_retrieval_metadata()["retrieved_by"] == "application_self_retrieved"


def test_fetch_competition_picture_refuses_html_or_challenge():
    """A login page / challenge response must be refused, never parsed as an
    image, never fabricated."""
    from botbvision.botb_client import FetchedPicture  # noqa: F401

    html = b"<html><title>Login</title>please complete the security check</html>"
    guid = "16b896bb-a02f-4872-b20a-49b03cdfd4e9"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=html,
                              headers={"content-type": "text/html"})

    client = BotbClient(Config())
    import botbvision.botb_client as bc
    original_client = httpx.Client

    def patched(**kwargs):
        kwargs.pop("transport", None)
        return original_client(transport=httpx.MockTransport(handler), **kwargs)

    httpx.Client = patched
    try:
        with pytest.raises(RuntimeError):
            client.fetch_competition_picture(guid)
    finally:
        httpx.Client = original_client


def test_fetch_competition_picture_rejects_invalid_guid():
    client = BotbClient(Config())
    with pytest.raises(RuntimeError):
        client.fetch_competition_picture("not-a-guid")
    with pytest.raises(RuntimeError):
        client.fetch_competition_picture("")


def test_competition_hint_accepts_full_guid_and_standalone_ids():
    """A full competition GUID (owner-capture flow) takes precedence; digit
    runs inside GUID/hex tokens must never be parsed as ids - the wrong-image
    incident involved exactly such text."""
    assert BotbClient.parse_competition_hint("BOTB #12345 weekend") == "12345"
    assert BotbClient.parse_competition_hint("comp 12345") == "12345"
    assert BotbClient.parse_competition_hint(
        "f148370b-5f2b-479a-92ac-b411bdfc4103") == \
        "f148370b-5f2b-479a-92ac-b411bdfc4103"
    assert BotbClient.parse_competition_hint(
        "image f148370b-5f2b-479a-92ac-b411bdfc4103 please") == \
        "f148370b-5f2b-479a-92ac-b411bdfc4103"
    assert BotbClient.parse_competition_hint(
        "botb_f148370b_img1_2208x1668.jpg") is None
