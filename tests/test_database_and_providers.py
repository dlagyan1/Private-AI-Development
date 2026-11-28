"""Database, Z.ai provider parsing and BOTB client tests."""

import json

import pytest
from sqlalchemy import select

from botbvision.config import Config
from botbvision.database import Analysis, Candidate, Database, ImageRecord
from botbvision.providers.zai_vlm import ZaiVisionProvider, _extract_json
from botbvision.botb_client import BotbClient


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def test_migrations_apply(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/test.db")
    version = db.migrate()
    assert version == 2
    # idempotent
    assert db.migrate() == 2


def test_v1_to_v2_migration_adds_identity_columns(tmp_path):
    """A schema-v1 database (e.g. from an older deployment) must upgrade to
    v2 and gain the image-identity columns without data loss."""
    import sqlalchemy as sa

    db_path = str(tmp_path / "upgrade.db")
    engine = sa.create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        for stmt in [
            "CREATE TABLE schema_version (version INTEGER NOT NULL)",
            "INSERT INTO schema_version (version) VALUES (1)",
            "CREATE TABLE images (id INTEGER PRIMARY KEY, competition_fk INTEGER, "
            "sha256 VARCHAR(64), original_path VARCHAR(512), width INTEGER, "
            "height INTEGER, file_format VARCHAR(32), file_size_bytes INTEGER, "
            "is_full_resolution BOOLEAN, source VARCHAR(64), created_at DATETIME)",
        ]:
            conn.execute(sa.text(stmt))
    db = Database(f"sqlite:///{db_path}")
    assert db.migrate() == 2
    with db.session() as s:
        s.execute(sa.text(
            "INSERT INTO images (sha256, original_path, width, height) "
            "VALUES (:sha, '/tmp/old.jpg', 100, 100)"),
            {"sha": "b" * 64})
        s.commit()
    with db.session() as s:
        row = s.execute(sa.text(
            "SELECT sha256, source_classification, phash FROM images")).first()
        assert row[0] == "b" * 64
        assert row[1] is None  # identity columns present, backfilled empty


def test_candidate_persistence_roundtrip(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/test.db")
    db.migrate()
    with db.session() as s:
        image = ImageRecord(sha256="a" * 64, original_path="/tmp/x.jpg",
                            width=1000, height=800, file_format="jpeg")
        s.add(image)
        s.flush()
        analysis = Analysis(image_fk=image.id, status="completed")
        s.add(analysis)
        s.flush()
        s.add(Candidate(analysis_fk=analysis.id, rank=1, x_px=500, y_px=400,
                        x_norm=0.5, y_norm=0.5, confidence=0.82,
                        evidence="gaze of three players", methods=json.dumps(["cv", "vlm"])))
        s.commit()
        analysis_id = analysis.id
        image_id = image.id

    with db.session() as s:
        row = s.get(Analysis, analysis_id)
        assert row.image.sha256 == "a" * 64
        assert len(row.candidates) == 1
        cand = row.candidates[0]
        assert (cand.x_px, cand.y_px) == (500, 400)
        assert cand.x_norm == 0.5
        assert json.loads(cand.methods) == ["cv", "vlm"]


def test_integration_status_upsert(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/test.db")
    db.migrate()
    db.set_integration("zai", "blocked", "no key")
    db.set_integration("zai", "ok", "verified with real request")
    row = db.get_integration("zai")
    assert row.state == "ok"


def test_log_event(tmp_path):
    db = Database(f"sqlite:///{tmp_path}/test.db")
    db.migrate()
    db.log_event("ERROR", "test", "something failed")
    with db.session() as s:
        from botbvision.database import SystemLog
        logs = s.execute(select(SystemLog)).scalars().all()
    assert len(logs) == 1 and logs[0].level == "ERROR"


# ---------------------------------------------------------------------------
# Z.ai provider response parsing
# ---------------------------------------------------------------------------

def _fake_response(content: str, model="glm-5.3-flashx"):
    return {"choices": [{"message": {"content": content}}],
            "usage": {"total_tokens": 123}}


def test_parse_valid_vlm_json():
    provider = ZaiVisionProvider(Config())
    content = json.dumps({
        "reasoning_summary": "players look up and left",
        "candidates": [
            {"x_norm": 0.42, "y_norm": 0.33, "confidence": 0.7,
             "evidence": "three players' gaze converge",
             "contradictory_evidence": "keeper not looking"},
            {"x_norm": 0.9, "y_norm": 0.9, "confidence": 0.2, "evidence": "low"},
        ]})
    resp = provider._parse_response("glm-5.3-flashx", _fake_response(content), 500)
    assert len(resp.candidates) == 2
    assert resp.candidates[0].confidence == 0.7
    assert resp.usage["total_tokens"] == 123


def test_parse_rejects_out_of_range():
    provider = ZaiVisionProvider(Config())
    content = json.dumps({"candidates": [
        {"x_norm": 1.5, "y_norm": 0.1, "confidence": 0.9},
        {"x_norm": 0.2, "y_norm": 0.3, "confidence": 0.4},
    ]})
    resp = provider._parse_response("m", _fake_response(content), 1)
    assert len(resp.candidates) == 1
    assert resp.candidates[0].x_norm == 0.2


def test_parse_handles_markdown_fences():
    provider = ZaiVisionProvider(Config())
    content = "```json\n{\"candidates\": [{\"x_norm\": 0.1, \"y_norm\": 0.2, \"confidence\": 0.5}]}\n```"
    resp = provider._parse_response("m", _fake_response(content), 1)
    assert len(resp.candidates) == 1


def test_parse_garbage_returns_empty():
    provider = ZaiVisionProvider(Config())
    resp = provider._parse_response("m", _fake_response("no json here at all"), 1)
    assert resp.candidates == []


def test_extract_json():
    assert _extract_json('prefix {"a": 1} suffix') == {"a": 1}
    assert _extract_json("") is None
    assert _extract_json("nothing") is None


def test_analyse_image_requires_key():
    provider = ZaiVisionProvider(Config())
    with pytest.raises(Exception, match="ZAI_API_KEY"):
        provider.analyse_image("nonexistent.jpg")


# ---------------------------------------------------------------------------
# BOTB client: restricted behaviour
# ---------------------------------------------------------------------------

def test_botb_not_configured():
    client = BotbClient(Config())
    st = client.status()
    # The client never reports "not_configured"; it always falls back honestly.
    assert st.mode == "manual_upload_fallback"
    assert not st.connected
    assert "BOTB_EMAIL / BOTB_PASSWORD not set" in st.detail


def test_botb_manual_fallback_default(monkeypatch):
    config = Config(botb_email="owner@example.com", botb_password="not-real")
    st = BotbClient(config).status()
    assert st.mode == "manual_upload_fallback"
    assert not st.connected


def test_botb_probe_never_bypasses(monkeypatch):
    """With a challenge marker present the probe must refuse automated login."""
    import httpx
    class FakeResp:
        status_code = 200
        text = "<html>Please complete reCAPTCHA to continue</html>"
    class FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get(self, *a, **k): return FakeResp()
    monkeypatch.setattr(httpx, "Client", FakeClient)
    config = Config(botb_email="owner@example.com", botb_password="not-real",
                    botb_automation_enabled=True)
    st = BotbClient(config).attempt_login_probe()
    assert st.mode == "blocked"
    assert "challenge" in st.detail.lower()
    assert not st.connected


def test_parse_competition_hint():
    assert BotbClient.parse_competition_hint("BOTB #12345 weekend") == "12345"
    assert BotbClient.parse_competition_hint("comp 999") == "999"
    assert BotbClient.parse_competition_hint("no numbers") is None
