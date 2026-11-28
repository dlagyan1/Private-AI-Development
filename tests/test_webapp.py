"""Web interface tests."""

import os

import pytest
from fastapi.testclient import TestClient

from botbvision.config import Config
from botbvision.database import Database


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/web.db")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    from botbvision import webapp
    db = Database(webapp.Config.from_env().database_url, webapp.Config.from_env().storage_dir)
    db.migrate()
    webapp.app.dependency_overrides = {}
    return TestClient(webapp.app)


def test_home_renders_mobile_layout(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "BOTB Vision AI" in html
    assert "viewport" in html  # mobile-friendly meta tag
    assert "manual" in html or "not configured" in html


def test_history_page(client):
    resp = client.get("/history")
    assert resp.status_code == 200
    assert "History" in resp.text


def test_analysis_404(client):
    resp = client.get("/analysis/99999")
    assert resp.status_code == 404


def test_web_token_protection(monkeypatch, client):
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "s3crettoken")
    resp = client.get("/history")
    assert resp.status_code == 401
    resp = client.get("/history?token=s3crettoken")
    assert resp.status_code == 200
