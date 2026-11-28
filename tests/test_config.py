"""Security and configuration tests.

All credential-shaped strings in this file are synthetic and built at runtime
so that no literal credential-shaped string is committed (enforced by
scripts/check_no_secrets.py).
"""

import os

from botbvision.config import Config, redact, redact_mapping, validate_requirements


def _fake_token() -> str:
    """Synthetic Telegram-token-shaped string (never a real credential)."""
    return "1" * 10 + ":" + "A" * 35


def test_redact_telegram_token():
    token = _fake_token()
    text = f"error connecting {token} failed"
    out = redact(text)
    assert "[REDACTED]" in out
    assert token not in out


def test_redact_github_pat():
    text = "auth with " + "gh" + "p" + "_" + "A" * 36 + " failed"
    assert "[REDACTED]" in redact(text)
    assert "ghp_" + "A" * 36 not in redact(text)


def test_redact_password_key():
    assert redact("password=hunter2") == "password=[REDACTED]"
    assert "hunter2" not in redact("password=hunter2")
    assert "hunter2" not in redact("PASSWORD = hunter2")


def test_redact_bearer_header():
    out = redact("Authorization: Bearer verylongsecretvalue123")
    assert "verylongsecretvalue123" not in out


def test_redact_mapping():
    safe = redact_mapping({"bot_token": "abc", "count": 5})
    assert safe["bot_token"] == "[REDACTED]"
    assert safe["count"] == 5


def test_config_repr_hides_secrets():
    token = _fake_token()
    config = Config(telegram_bot_token=token, telegram_chat_id="1" * 10)
    assert token not in repr(config)


def test_validate_requirements_missing(monkeypatch):
    for var in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "ZAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    config = Config.from_env()
    report = validate_requirements(config, "telegram")
    assert not report.ok
    assert set(report.missing) == {"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}


def test_validate_requirements_ok(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", _fake_token())
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1" * 10)
    config = Config.from_env()
    assert validate_requirements(config, "telegram").ok


def test_owner_check():
    owner = "1" * 10
    config = Config(telegram_chat_id=owner)
    assert config.is_owner(chat_id=int(owner), telegram_id=None)
    assert config.is_owner(chat_id=None, telegram_id=int(owner))
    assert not config.is_owner(chat_id=111, telegram_id=222)
    assert not Config(telegram_chat_id=None).is_owner(1, 1)
