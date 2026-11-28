"""Central configuration and secrets validation.

All credentials come exclusively from environment variables. No secret value is
ever stored in source code, logs, exceptions or Telegram output. Values that
could be sensitive are always passed through `redact()` before being logged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Environment variable names. Values are read only at runtime.
ENV_GITHUB_TOKEN = "GITHUB_TOKEN"
ENV_TELEGRAM_BOT_TOKEN = "TELEGRAM_BOT_TOKEN"
ENV_TELEGRAM_CHAT_ID = "TELEGRAM_CHAT_ID"
ENV_BOTB_EMAIL = "BOTB_EMAIL"
ENV_BOTB_PASSWORD = "BOTB_PASSWORD"
ENV_ZAI_API_KEY = "ZAI_API_KEY"

REQUIRED_FOR_TELEGRAM = [ENV_TELEGRAM_BOT_TOKEN, ENV_TELEGRAM_CHAT_ID]
REQUIRED_FOR_ZAI = [ENV_ZAI_API_KEY]
REQUIRED_FOR_BOTB = [ENV_BOTB_EMAIL, ENV_BOTB_PASSWORD]

ALL_SECRET_VARS = [
    ENV_GITHUB_TOKEN,
    ENV_TELEGRAM_BOT_TOKEN,
    ENV_TELEGRAM_CHAT_ID,
    ENV_BOTB_EMAIL,
    ENV_BOTB_PASSWORD,
    ENV_ZAI_API_KEY,
]

# Verified against https://docs.z.ai (official developer documentation).
ZAI_CHAT_COMPLETIONS_URL = "https://api.z.ai/api/paas/v4/chat/completions"
# Vision-capable models per official docs (image input via image_url blocks).
ZAI_VISION_MODELS = ["glm-5.3-flashx", "glm-5.3-flash"]


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


@dataclass
class Config:
    """Runtime configuration loaded exclusively from the environment."""

    telegram_bot_token: Optional[str] = field(default=None, repr=False)
    telegram_chat_id: Optional[str] = field(default=None, repr=False)
    botb_email: Optional[str] = field(default=None, repr=False)
    botb_password: Optional[str] = field(default=None, repr=False)
    zai_api_key: Optional[str] = field(default=None, repr=False)
    github_token: Optional[str] = field(default=None, repr=False)

    zai_primary_model: str = "glm-5.3-flashx"
    zai_fallback_model: str = "glm-5.3-flash"
    zai_timeout_seconds: int = 120
    zai_max_retries: int = 3

    botb_automation_enabled: bool = False  # manual-upload mode unless explicitly enabled
    database_url: str = "sqlite:///storage/botbvision.db"
    storage_dir: str = "storage"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            telegram_bot_token=_env(ENV_TELEGRAM_BOT_TOKEN),
            telegram_chat_id=_env(ENV_TELEGRAM_CHAT_ID),
            botb_email=_env(ENV_BOTB_EMAIL),
            botb_password=_env(ENV_BOTB_PASSWORD),
            zai_api_key=_env(ENV_ZAI_API_KEY),
            github_token=_env(ENV_GITHUB_TOKEN),
            zai_primary_model=_env("ZAI_PRIMARY_MODEL") or ZAI_VISION_MODELS[0],
            database_url=_env("DATABASE_URL") or "sqlite:///storage/botbvision.db",
            storage_dir=_env("STORAGE_DIR") or "storage",
            botb_automation_enabled=(
                (_env("BOTB_AUTOMATION_ENABLED") or "false").lower() == "true"
            ),
            log_level=_env("LOG_LEVEL") or "INFO",
        )

    # -- capability checks -------------------------------------------------
    def telegram_ready(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_id)

    def zai_ready(self) -> bool:
        return bool(self.zai_api_key)

    def botb_credentials_present(self) -> bool:
        return bool(self.botb_email and self.botb_password)

    def is_owner(self, chat_id: Optional[int], telegram_id: Optional[int]) -> bool:
        """Owner check. Accepts either the chat id or the telegram user id."""
        if not self.telegram_chat_id:
            return False
        expected = self.telegram_chat_id
        got = {str(chat_id) if chat_id is not None else None,
               str(telegram_id) if telegram_id is not None else None}
        return expected in got


@dataclass
class ConfigReport:
    """Result of validating required secrets before starting a service."""

    component: str
    ok: bool
    missing: List[str]
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.ok:
            return f"[{self.component}] OK - all required secrets present."
        return (
            f"[{self.component}] BLOCKED - missing env vars: "
            f"{', '.join(self.missing)}. Set them in the environment or in "
            f"GitHub repository secrets; never commit real values."
        )


def validate_requirements(config: Config, component: str) -> ConfigReport:
    """Validate that required secrets exist before starting dependent services."""
    required: List[str] = []
    if component == "telegram":
        required = REQUIRED_FOR_TELEGRAM
    elif component == "zai":
        required = REQUIRED_FOR_ZAI
    elif component == "botb":
        required = REQUIRED_FOR_BOTB
    elif component == "all":
        required = ALL_SECRET_VARS
    else:
        raise ValueError(f"unknown component: {component}")

    values = {
        ENV_TELEGRAM_BOT_TOKEN: config.telegram_bot_token,
        ENV_TELEGRAM_CHAT_ID: config.telegram_chat_id,
        ENV_BOTB_EMAIL: config.botb_email,
        ENV_BOTB_PASSWORD: config.botb_password,
        ENV_ZAI_API_KEY: config.zai_api_key,
        ENV_GITHUB_TOKEN: config.github_token,
    }
    missing = [name for name in required if not values.get(name)]
    return ConfigReport(component=component, ok=not missing, missing=missing)


# ---------------------------------------------------------------------------
# Secret redaction helpers
# ---------------------------------------------------------------------------

_PATTERNS = [
    # Telegram bot tokens: <bot_id>:<35 alnum/underscore chars>
    re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}\b"),
    # GitHub PATs (classic and fine-grained)
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    # Generic API keys shaped like long base64/hex strings
    re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|[A-Za-z0-9]{32,}\.[A-Za-z0-9_-]{16,})\b"),
    # Bearer headers
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"),
]


def redact(text: Optional[str]) -> str:
    """Redact anything that looks like a credential from a diagnostic string."""
    if not text:
        return ""
    out = str(text)
    out = re.sub(r"(?i)(password|passwd|token|secret|api_?key)(\s*[=:]\s*)\S+",
                 r"\1\2[REDACTED]", out)
    for pattern in _PATTERNS:
        out = pattern.sub("[REDACTED]", out)
    return out


def redact_exception(exc: BaseException) -> str:
    return redact(f"{type(exc).__name__}: {exc}")


def redact_mapping(data: Dict) -> Dict:
    """Return a copy of a dict with sensitive-looking keys masked."""
    safe = {}
    for key, value in data.items():
        if re.search(r"(?i)password|token|secret|api_?key|authorization", str(key)):
            safe[key] = "[REDACTED]"
        else:
            safe[key] = value
    return safe
