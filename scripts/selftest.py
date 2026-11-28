#!/usr/bin/env python3
"""Integration self-test.

Runs REAL connectivity checks where secrets are configured and reports honest
BLOCKED results where they are not. Never prints secret values.

Usage:
    python scripts/selftest.py                 # all components
    python scripts/selftest.py --component zai # one component
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from botbvision.config import Config, validate_requirements  # noqa: E402
from botbvision.database import Database  # noqa: E402


def test_database(config: Config) -> dict:
    try:
        db = Database("sqlite:///storage/selftest.db", config.storage_dir)
        db.migrate()
        db.set_integration("selftest", "ok", "database write/read verified")
        row = db.get_integration("selftest")
        return {"component": "database", "status": "PASS" if row else "FAIL",
                "detail": "migrations applied; write+read verified"}
    except Exception as exc:  # noqa: BLE001
        return {"component": "database", "status": "FAIL", "detail": str(exc)[:300]}


def test_telegram(config: Config) -> dict:
    report = validate_requirements(config, "telegram")
    if not report.ok:
        return {"component": "telegram", "status": "BLOCKED",
                "detail": report.summary() + " (set TELEGRAM_BOT_TOKEN and "
                          "TELEGRAM_CHAT_ID as environment variables or repo secrets)"}
    import httpx
    # getMe is a safe, read-only identity check.
    resp = httpx.post("https://api.telegram.org/bot"
                      f"{config.telegram_bot_token}/getMe", timeout=20)
    data = resp.json()
    if data.get("ok"):
        bot_name = data["result"].get("username", "?")
        return {"component": "telegram", "status": "PASS",
                "detail": f"authenticated as @{bot_name} via getMe"}
    return {"component": "telegram", "status": "FAIL",
            "detail": f"getMe failed: {data.get('description', 'unknown')}"}


def test_zai(config: Config) -> dict:
    report = validate_requirements(config, "zai")
    if not report.ok:
        return {"component": "zai", "status": "BLOCKED",
                "detail": report.summary() + " (set ZAI_API_KEY as an environment "
                          "variable or repository secret)"}
    from botbvision.providers.zai_vlm import ZaiVisionProvider
    provider = ZaiVisionProvider(config)
    messages = [{"role": "user", "content": "Reply with the single word: ok"}]
    try:
        result = provider._post_chat(config.zai_primary_model, messages)
        text = (result.get("choices") or [{}])[0].get("message", {}).get("content", "")
        return {"component": "zai", "status": "PASS",
                "detail": f"model {config.zai_primary_model} responded "
                          f"({len(text)} chars)"}
    except Exception as exc:  # noqa: BLE001
        return {"component": "zai", "status": "FAIL", "detail": str(exc)[:300]}


def test_botb(config: Config) -> dict:
    from botbvision.botb_client import BotbClient
    st = BotbClient(config).attempt_login_probe()
    status = {"manual_upload_fallback": "PARTIAL", "not_configured": "BLOCKED",
              "blocked": "BLOCKED", "session_active": "PASS"}.get(st.mode, "FAIL")
    return {"component": "botb", "status": status, "detail": st.detail[:300]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--component", default="all",
                        choices=["all", "database", "telegram", "zai", "botb"])
    args = parser.parse_args()

    config = Config.from_env()
    tests = {"database": test_database, "telegram": test_telegram,
             "zai": test_zai, "botb": test_botb}
    selected = tests if args.component == "all" else {args.component: tests[args.component]}

    results = [fn(config) for fn in selected.values()]
    print(json.dumps(results, indent=2))
    ok = all(r["status"] in ("PASS", "PARTIAL", "BLOCKED") for r in results)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
