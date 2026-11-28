"""Live diagnostic for the BOTB integration.

Performs ONLY the robots.txt-authorised, real-network checks and prints
honest JSON evidence:

1. robots.txt compliance classification (which endpoints may be touched).
2. Page-access classification for the Spot-the-Ball page (plain GET).
3. Optional: picture-endpoint verification for a known image GUID -
   set BOTB_CHECK_IMAGE_GUID in the environment to enable it. The retrieved
   bytes are hashed and reported; nothing is guessed.

Competition-data scraping is refused: robots.txt disallows /umbraco data
endpoints (verified 2026-11-28); only the picture endpoint is allowed.

Run:  python scripts/live_check.py
Exit code 0 = checks completed (statuses inside describe reality honestly).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import httpx

sys.path.insert(0, ".")

from botbvision.botb_client import (  # noqa: E402
    BOTB_PICTURE_URL_TEMPLATE,
    BOTB_STB_PAGE_URL,
    BotbClient,
)
from botbvision.config import Config  # noqa: E402

ROBOTS_URL = "https://www.botb.com/robots.txt"
PICTURE_ALLOW_PATH = "/umbraco/botb/spottheball/getcompetitionpicture/"


def main() -> int:
    client = BotbClient(Config.from_env())
    report = {"retrieved_at": None, "robots_compliance": None,
              "photograph_access": None, "picture_endpoint": None}

    # -- 1. robots.txt: classify what this client may touch -------------------
    try:
        resp = httpx.get(ROBOTS_URL, timeout=30, follow_redirects=True)
        robots = resp.text
        lines = robots.splitlines()
        disallows = [l.strip() for l in lines if l.strip().lower().startswith("disallow:")]
        allows = [l.strip() for l in lines if l.strip().lower().startswith("allow:")]
        report["retrieved_at"] = resp.headers.get("date")
        report["robots_compliance"] = {
            "status": "PASS" if resp.status_code == 200 else "FAIL",
            "picture_endpoint_allowed": any(PICTURE_ALLOW_PATH in a for a in allows),
            "umbraco_disallowed": any("/umbraco" in d for d in disallows),
            "policy": "picture endpoint: allowed; competition data endpoints: "
                      "refused by design",
        }
    except httpx.HTTPError as exc:
        report["robots_compliance"] = {"status": "FAIL", "detail": str(exc)[:300]}

    # -- 2. page-access classification ----------------------------------------
    st = client.probe_stb_page_access()
    report["photograph_access"] = {"mode": st.mode, "detail": st.detail}

    # -- 3. optional picture-endpoint verification ------------------------------
    image_guid = os.environ.get("BOTB_CHECK_IMAGE_GUID", "").strip()
    if image_guid:
        try:
            fetched = client.fetch_competition_picture(image_guid)
            report["picture_endpoint"] = {
                "status": "PASS",
                "url": fetched.source_url,
                "http_status": fetched.http_status,
                "content_type": fetched.mime_type,
                "size_bytes": fetched.content_length,
                "sha256": fetched.sha256,
                "retrieved_at_utc": fetched.retrieved_at_utc,
            }
        except RuntimeError as exc:
            report["picture_endpoint"] = {"status": "FAIL", "detail": str(exc)[:300]}
    else:
        report["picture_endpoint"] = {
            "status": "SKIPPED",
            "detail": "set BOTB_CHECK_IMAGE_GUID to verify a known image GUID",
        }

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
