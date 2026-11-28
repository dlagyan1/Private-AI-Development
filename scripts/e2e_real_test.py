"""End-to-end integration test: real football photograph through the full
pipeline, plus a REAL Z.ai vision API call (via the sandbox's z-ai CLI, which
uses live service credentials) parsed through the production provider parser.

Outputs an honest JSON evidence report plus the annotated image.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, ".")

from botbvision.analysis import AnalysisService  # noqa: E402
from botbvision.config import Config  # noqa: E402
from botbvision.cv_engine import FusionStage  # noqa: E402
from botbvision.database import Database  # noqa: E402
from botbvision.providers.zai_vlm import (  # noqa: E402
    ANALYSIS_PROMPT,
    VLMCandidate,
    _extract_json,
)

IMAGE = "/tmp/fb_bcae40eb8c8f.jpeg"       # DEMONSTRATION image: Pexels stock
                                          # photo (6000x3376), NEVER a BOTB
                                          # competition image
VLM_IMAGE = "/tmp/fb_1600.jpg"            # downsized copy for the live vision call


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="botb_e2e_")
    work_image = f"{tmp}/input.jpg"
    shutil.copy(IMAGE, work_image)

    report: dict = {"image_source": "Pexels via ZAI image-search OSS (real photograph, "
                                      "ball out of frame after a kick - STB-style)",
                    "image_kind": "DEMONSTRATION_IMAGE - NOT a BOTB competition "
                                  "image; results are pipeline evidence only and "
                                  "must never be associated with any BOTB "
                                  "competition or presented as a competition "
                                  "analysis."}

    # -- 1. full local pipeline (archive -> CV -> fusion -> annotate -> persist)
    db = Database(f"sqlite:///{tmp}/e2e.sqlite3", f"{tmp}/storage")
    db.migrate()
    svc = AnalysisService(Config(), db)
    analysis = svc.run(work_image, competition_id="demo", source="e2e_test",
                       classification="DEMONSTRATION_IMAGE")
    report["pipeline"] = {
        "status": analysis.status,
        "engine_version": analysis.engine_version,
        "best_confidence": analysis.best_confidence,
        "annotated_path": analysis.annotated_path,
    }

    # -- 2. REAL Z.ai vision call via the sandbox CLI (live service)
    vlm_raw_path = f"{tmp}/vlm_raw.json"
    proc = subprocess.run(
        ["z-ai", "vision", "-p", ANALYSIS_PROMPT, "-i", VLM_IMAGE, "-o", vlm_raw_path],
        capture_output=True, text=True, timeout=300,
    )
    report["zai_call"] = {"returncode": proc.returncode}
    if proc.returncode != 0:
        report["zai_call"]["stderr_tail"] = proc.stderr[-500:]
        print(json.dumps(report, indent=2))
        return 1

    with open(vlm_raw_path) as f:
        vlm_out = json.load(f)
    # The CLI wraps the API response; find the message content.
    content = ""
    if isinstance(vlm_out, dict):
        choices = vlm_out.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
        else:
            content = vlm_out.get("content") or vlm_out.get("response") or ""
    report["zai_call"]["model"] = (vlm_out.get("model") if isinstance(vlm_out, dict) else None) or "sandbox vision model"
    report["zai_call"]["usage"] = vlm_out.get("usage") if isinstance(vlm_out, dict) else None

    parsed = _extract_json(content or "")
    vlm_candidates: list[VLMCandidate] = []
    if parsed and isinstance(parsed.get("candidates"), list):
        for item in parsed["candidates"]:
            try:
                x = float(item["x_norm"]); y = float(item["y_norm"])
                c = float(item.get("confidence", 0.5))
            except (KeyError, TypeError, ValueError):
                continue
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            vlm_candidates.append(VLMCandidate(
                x_norm=min(max(x, 0.0), 1.0), y_norm=min(max(y, 0.0), 1.0),
                confidence=min(max(c, 0.0), 1.0),
                evidence=str(item.get("evidence", ""))[:1000],
                contradictory_evidence=str(item.get("contradictory_evidence", ""))[:1000],
                model="z-ai sandbox vision",
            ))
    report["zai_call"]["raw_text_head"] = (content or "")[:400]
    report["zai_call"]["parsed_candidates"] = [
        {"x_norm": c.x_norm, "y_norm": c.y_norm, "confidence": c.confidence,
         "evidence": c.evidence[:200]} for c in vlm_candidates]
    report["zai_call"]["reasoning_summary"] = (parsed or {}).get("reasoning_summary", "")
    report["zai_call"]["status"] = "PASS" if vlm_candidates else "PARSE_EMPTY"

    # -- 3. fuse local + real VLM candidates through the production fusion stage
    if vlm_candidates:
        import cv2
        from sqlalchemy import select
        from botbvision.database import ImageRecord
        with db.session() as s:
            stored_path = s.execute(
                select(ImageRecord.original_path).order_by(ImageRecord.id.desc()).limit(1)
            ).scalar_one()
        img_bgr = cv2.imread(stored_path)
        h, w = img_bgr.shape[:2]
        local_cands, _meta = svc.engine.local.analyse(img_bgr)
        fused = FusionStage.fuse(local_cands, vlm_candidates, width=w, height=h)
        report["fusion"] = [
            {"rank": i + 1, "x_px": c.x_px, "y_px": c.y_px,
             "x_norm": round(c.x_norm, 3), "y_norm": round(c.y_norm, 3),
             "confidence": round(c.confidence, 3), "methods": c.methods}
            for i, c in enumerate(fused[:5])
        ]

    with open("/home/z/my-project/download/e2e_evidence.json", "w") as f:
        json.dump(report, f, indent=2)
    if report["pipeline"].get("annotated_path"):
        shutil.copy(report["pipeline"]["annotated_path"],
                    "/home/z/my-project/download/e2e_annotated.jpg")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
