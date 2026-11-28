"""Mobile-friendly web interface (FastAPI).

Designed for iPhone-sized screens: responsive single-column layout, large
touch targets, simple image upload. Owner access is protected by a token
(WEB_ACCESS_TOKEN env var); when unset the interface runs in read-only
status mode only.
"""

from __future__ import annotations

import logging
import os
import secrets
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import text

from .analysis import AnalysisService
from .botb_client import BotbClient
from .config import Config
from .database import Analysis, Candidate as CandidateRow, Database
from .image_identity import ImageVerificationError

log = logging.getLogger(__name__)

app = FastAPI(title="BOTB Vision AI", docs_url=None, redoc_url=None)

PAGE_STYLE = """
<style>
  body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif;
         background: #10151b; color: #e8edf2; margin: 0; }
  main { max-width: 480px; margin: 0 auto; padding: 16px; }
  h1 { font-size: 1.3rem; } h2 { font-size: 1.05rem; color: #9fb3c8; }
  .card { background: #1a222c; border-radius: 14px; padding: 14px; margin: 12px 0; }
  .ok { color: #6fdd8b; } .bad { color: #ff7a7a; } .warn { color: #ffcf70; }
  button, input[type=file], select { width: 100%; padding: 14px; font-size: 1rem;
         border-radius: 10px; border: 1px solid #2c3742; background: #223041;
         color: #e8edf2; margin: 6px 0; }
  button { background: #2f6fed; border: none; font-weight: 600; }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  td, th { padding: 6px; text-align: left; border-bottom: 1px solid #2c3742; }
  img { max-width: 100%; border-radius: 10px; }
</style>
"""


def _render(title: str, body: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'>" \
           f"<meta name='viewport' content='width=device-width, initial-scale=1'>" \
           f"<title>{title}</title>{PAGE_STYLE}</head><body><main>{body}</main></body></html>"


def _check_owner(request: Request, config: Config) -> None:
    """When WEB_ACCESS_TOKEN is configured, require it; otherwise read-only."""
    expected = os.environ.get("WEB_ACCESS_TOKEN")
    if not expected:
        return
    token = request.query_params.get("token") or request.headers.get("X-Access-Token")
    if not token or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="unauthorised")


@app.get("/health")
def health() -> "JSONResponse":
    """Liveness + storage probe for container orchestrators and uptime checks.

    Deliberately unauthenticated and secret-free: it reports only whether the
    process is up and the database is readable. Used by the Docker/systemd
    health checks (see deploy/ and docker-compose.yml).
    """
    from fastapi.responses import JSONResponse
    try:
        config = Config.from_env()
        with Database(config.database_url, config.storage_dir).session() as s:
            s.execute(text("SELECT 1"))
        return JSONResponse({"status": "healthy", "database": "ok"})
    except Exception:  # noqa: BLE001 - health must never leak details
        return JSONResponse({"status": "degraded", "database": "error"},
                            status_code=503)


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    config = Config.from_env()
    botb = BotbClient(config).status()
    zai_state = "ready" if config.zai_ready() else "not configured"
    tg_state = "ready" if config.telegram_ready() else "not configured"
    body = f"""
    <h1>BOTB Vision AI</h1>
    <div class='card'>
      <h2>Integrations</h2>
      <p>Telegram: <span class='{'ok' if config.telegram_ready() else 'warn'}'>{tg_state}</span><br>
         Z.ai: <span class='{'ok' if config.zai_ready() else 'warn'}'>{zai_state}</span><br>
         BOTB: <span class='warn'>{botb.mode}</span></p>
      <p>{botb.detail}</p>
    </div>
    <div class='card'>
      <h2>Upload original image</h2>
      <form action='/upload' method='post' enctype='multipart/form-data'>
        <input type='file' name='image' accept='image/*'>
        <input type='text' name='competition' placeholder='Competition ID (optional)'>
        <button type='submit'>Analyse image</button>
      </form>
    </div>
    <div class='card'><a style='color:#7fb2ff' href='/history'>Analysis history</a></div>
    """
    return HTMLResponse(_render("BOTB Vision AI", body))


@app.post("/upload")
async def upload(request: Request, image: UploadFile = File(...),
                 competition: str = Form("")) -> RedirectResponse:
    config = Config.from_env()
    _check_owner(request, config)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)

    suffix = os.path.splitext(image.filename or "")[1] or ".jpg"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(await image.read())
    try:
        analysis = service.run(
            tmp_path, competition_id=competition or "manual", source="web",
            classification="USER_SUPPLIED_ORIGINAL")
        return RedirectResponse(f"/analysis/{analysis.id}", status_code=303)
    except ImageVerificationError as exc:
        raise HTTPException(status_code=409, detail=f"image identity mismatch: {exc}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.get("/analysis/{analysis_id}", response_class=HTMLResponse)
def analysis_detail(request: Request, analysis_id: int) -> HTMLResponse:
    config = Config.from_env()
    _check_owner(request, config)
    db = Database(config.database_url, config.storage_dir)
    from sqlalchemy import select
    with db.session() as s:
        analysis = s.get(Analysis, analysis_id)
        if not analysis:
            raise HTTPException(status_code=404, detail="not found")
        cands = s.execute(
            select(CandidateRow).where(CandidateRow.analysis_fk == analysis_id)
            .order_by(CandidateRow.rank)).scalars().all()
    rows = "".join(
        f"<tr><td>#{c.rank}</td><td>({c.x_px}, {c.y_px}) px</td>"
        f"<td>{c.x_norm:.3f}, {c.y_norm:.3f}</td><td>{c.confidence:.2f}</td></tr>"
        for c in cands)
    img_html = ""
    if analysis.annotated_path and os.path.exists(analysis.annotated_path):
        img_html = f"<img src='/image/{analysis_id}' alt='annotated result'>"
    body = f"""
    <h1>Analysis #{analysis.id}</h1>
    <div class='card'>
      <p>Status: <span class='{'ok' if analysis.status == 'completed' else 'warn'}'>{analysis.status}</span></p>
      {img_html}
      <table><tr><th>Rank</th><th>Pixel</th><th>Normalised</th><th>Confidence</th></tr>{rows}</table>
      <p><small>AI estimates with uncertainty - not verified ball positions.</small></p>
    </div>
    """
    return HTMLResponse(_render(f"Analysis #{analysis.id}", body))


@app.get("/image/{analysis_id}")
def analysis_image(request: Request, analysis_id: int) -> "FileResponse":
    from fastapi.responses import FileResponse
    config = Config.from_env()
    _check_owner(request, config)
    db = Database(config.database_url, config.storage_dir)
    with db.session() as s:
        analysis = s.get(Analysis, analysis_id)
        if not analysis or not analysis.annotated_path \
                or not os.path.exists(analysis.annotated_path):
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(analysis.annotated_path)


@app.get("/history", response_class=HTMLResponse)
def history(request: Request) -> HTMLResponse:
    config = Config.from_env()
    _check_owner(request, config)
    db = Database(config.database_url, config.storage_dir)
    from sqlalchemy import select
    with db.session() as s:
        rows = s.execute(select(Analysis).order_by(Analysis.id.desc()).limit(30)).scalars().all()
    items = "".join(
        f"<tr><td><a style='color:#7fb2ff' href='/analysis/{a.id}'>#{a.id}</a></td>"
        f"<td>{a.status}</td><td>{a.best_confidence if a.best_confidence is not None else '-'}</td></tr>"
        for a in rows)
    body = f"<h1>History</h1><div class='card'><table>" \
           f"<tr><th>ID</th><th>Status</th><th>Conf</th></tr>{items}</table></div>"
    return HTMLResponse(_render("History", body))


def main() -> None:  # pragma: no cover - manual entry point
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    config = Config.from_env()
    Database(config.database_url, config.storage_dir).migrate()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("WEB_PORT", "8000")))


if __name__ == "__main__":  # pragma: no cover
    main()
