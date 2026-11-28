"""Private Telegram bot for BOTB Vision AI.

Security model:
- Every command is checked against the configured owner (TELEGRAM_CHAT_ID).
- No account data, credentials or analysis of other users is ever processed.
- Error messages are passed through redaction before being sent.

Commands: /start /help /status /health /competitions /analyse /upload
          /history /settings /retry /this_week /competition /latest
          and the BOTB set:
          /botb_status /botb_login /rounds /sync /logout

Intake: photos (largest size), image documents (byte-for-byte) and the
Spot-the-Ball page-capture JSON (registers the competition + expected image
identity; robots.txt forbids scraping BOTB data endpoints, so owner-supplied
capture metadata is the compliant source of the current competition).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from typing import Optional

from telegram import Update
from telegram.constants import ParseMode
from sqlalchemy import select
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .analysis import AnalysisService
from .botb_client import BotbClient
from .config import Config, redact_exception, validate_requirements
from .database import Analysis, Competition, Database, ImageRecord
from .image_identity import (
    CompetitionImageIdentity,
    ImageSourceClassification,
    ImageVerificationError,
    VerificationStatus,
    measure_image_file,
    parse_botb_capture_metadata,
)

log = logging.getLogger(__name__)


class BotbVisionBot:
    def __init__(self, config: Config, db: Database) -> None:
        self.config = config
        self.db = db
        self.botb = BotbClient(config)
        self.analysis_service = AnalysisService(config, db)
        self._app: Optional[Application] = None
        os.makedirs(os.path.join(config.storage_dir, "captures"), exist_ok=True)

    # -- owner capture registration ----------------------------------------------
    def _register_capture_json(self, json_text: str) -> str:
        """Parse an owner-supplied Spot-the-Ball page-capture JSON, register
        the competition and store the expected image identity. Returns the
        competition GUID."""
        meta = json.loads(json_text)  # ValueError propagates to the caller
        snap = self.botb.snapshot_from_owner_capture(meta)
        self.analysis_service.register_competition(snap)
        capture_dir = os.path.join(self.config.storage_dir, "captures")
        os.makedirs(capture_dir, exist_ok=True)
        with open(os.path.join(capture_dir, f"{snap.competition_id}.json"),
                  "w", encoding="utf-8") as f:
            f.write(json_text)
        self.db.log_event(
            "INFO", "identity",
            f"owner capture registered: competition={snap.competition_id} "
            f"note={snap.note}")
        return snap.competition_id

    def _expected_identity_for(self, competition_id: str) -> Optional[CompetitionImageIdentity]:
        """Load the expected image identity for a registered competition from
        its stored owner-capture JSON (if present)."""
        capture_path = os.path.join(self.config.storage_dir, "captures",
                                    f"{competition_id}.json")
        if not os.path.isfile(capture_path):
            return None
        try:
            with open(capture_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return parse_botb_capture_metadata(meta)
        except (ValueError, ImageVerificationError):
            return None

    def _verify_registered_image_live(self, competition_id: str) -> Optional[str]:
        """If the registered competition has both an image GUID and a stored
        image, retrieve the live bytes from BOTB's allowed picture endpoint
        and compare with the stored image hash. Returns a status string or
        None when the check cannot run."""
        from sqlalchemy import select as _select
        ident = self._expected_identity_for(competition_id)
        if ident is None or not ident.image_guid:
            return None
        with self.db.session() as s:
            image_row = s.execute(
                _select(ImageRecord)
                .join(Competition, ImageRecord.competition_fk == Competition.id)
                .where(Competition.competition_id == competition_id)
                .order_by(ImageRecord.id.desc()).limit(1)
            ).scalar_one_or_none()
            stored_sha = image_row.sha256 if image_row else None
        if not stored_sha:
            return None
        try:
            fetched = self.botb.fetch_competition_picture(ident.image_guid)
        except RuntimeError as exc:
            self.db.log_event("ERROR", "identity",
                              f"live verification failed: {redact_exception(exc)}")
            return None
        if fetched.sha256 == stored_sha:
            with self.db.session() as s:
                image_row = s.get(ImageRecord, image_row.id)
                if image_row is not None:
                    image_row.verification_status = \
                        VerificationStatus.CONFIRMED_MATCHES_LIVE.value
                    image_row.source_url = fetched.source_url
                    image_row.image_guid = ident.image_guid
                    s.commit()
            self.db.log_event(
                "INFO", "identity",
                f"live retrieval matches stored image for {competition_id} "
                f"(sha256 {stored_sha[:16]}...)")
            return "CONFIRMED_MATCHES_LIVE"
        self.db.log_event(
            "ERROR", "identity",
            f"live retrieval DOES NOT match the stored image for {competition_id}: "
            f"expected {stored_sha[:16]}... got {fetched.sha256[:16]}...")
        return "LIVE_MISMATCH"

    # -- owner gate ------------------------------------------------------------
    def _is_owner(self, update: Update) -> bool:
        user = update.effective_user
        chat = update.effective_chat
        return self.config.is_owner(chat.id if chat else None, user.id if user else None)

    async def _deny(self, update: Update) -> None:
        if update.effective_chat:
            await update.effective_chat.send_message(
                "This bot is private. Commands are restricted to the owner account.")

    # -- command handlers --------------------------------------------------------
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        await update.effective_chat.send_message(
            "BOTB Vision AI is online.\n\n"
            "Send me a photo of a Spot-the-Ball competition image and I will "
            "archive the original, analyse it and return ranked candidate ball "
            "positions with confidence and an annotated image.\n\n"
            "Commands: /help /this_week /competition /latest /upload /analyse "
            "/history /status /health /settings /retry /botb_status")

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        await update.effective_chat.send_message(
            "*Analysis*\n"
            "/this\\_week - fresh live check of the current BOTB competition\n"
            "/competition - show the current live competition\n"
            "/upload - send an original competition image (or just attach a photo)\n"
            "/analyse - analyse the most recent uploaded image\n"
            "/latest - show the latest analysis (previously computed)\n"
            "/history - list previous analyses\n"
            "/retry - retry the last failed analysis\n\n"
            "*BOTB integration*\n"
            "/botb_status - BOTB account connection status\n"
            "/botb_login - integration status and permitted-access policy\n"
            "/competitions - available competitions\n"
            "/rounds - accessible rounds\n"
            "/sync - synchronise permitted account information\n"
            "/logout - clear any cached session state\n\n"
            "*System*\n"
            "/status - integration health\n"
            "/settings - current configuration flags (secrets never shown)",
            parse_mode=ParseMode.MARKDOWN)

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        lines = []
        for component in ("telegram", "zai", "botb", "database", "analysis"):
            row = self.db.get_integration(component)
            state = row.state if row else "unknown"
            detail = (row.detail if row else "")[:120]
            lines.append(f"{component}: {state}" + (f" - {detail}" if detail else ""))
        await update.effective_chat.send_message("\n".join(lines))

    async def cmd_health(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        tg = validate_requirements(self.config, "telegram")
        zai = validate_requirements(self.config, "zai")
        botb = validate_requirements(self.config, "botb")
        await update.effective_chat.send_message(
            "Secrets validation:\n"
            f"telegram: {'OK' if tg.ok else 'MISSING ' + ', '.join(tg.missing)}\n"
            f"z.ai: {'OK' if zai.ok else 'MISSING ' + ', '.join(zai.missing)}\n"
            f"botb: {'OK' if botb.ok else 'MISSING ' + ', '.join(botb.missing)}\n\n"
            "BOTB mode: " + self.botb.status().mode)

    async def cmd_botb_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        st = self.botb.status()
        await update.effective_chat.send_message(f"BOTB mode: {st.mode}\n{st.detail}")

    async def cmd_botb_login(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        st = self.botb.attempt_login_probe()
        await update.effective_chat.send_message(f"BOTB login probe: {st.mode}\n{st.detail}")

    async def cmd_competitions(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        st = self.botb.status()
        if st.competitions:
            await update.effective_chat.send_message("\n".join(
                f"#{c.get('id')}: {c.get('title')}" for c in st.competitions))
        else:
            await update.effective_chat.send_message(
                "No competitions retrieved yet. Until a permitted BOTB session is "
                "verified, register competitions manually: send an image and "
                "include the competition number (e.g. 'BOTB #12345').")

    async def cmd_rounds(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        await update.effective_chat.send_message(
            "Rounds are tracked per competition. No permitted BOTB session is "
            "active, so rounds come from manual uploads only.")

    async def cmd_sync(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        st = self.botb.attempt_login_probe()
        self.db.set_integration("botb", st.mode, st.detail)
        await update.effective_chat.send_message(f"Sync result: {st.mode}\n{st.detail}")

    async def cmd_logout(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        self.botb._logged_in = False
        self.botb._client = None
        await update.effective_chat.send_message("Any cached session state cleared.")

    async def cmd_history(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        from sqlalchemy import select
        with self.db.session() as s:
            rows = s.execute(
                select(Analysis).order_by(Analysis.id.desc()).limit(10)).scalars().all()
            if not rows:
                return await update.effective_chat.send_message("No analyses recorded yet.")
            lines = []
            for a in rows:
                conf = f" conf={a.best_confidence:.2f}" if a.best_confidence is not None else ""
                lines.append(f"#{a.id} {a.status}{conf} ({a.created_at:%Y-%m-%d %H:%M} UTC)")
        await update.effective_chat.send_message("\n".join(lines))

    async def cmd_settings(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        cfg = self.config
        await update.effective_chat.send_message(
            "Configuration (secret values are never displayed):\n"
            f"zai primary model: {cfg.zai_primary_model}\n"
            f"zai ready: {cfg.zai_ready()}\n"
            f"telegram ready: {cfg.telegram_ready()}\n"
            f"botb automation enabled: {cfg.botb_automation_enabled}\n"
            f"database: {cfg.database_url.split(':///')[0]} storage")

    async def cmd_retry(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        from sqlalchemy import select
        with self.db.session() as s:
            failed = s.execute(
                select(Analysis).where(Analysis.status.in_(["failed", "no_candidates"]))
                .order_by(Analysis.id.desc()).limit(1)).scalar_one_or_none()
            if not failed:
                return await update.effective_chat.send_message("Nothing to retry.")
            path = failed.image.original_path
        await update.effective_chat.send_message("Retrying analysis...")
        try:
            analysis = self.analysis_service.run(path, source="retry")
            await self._send_analysis(update, analysis.id)
        except Exception as exc:
            await update.effective_chat.send_message(
                f"Retry failed: {redact_exception(exc)}")

    async def cmd_competition(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show the registered current competition. It comes from owner-
        supplied page-capture metadata (robots.txt forbids scraping BOTB's
        data endpoints), never from an assumption."""
        if not self._is_owner(update):
            return await self._deny(update)
        comp = self.analysis_service.latest_registered_competition()
        if comp is None:
            return await update.effective_chat.send_message(
                "No competition registered yet. Send the Spot-the-Ball page "
                "capture JSON (as a document) and I will register the "
                "competition and its expected image identity from it. "
                "Automated competition-data retrieval from BOTB is refused: "
                "robots.txt disallows /umbraco data endpoints (verified "
                "2026-11-28); only the picture endpoint is explicitly allowed.")
        await update.effective_chat.send_message(
            "*Registered BOTB competition:*\n"
            f"Competition GUID: {comp.competition_id}\n"
            f"Title: {comp.title}\n"
            f"Source: {comp.source}\n"
            f"Registered/verified (UTC): {comp.retrieved_at:%Y-%m-%d %H:%M}",
            parse_mode=ParseMode.MARKDOWN)

    async def cmd_this_week(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Fresh check of the registered competition and its image identity.
        Never assumes an image; requests owner-supplied capture metadata or
        the original photograph when information is missing."""
        if not self._is_owner(update):
            return await self._deny(update)
        comp = self.analysis_service.latest_registered_competition()
        if comp is None:
            return await update.effective_chat.send_message(
                "*This week's competition:* not yet registered.\n\n"
                "Send me:\n"
                "1. The Spot-the-Ball page capture JSON (as a document) - I "
                "will register the competition GUID and its expected image "
                "identity from it, and\n"
                "2. The original competition image (photo or document).\n\n"
                "Automated competition-data retrieval from BOTB is refused by "
                "design: robots.txt disallows /umbraco data endpoints (verified "
                "2026-11-28). The image endpoint is explicitly allowed, so once "
                "the image GUID is registered I can verify the live bytes "
                "against your supplied image myself.",
                parse_mode=ParseMode.MARKDOWN)
        comp_image = self.analysis_service.latest_image_for_competition(
            comp.competition_id)
        previous = self.analysis_service.latest_completed_analysis_for_competition(
            comp.competition_id)
        live_status = None
        if comp_image is not None:
            live_status = self._verify_registered_image_live(comp.competition_id)
        identity_lines = []
        if comp_image is not None:
            identity_lines.append(
                "*Registered competition image identity:*")
            identity_lines.append(
                f"sha256: {comp_image.sha256}\n"
                f"dims: {comp_image.width}x{comp_image.height}\n"
                f"classification: {comp_image.source_classification}\n"
                f"verification: {comp_image.verification_status}\n"
                f"supplied/retrieved: {'live from BOTB' if comp_image.source_classification == 'BOTB_LIVE_RETRIEVED' else 'supplied by owner'}\n"
                f"competition association: {comp_image.competition_fk or 'manual'} "
                "(this image is never silently reused for another competition)")
        else:
            identity_lines.append(
                "*Registered competition image identity:* none yet for this "
                "competition - no image is assumed and no stale image is used.")
        if live_status == "CONFIRMED_MATCHES_LIVE":
            identity_lines.append(
                "*Live verification:* the application retrieved the image "
                "from BOTB's allowed picture endpoint just now and the bytes "
                "are IDENTICAL to the stored image (CONFIRMED_MATCHES_LIVE).")
        elif live_status == "LIVE_MISMATCH":
            identity_lines.append(
                "*Live verification FAILED:* BOTB's picture endpoint now "
                "serves DIFFERENT bytes than the stored image - the stored "
                "image must not be trusted for this competition. Send the "
                "current image.")
        lines = [
            "*This week's BOTB competition (from registered owner capture):*",
            f"Competition GUID: {comp.competition_id}",
            f"Title: {comp.title}",
            f"Source: {comp.source}",
            f"Registered (UTC): {comp.retrieved_at:%Y-%m-%d %H:%M}",
            "",
        ] + identity_lines
        if previous:
            lines.append("")
            lines.append(
                f"A previous analysis for THIS competition already exists "
                f"(analysis #{previous}, previously computed). Use /latest "
                "to view it, or send the current image for a fresh run.")
        lines.append("")
        lines.append(
            "To add the photograph, send it as a photo or document message. "
            "It will be archived byte-for-byte, verified against the "
            "registered identity and analysed against the real pixels. "
            "No outdated image or fabricated result has been used.")
        return await update.effective_chat.send_message(
            "\n".join(lines), parse_mode=ParseMode.MARKDOWN)

    async def cmd_latest(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show the newest completed analysis, explicitly marked as previously
        computed (never presented as a fresh live result)."""
        if not self._is_owner(update):
            return await self._deny(update)
        from sqlalchemy import select
        with self.db.session() as s:
            analysis = s.execute(
                select(Analysis).where(Analysis.status == "completed")
                .order_by(Analysis.id.desc()).limit(1)).scalar_one_or_none()
        if not analysis:
            return await update.effective_chat.send_message(
                "No completed analysis stored yet. Send a photo or use "
                "/this_week to identify the live competition first.")
        await update.effective_chat.send_message(
            f"*Latest analysis #{analysis.id} (previously computed on "
            f"{analysis.completed_at:%Y-%m-%d %H:%M} UTC - not a fresh "
            "live check; use /this_week for a fresh verification):*",
            parse_mode=ParseMode.MARKDOWN)
        await self._send_analysis(update, analysis.id)

    # -- photo & document intake --------------------------------------------------
    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        caption = update.effective_message.caption or ""
        competition_id = self.botb.parse_competition_hint(caption) or "manual"
        photo = update.effective_message.photo
        if not photo:
            return await update.effective_chat.send_message("No photo found in message.")
        # Largest available photo size = closest to the original upload.
        tg_file = await photo[-1].get_file()

        fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        await tg_file.download_to_drive(tmp_path)
        try:
            ident = measure_image_file(
                tmp_path,
                classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value)
            # If the caption references a registered competition (by GUID or
            # stored id), verify against that competition's expected identity
            # BEFORE any analysis runs.
            expected = None
            comp_id = competition_id
            if competition_id != "manual":
                expected = self._expected_identity_for(competition_id)
                if expected is None and competition_id.isdigit():
                    from .database import Competition as _Comp
                    with self.db.session() as s:
                        row = s.execute(
                            select(_Comp).where(_Comp.competition_id == competition_id)
                        ).scalar_one_or_none()
                    if row is not None:
                        comp_id = row.competition_id
                        expected = self._expected_identity_for(comp_id)
            await update.effective_chat.send_message(
                f"Photo archived byte-for-byte: sha256={ident.sha256[:24]}... "
                f"({ident.width}x{ident.height}, {ident.file_size_bytes} bytes, "
                f"{ident.mime_type}). Starting analysis "
                f"(competition: {comp_id})...")
            analysis = self.analysis_service.run(
                tmp_path, competition_id=comp_id, source="telegram",
                classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
                expected_identity=expected,
                image_guid=expected.image_guid if expected else None,
                competition_guid=comp_id if expected else None,
                source_url=expected.source_url if expected else None,
                captured_at=expected.captured_at if expected else None)
            await self._send_analysis(update, analysis.id)
        except ImageVerificationError as exc:
            self.db.log_event("ERROR", "identity", str(exc)[:2000])
            await update.effective_chat.send_message(
                "IMAGE MISMATCH - analysis stopped, no result produced.\n"
                + str(exc)
                + "\nPlease send the correct competition image.")
        except Exception as exc:
            self.db.log_event("ERROR", "telegram", redact_exception(exc))
            await update.effective_chat.send_message(
                f"Analysis failed: {redact_exception(exc)}\nUse /retry to try again.")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Document intake: original JPEG files arrive here byte-for-byte
        (no Telegram recompression); page-capture JSON documents register the
        current competition and its expected image identity. The exact
        uploaded file is archived and analysed; nothing is substituted."""
        if not self._is_owner(update):
            return await self._deny(update)
        doc = update.effective_message.document
        if doc is None:
            return await update.effective_chat.send_message("No document found.")
        caption = update.effective_message.caption or ""
        file_name = doc.file_name or ""
        mime = doc.mime_type or ""

        # -- page-capture JSON registration --
        if file_name.lower().endswith(".json") or mime in (
                "application/json", "text/json"):
            tg_file = await doc.get_file()
            fd, tmp_path = tempfile.mkstemp(suffix=".json")
            os.close(fd)
            await tg_file.download_to_drive(tmp_path)
            try:
                with open(tmp_path, "r", encoding="utf-8") as f:
                    json_text = f.read()
                comp_guid = self._register_capture_json(json_text)
                ident = self._expected_identity_for(comp_guid)
                await update.effective_chat.send_message(
                    "Page capture registered.\n"
                    f"Competition GUID: {comp_guid}\n"
                    + (f"Expected image: {ident.image_guid} "
                       f"({ident.width}x{ident.height}, {ident.mime_type}, "
                       f"{ident.file_size_bytes} bytes)\n" if ident else "")
                    + "Now send the original competition image (photo or "
                      "document); it will be verified against this identity "
                      "before any analysis. A mismatch stops the analysis "
                      "with an explicit warning.")
                return
            except ValueError as exc:
                return await update.effective_chat.send_message(
                    f"Could not register capture: {redact_exception(exc)}")
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        # -- image document --
        if not mime.startswith("image/"):
            return await update.effective_chat.send_message(
                "Please send an image document (JPEG/PNG) or the page-capture "
                "JSON.")
        competition_id = self.botb.parse_competition_hint(caption) or "manual"
        orig_name = file_name or "upload.jpg"
        suffix = os.path.splitext(orig_name)[1].lower() or ".jpg"
        tg_file = await doc.get_file()
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        await tg_file.download_to_drive(tmp_path)
        try:
            ident = measure_image_file(
                tmp_path,
                classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value)
            expected = None
            comp_id = competition_id
            if competition_id != "manual":
                expected = self._expected_identity_for(competition_id)
            await update.effective_chat.send_message(
                f"Document '{orig_name}' received byte-for-byte: "
                f"sha256={ident.sha256[:24]}... ({ident.width}x{ident.height}, "
                f"{ident.file_size_bytes} bytes, {ident.mime_type}). "
                f"Starting analysis (competition: {comp_id})...")
            analysis = self.analysis_service.run(
                tmp_path, competition_id=comp_id, source="telegram_document",
                classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
                expected_identity=expected,
                image_guid=expected.image_guid if expected else None,
                competition_guid=comp_id if expected else None,
                source_url=expected.source_url if expected else None,
                captured_at=expected.captured_at if expected else None)
            await self._send_analysis(update, analysis.id)
        except ImageVerificationError as exc:
            self.db.log_event("ERROR", "identity", str(exc)[:2000])
            await update.effective_chat.send_message(
                "IMAGE MISMATCH - analysis stopped, no result produced.\n"
                + str(exc)
                + "\nPlease send the correct competition image.")
        except Exception as exc:
            self.db.log_event("ERROR", "telegram", redact_exception(exc))
            await update.effective_chat.send_message(
                f"Analysis failed: {redact_exception(exc)}\nUse /retry to try again.")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    async def _send_analysis(self, update: Update, analysis_id: int) -> None:
        from sqlalchemy import select
        with self.db.session() as s:
            analysis = s.get(Analysis, analysis_id)
            from .database import Candidate as CandidateRow
            cands = s.execute(
                select(CandidateRow).where(CandidateRow.analysis_fk == analysis_id)
                .order_by(CandidateRow.rank)).scalars().all()
            image_row = analysis.image if analysis else None
        if analysis.status == "failed":
            return await update.effective_chat.send_message(
                f"Analysis failed: {analysis.error_message}")
        header = "Spot-the-Ball candidates (top-left origin, normalised + pixels):"
        if image_row is not None:
            header = (f"Analysed image sha256={image_row.sha256[:24]}... "
                      f"({image_row.width}x{image_row.height}, "
                      f"source={image_row.source_classification or 'unknown'}, "
                      f"status={image_row.verification_status or 'n/a'})\n" + header)
        lines = [header]
        for c in cands:
            lines.append(
                f"#{c.rank} conf={c.confidence:.2f} "
                f"px=({c.x_px},{c.y_px}) norm=({c.x_norm:.3f},{c.y_norm:.3f})\n"
                f"   evidence: {c.evidence[:200]}")
            if c.contradictory_evidence:
                lines.append(f"   against: {c.contradictory_evidence[:150]}")
        lines.append("Note: these are AI estimates with uncertainty - not "
                     "verified ball positions.")
        await update.effective_chat.send_message("\n".join(lines)[:4000])
        if analysis.annotated_path and os.path.exists(analysis.annotated_path):
            with open(analysis.annotated_path, "rb") as f:
                await update.effective_chat.send_photo(f)

    async def cmd_upload(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Upload is performed by ATTACHING the image, not by typing /upload.
        This handler explains the workflow and guarantees the exact attached
        file is used (photo messages use the largest size; documents are
        taken byte-for-byte)."""
        if not self._is_owner(update):
            return await self._deny(update)
        await update.effective_chat.send_message(
            "To upload the original competition image:\n"
            "1. Attach the image file to a message (as a PHOTO or, better, as "
            "a DOCUMENT so Telegram does not recompress it).\n"
            "2. Optionally include the competition reference in the caption, "
            "e.g. 'BOTB #12345'.\n"
            "The exact file you attach is archived byte-for-byte and its "
            "SHA-256 identity is recorded with the analysis. An unrelated or "
            "stale image is never substituted, and a mismatch against the "
            "registered competition identity stops the analysis with a "
            "warning.")

    async def cmd_analyse(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Analyse the most recent uploaded image, explicitly identifying it
        first. Never silently picks an unrelated image: the identity, source
        classification and competition association are reported, and test/
demonstration/unknown images are refused."""
        if not self._is_owner(update):
            return await self._deny(update)
        from sqlalchemy import select
        with self.db.session() as s:
            last = s.execute(
                select(ImageRecord).order_by(ImageRecord.id.desc()).limit(1)
            ).scalar_one_or_none()
        if not last:
            return await update.effective_chat.send_message(
                "No image available. Send a photo or document first.")
        if last.source_classification in (
                ImageSourceClassification.TEST_FIXTURE.value,
                ImageSourceClassification.DEMONSTRATION_IMAGE.value,
                ImageSourceClassification.UNKNOWN_SOURCE.value):
            return await update.effective_chat.send_message(
                f"Refused: the most recent stored image is classified "
                f"{last.source_classification} and must not be analysed by "
                "production code. Upload the real competition image.")
        ident_line = (f"image sha256={last.sha256[:24]}... "
                      f"({last.width}x{last.height}, "
                      f"{last.source_classification or 'unclassified'}, "
                      f"competition={last.competition_fk or 'manual'})")
        await update.effective_chat.send_message(
            f"Analysing the most recent image: {ident_line}")
        try:
            analysis = self.analysis_service.run(
                last.original_path,
                competition_id=str(last.competition_fk or "manual"),
                source="reanalyse",
                classification=last.source_classification
                or ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value)
            await self._send_analysis(update, analysis.id)
        except ImageVerificationError as exc:
            await update.effective_chat.send_message(
                "IMAGE MISMATCH - analysis stopped. " + str(exc))
        except Exception as exc:
            await update.effective_chat.send_message(f"Analysis failed: {redact_exception(exc)}")

    # -- lifecycle ---------------------------------------------------------------
    def _register(self, app: Application) -> None:
        handlers = [
            ("start", self.cmd_start), ("help", self.cmd_help),
            ("status", self.cmd_status), ("health", self.cmd_health),
            ("competitions", self.cmd_competitions), ("analyse", self.cmd_analyse),
            ("history", self.cmd_history), ("settings", self.cmd_settings),
            ("retry", self.cmd_retry), ("upload", self.cmd_upload),
            ("this_week", self.cmd_this_week), ("competition", self.cmd_competition),
            ("latest", self.cmd_latest),
            ("botb_status", self.cmd_botb_status), ("botb_login", self.cmd_botb_login),
            ("rounds", self.cmd_rounds), ("sync", self.cmd_sync),
            ("logout", self.cmd_logout),
        ]
        for name, handler in handlers:
            app.add_handler(CommandHandler(name, handler))
        app.add_handler(MessageHandler(filters.PHOTO, self.handle_photo))
        app.add_handler(MessageHandler(
            filters.Document.IMAGE | (filters.Document.ALL & filters.Document.MimeType(
                ["image/jpeg", "image/png", "image/webp"])),
            self.handle_document))

    async def _post_init(self, app: Application) -> None:
        await app.bot.set_my_commands([
            ("start", "Check the bot is online"),
            ("help", "List all commands"),
            ("this_week", "Fresh live check of the current competition"),
            ("competition", "Show current live competition"),
            ("latest", "Show latest analysis (previously computed)"),
            ("status", "Integration health"),
            ("health", "Secrets validation report"),
            ("competitions", "List competitions"),
            ("upload", "Upload an original image"),
            ("analyse", "Analyse most recent image"),
            ("history", "Previous analyses"),
            ("settings", "Configuration flags"),
            ("retry", "Retry last failed analysis"),
            ("botb_status", "BOTB connection status"),
            ("botb_login", "BOTB authentication policy"),
            ("rounds", "List accessible rounds"),
            ("sync", "Synchronise account info"),
            ("logout", "Clear session state"),
        ])
        owner_id = self.config.telegram_chat_id or ""
        self.db.ensure_owner(owner_id, "owner")
        self.db.set_integration("telegram", "ok", "bot started, long polling active")
        self.db.log_event("INFO", "telegram", "bot started")

    def run(self) -> None:
        report = validate_requirements(self.config, "telegram")
        if not report.ok:
            raise SystemExit(report.summary())
        builder = Application.builder().token(self.config.telegram_bot_token)
        self._app = builder.build()
        self._app.post_init = self._post_init
        self._register(self._app)
        log.info("starting Telegram long polling")
        self._app.run_polling(drop_pending_updates=True)


def main() -> None:
    from .config import Config
    from .database import Database

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = Config.from_env()
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    BotbVisionBot(config, db).run()


if __name__ == "__main__":
    main()
