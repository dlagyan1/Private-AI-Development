"""Private Telegram bot for BOTB Vision AI.

Security model:
- Every command is checked against the configured owner (TELEGRAM_CHAT_ID).
- No account data, credentials or analysis of other users is ever processed.
- Error messages are passed through redaction before being sent.

Commands: /start /help /status /health /competitions /analyse /upload
          /history /settings /retry  and the BOTB set:
          /botb_status /botb_login /rounds /sync /logout
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import Optional

from telegram import Update
from telegram.constants import ParseMode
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
from .database import Analysis, Database

log = logging.getLogger(__name__)


class BotbVisionBot:
    def __init__(self, config: Config, db: Database) -> None:
        self.config = config
        self.db = db
        self.botb = BotbClient(config)
        self.analysis_service = AnalysisService(config, db)
        self._app: Optional[Application] = None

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
            "Commands: /help /status /health /competitions /analyse /upload "
            "/history /settings /retry /botb_status /botb_login /rounds /sync /logout")

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        await update.effective_chat.send_message(
            "*Analysis*\n"
            "/upload - send an original competition image (or just attach a photo)\n"
            "/analyse - analyse the most recent uploaded image\n"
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

    # -- photo intake ------------------------------------------------------------
    async def handle_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        caption = update.effective_message.caption or ""
        competition_id = self.botb.parse_competition_hint(caption) or "manual"
        photo = update.effective_message.photo
        if not photo:
            return await update.effective_chat.send_message("No photo found in message.")
        tg_file = await photo[-1].get_file()

        fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        await tg_file.download_to_drive(tmp_path)
        try:
            await update.effective_chat.send_message(
                f"Original archived. Starting analysis (competition: {competition_id})...")
            analysis = self.analysis_service.run(tmp_path, competition_id=competition_id,
                                                 source="telegram")
            await self._send_analysis(update, analysis.id)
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
        if analysis.status == "failed":
            return await update.effective_chat.send_message(
                f"Analysis failed: {analysis.error_message}")
        lines = ["Spot-the-Ball candidates (top-left origin, normalised + pixels):"]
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

    async def cmd_analyse(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_owner(update):
            return await self._deny(update)
        from sqlalchemy import select
        from .database import ImageRecord
        with self.db.session() as s:
            last = s.execute(
                select(ImageRecord).order_by(ImageRecord.id.desc()).limit(1)
            ).scalar_one_or_none()
        if not last:
            return await update.effective_chat.send_message(
                "No image available. Send a photo first.")
        await update.effective_chat.send_message("Analysing the most recent image...")
        try:
            analysis = self.analysis_service.run(last.original_path,
                                                 competition_id=last.competition_fk or "manual",
                                                 source="reanalyse")
            await self._send_analysis(update, analysis.id)
        except Exception as exc:
            await update.effective_chat.send_message(f"Analysis failed: {redact_exception(exc)}")

    # -- lifecycle ---------------------------------------------------------------
    def _register(self, app: Application) -> None:
        handlers = [
            ("start", self.cmd_start), ("help", self.cmd_help),
            ("status", self.cmd_status), ("health", self.cmd_health),
            ("competitions", self.cmd_competitions), ("analyse", self.cmd_analyse),
            ("history", self.cmd_history), ("settings", self.cmd_settings),
            ("retry", self.cmd_retry),
            ("botb_status", self.cmd_botb_status), ("botb_login", self.cmd_botb_login),
            ("rounds", self.cmd_rounds), ("sync", self.cmd_sync),
            ("logout", self.cmd_logout),
        ]
        for name, handler in handlers:
            app.add_handler(CommandHandler(name, handler))
        app.add_handler(MessageHandler(filters.PHOTO, self.handle_photo))

    async def _post_init(self, app: Application) -> None:
        await app.bot.set_my_commands([
            ("start", "Check the bot is online"),
            ("help", "List all commands"),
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
