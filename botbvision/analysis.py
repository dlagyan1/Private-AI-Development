"""Analysis orchestrator: archive -> verify identity -> analyse -> annotate ->
persist. A wrong image can never reach the AI stages."""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from typing import Optional

import cv2
from sqlalchemy import select

from .annotator import annotate
from .config import Config
from .cv_engine import AnalysisEngine, Candidate
from .database import Analysis, Candidate as CandidateRow, Competition, Database, ImageRecord
from .image_identity import (
    CompetitionImageIdentity,
    ImageSourceClassification,
    ImageVerificationError,
    VerificationStatus,
    measure_image_file,
    verify_image_matches,
)
from .image_pipeline import ImagePipeline
from .providers.zai_vlm import ZaiVisionProvider

log = logging.getLogger(__name__)

ENGINE_VERSION = "cv-engine-0.1.1"


def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


class AnalysisService:
    def __init__(self, config: Config, db: Database) -> None:
        self.config = config
        self.db = db
        self.pipeline = ImagePipeline(config.storage_dir)
        zai = ZaiVisionProvider(config) if config.zai_ready() else None
        self.engine = AnalysisEngine(zai_provider=zai)

    # -- live competition bookkeeping -------------------------------------------
    def register_competition(self, snapshot) -> str:
        """Upsert a live-identified competition (from BOTB's public API) and
        stamp the retrieval time. Accepts any object with the CompetitionSnapshot
        attributes; returns the competition_id string."""
        now = _utcnow()
        with self.db.session() as s:
            row = s.execute(
                select(Competition).where(
                    Competition.competition_id == snapshot.competition_id)
            ).scalar_one_or_none()
            if row is None:
                row = Competition(
                    competition_id=snapshot.competition_id,
                    title=snapshot.title,
                    source="live_public_api",
                    status="open",
                    retrieved_at=now,
                )
                s.add(row)
            else:
                row.title = snapshot.title
                row.source = "live_public_api"
                row.status = "open"
                row.retrieved_at = now
            s.commit()
        self.db.log_event(
            "INFO", "botb",
            f"live competition identified: #{snapshot.competition_id} "
            f"({snapshot.title}) closes {snapshot.end_time_utc}")
        return snapshot.competition_id

    def register_expected_identity(self, identity: CompetitionImageIdentity) -> None:
        """Record an expected image identity for a competition (from owner-
        supplied BOTB page capture metadata). Used by /this_week and the
        verification gate so analyses must match this identity."""
        self.db.log_event(
            "INFO", "identity",
            f"expected image identity registered: competition={identity.competition_guid} "
            f"image_guid={identity.image_guid} sha256={identity.sha256 or '(hash pending)'}")

    def latest_completed_analysis_for_competition(self, competition_id: str) -> Optional[int]:
        """Return the id of the newest completed analysis bound to a live
        competition, enabling honest reuse: repeated requests for the same
        competition + identical image are answered with the previous result,
        explicitly marked as previously computed."""
        with self.db.session() as s:
            row = s.execute(
                select(Analysis)
                .join(ImageRecord, Analysis.image_fk == ImageRecord.id)
                .join(Competition, ImageRecord.competition_fk == Competition.id)
                .where(Competition.competition_id == competition_id,
                       Analysis.status == "completed")
                .order_by(Analysis.id.desc()).limit(1)
            ).scalar_one_or_none()
            return row.id if row else None

    def latest_image_for_competition(self, competition_id: str) -> Optional[ImageRecord]:
        """Newest stored image bound to a competition - used instead of a
        global 'most recent image' lookup, which is how the wrong ZIP image
        was previously selected silently."""
        with self.db.session() as s:
            return s.execute(
                select(ImageRecord)
                .join(Competition, ImageRecord.competition_fk == Competition.id)
                .where(Competition.competition_id == competition_id)
                .order_by(ImageRecord.id.desc()).limit(1)
            ).scalar_one_or_none()

    # -- verification gate -------------------------------------------------------
    def _verify_or_raise(self, image_path: str,
                         expected: Optional[CompetitionImageIdentity]) -> None:
        if expected is None:
            return
        result = verify_image_matches(image_path, expected)
        if not result.ok:
            self.db.log_event(
                "ERROR", "identity",
                f"image verification failed: expected {expected.sha256[:16]} got "
                f"{result.actual.sha256[:16]}; analysis blocked")
            raise ImageVerificationError(result.explain(),
                                         expected_sha256=expected.sha256,
                                         actual_sha256=result.actual.sha256)

    # -- main pipeline -------------------------------------------------------------
    def run(self, image_path: str, competition_id: str = "manual",
            source: str = "upload",
            classification: str = ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
            expected_identity: Optional[CompetitionImageIdentity] = None,
            image_guid: Optional[str] = None,
            competition_guid: Optional[str] = None,
            source_url: Optional[str] = None,
            captured_at: Optional[str] = None) -> Analysis:
        """Full pipeline for one image. Returns the persisted Analysis row.

        - The file is archived byte-for-byte BEFORE anything else.
        - If `expected_identity` is given, the image must match it exactly or
          ImageVerificationError is raised BEFORE any analysis runs.
        - `classification` records where the image came from. BOTB_LIVE_RETRIEVED
          may only be set by the live-retrieval code path which performed and
          verified its own retrieval.
        """
        if classification == ImageSourceClassification.BOTB_LIVE_RETRIEVED.value \
                and not source_url:
            raise ImageVerificationError(
                "BOTB_LIVE_RETRIEVED classification requires real retrieval "
                "metadata (source_url); refusing to label an image as live-retrieved "
                "without verified self-retrieval.")

        try:
            archived, meta = self.pipeline.archive(image_path, competition_id)
        except Exception as exc:
            self.db.log_event("ERROR", "analysis", f"archive failed: {exc}"[:2000])
            self.db.set_integration("analysis", "error", str(exc)[:500])
            raise

        # Identity of the EXACT archived bytes.
        ident = measure_image_file(
            archived, classification=classification,
            competition_guid=competition_guid, image_guid=image_guid,
            source_url=source_url, captured_at=captured_at)

        # Verification gate: BEFORE creating any analysis row or running CV/AI.
        self._verify_or_raise(archived, expected_identity)
        if expected_identity is not None:
            verification = VerificationStatus.VERIFIED_EXACT_MATCH.value
        elif classification == ImageSourceClassification.BOTB_LIVE_RETRIEVED.value:
            verification = VerificationStatus.VERIFIED_EXACT_MATCH.value
        else:
            verification = VerificationStatus.NOT_VERIFIED.value

        with self.db.session() as s:
            comp_row = None
            if competition_id != "manual":
                comp_row = s.execute(
                    Competition.__table__.select().where(
                        Competition.competition_id == competition_id)
                ).first()
            image_row = ImageRecord(
                competition_fk=comp_row.id if comp_row else None,
                sha256=meta.sha256,
                original_path=archived,
                width=meta.width,
                height=meta.height,
                file_format=meta.file_format,
                file_size_bytes=meta.file_size_bytes,
                is_full_resolution=meta.is_full_resolution,
                source=source,
                phash=ident.phash,
                source_classification=classification,
                verification_status=verification,
                competition_guid=competition_guid,
                image_guid=image_guid,
                source_url=source_url,
                capture_timestamp=captured_at,
                mime_type=ident.mime_type,
            )
            s.add(image_row)
            s.flush()  # assign image_row.id before creating the analysis row
            analysis = Analysis(image_fk=image_row.id, status="running",
                                engine_version=ENGINE_VERSION,
                                input_sha256=meta.sha256)
            s.add(analysis)
            s.commit()

        try:
            img_bgr = cv2.imread(archived)
            if img_bgr is None:
                raise ValueError(f"unreadable image: {archived}")
            candidates, engine_meta = self.engine.analyse_bgr(img_bgr)

            annotated = None
            if candidates:
                annotated_path = os.path.join(
                    self.config.storage_dir, "annotated",
                    f"{meta.sha256[:16]}_annotated.jpg")
                annotate(archived, candidates, annotated_path)
                annotated = annotated_path

            models_used = json.dumps({
                "engine": engine_meta["engine_version"],
                "vlm": engine_meta.get("vlm_model"),
                "local": ["opencv-saliency", "opencv-houghcircles", "opencv-haarcascade"],
                "input_sha256": meta.sha256,
                "input_dimensions": [meta.width, meta.height],
            })
            best_conf = candidates[0].confidence if candidates else None

            with self.db.session() as s:
                # Re-fetch the row in THIS session: the original instance is
                # attached to the earlier session, so mutating it here would
                # never be flushed (this bug previously left analyses stuck
                # in 'running' in the database).
                row = s.get(Analysis, analysis.id)
                row.status = "completed" if candidates else "no_candidates"
                row.models_used = models_used
                row.best_confidence = best_conf
                row.annotated_path = annotated
                row.input_sha256 = meta.sha256
                row.completed_at = _dt.datetime.now(_dt.timezone.utc)
                for rank, cand in enumerate(candidates, start=1):
                    s.add(CandidateRow(
                        analysis_fk=row.id, rank=rank,
                        x_px=cand.x_px, y_px=cand.y_px,
                        x_norm=cand.x_norm, y_norm=cand.y_norm,
                        confidence=cand.confidence,
                        evidence=cand.evidence,
                        contradictory_evidence=cand.contradictory_evidence,
                        methods=json.dumps(cand.methods),
                    ))
                s.commit()
                self.db.set_integration(
                    "analysis", "ok",
                    f"last run: {len(candidates)} candidates, engine {engine_meta['engine_version']}")
                analysis = row
                return analysis
        except Exception as exc:
            with self.db.session() as s:
                row = s.get(Analysis, analysis.id)
                row.status = "failed"
                row.error_message = str(exc)[:2000]
                s.commit()
                analysis = row
            self.db.set_integration("analysis", "error", str(exc)[:500])
            raise
