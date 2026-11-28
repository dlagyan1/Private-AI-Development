"""Analysis orchestrator: archive -> measure -> analyse -> annotate -> persist."""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import cv2

from .annotator import annotate
from .config import Config
from .cv_engine import AnalysisEngine, Candidate
from .database import Analysis, Candidate as CandidateRow, Database, ImageRecord
from .image_pipeline import ImagePipeline
from .providers.zai_vlm import ZaiVisionProvider

log = logging.getLogger(__name__)


class AnalysisService:
    def __init__(self, config: Config, db: Database) -> None:
        self.config = config
        self.db = db
        self.pipeline = ImagePipeline(config.storage_dir)
        zai = ZaiVisionProvider(config) if config.zai_ready() else None
        self.engine = AnalysisEngine(zai_provider=zai)

    def run(self, image_path: str, competition_id: str = "manual",
            source: str = "upload") -> Analysis:
        """Full pipeline for one image. Returns the persisted Analysis row."""
        try:
            archived, meta = self.pipeline.archive(image_path, competition_id)
        except Exception as exc:
            # Archive failures happen before any Analysis row can exist; the
            # failure is still recorded in logs and integration status.
            self.db.log_event("ERROR", "analysis", f"archive failed: {exc}"[:2000])
            self.db.set_integration("analysis", "error", str(exc)[:500])
            raise

        with self.db.session() as s:
            comp_row = None
            if competition_id != "manual":
                from .database import Competition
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
            )
            s.add(image_row)
            s.flush()  # assign image_row.id before creating the analysis row
            analysis = Analysis(image_fk=image_row.id, status="running",
                                engine_version="cv-engine-0.1.0")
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
            })
            best_conf = candidates[0].confidence if candidates else None

            with self.db.session() as s:
                analysis.status = "completed" if candidates else "no_candidates"
                analysis.models_used = models_used
                analysis.best_confidence = best_conf
                analysis.annotated_path = annotated
                import datetime as _dt
                analysis.completed_at = _dt.datetime.now(_dt.timezone.utc)
                for rank, cand in enumerate(candidates, start=1):
                    s.add(CandidateRow(
                        analysis_fk=analysis.id, rank=rank,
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
                return analysis
        except Exception as exc:
            with self.db.session() as s:
                analysis.status = "failed"
                analysis.error_message = str(exc)[:2000]
                s.commit()
            self.db.set_integration("analysis", "error", str(exc)[:500])
            raise
