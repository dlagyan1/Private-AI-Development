"""End-to-end pipeline test: upload -> archive -> analyse -> annotated output."""

import os

import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np
from sqlalchemy import select

from botbvision.analysis import AnalysisService
from botbvision.config import Config
from botbvision.database import Analysis, Candidate as CandidateRow, Database


@pytest.fixture()
def service(tmp_path):
    config = Config(database_url=f"sqlite:///{tmp_path}/test.db",
                    storage_dir=str(tmp_path / "storage"))
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    return AnalysisService(config, db), db


def _make_competition_image(path: str) -> str:
    """Synthetic 'spot the ball' style image: green pitch, dark ball spot."""
    img = np.full((600, 900, 3), (60, 120, 60), dtype=np.uint8)
    cv2.rectangle(img, (80, 100), (140, 180), (200, 190, 180), -1)  # a player
    cv2.circle(img, (450, 300), 26, (15, 15, 15), -1)               # ball region
    cv2.circle(img, (450, 300), 40, (240, 240, 240), 6)
    cv2.imwrite(path, img)
    return path


def test_full_pipeline_creates_records_and_annotation(service):
    svc, db = service
    src = _make_competition_image("/tmp/e2e_test.jpg")
    analysis = svc.run(src, competition_id="manual", source="test")

    assert analysis.status in ("completed", "no_candidates")
    with db.session() as s:
        row = s.get(Analysis, analysis.id)
        cands = s.execute(
            select(CandidateRow).where(CandidateRow.analysis_fk == analysis.id)
            .order_by(CandidateRow.rank)).scalars().all()
        assert row.image.width == 900
        assert row.image.height == 600
        assert len(row.image.sha256) == 64
        for c in cands:
            assert 0 <= c.x_px < 900
            assert 0 <= c.y_px < 600
            assert 0.0 <= c.x_norm <= 1.0
            assert 0.0 <= c.confidence <= 1.0

    # original archived byte-identical
    import hashlib
    archived_hash = hashlib.sha256(open(row.image.original_path, "rb").read()).hexdigest()
    assert archived_hash == row.image.sha256

    if analysis.annotated_path:
        assert os.path.exists(analysis.annotated_path)
        annotated = cv2.imread(analysis.annotated_path)
        assert annotated is not None and annotated.shape[:2] == (600, 900)


def test_failed_archive_recorded(service, tmp_path):
    """Unreadable input must raise, log the failure and mark integration
    status as error. No half-created Analysis row may exist."""
    svc, db = service
    bad = tmp_path / "not_an_image.jpg"
    bad.write_bytes(b"this is not an image")
    with pytest.raises(Exception):
        svc.run(str(bad))
    with db.session() as s:
        analyses = s.execute(select(Analysis)).scalars().all()
    assert analyses == []
    status = db.get_integration("analysis")
    assert status.state == "error"
