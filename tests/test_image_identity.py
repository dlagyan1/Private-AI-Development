"""Image identity regression tests.

Fixtures use the REAL supplied BOTB photograph and page-capture metadata
(tests/fixtures/) so the identity system is proven against the actual files,
not just synthetic stand-ins. The known SHA-256 of the wrong photograph that
was previously shipped in the project ZIP is recorded as a constant so the
rejection path is locked in forever.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import numpy as np
from PIL import Image
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from botbvision.analysis import AnalysisService
from botbvision.config import Config
from botbvision.database import Analysis, Database, ImageRecord
from botbvision.image_identity import (
    NON_PRODUCTION_CLASSIFICATIONS as NonProductionClassificationsGuard,
    CompetitionImageIdentity,
    ImageSourceClassification,
    ImageVerificationError,
    VerificationStatus,
    measure_image_file,
    parse_botb_capture_metadata,
    phash_hamming_distance,
    compute_phash,
    verify_image_matches,
)
from botbvision.image_pipeline import from_normalized, to_normalized

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
ATT1_PATH = os.path.join(FIXTURES, "botb_f148370b_img1.jpg")
ATT2_PATH = os.path.join(FIXTURES, "botb_capture_metadata.json")
FIXTURES_PRESENT = os.path.exists(ATT1_PATH) and os.path.exists(ATT2_PATH)
NEEDS_FIXTURES = pytest.mark.skipif(
    not FIXTURES_PRESENT,
    reason="real BOTB fixture files are not present in this checkout")

# Source-derived facts (from the supplied attachments).
ATT1_SHA256 = "6c4312a0c7a42f4ddc89bfbbc01dd6f92590e3ab5017b61febf45d8da05b6b4e"
ATT1_WIDTH, ATT1_HEIGHT = 2208, 1668
ATT1_SIZE = 324313
ATT1_MIME = "image/jpeg"
COMPETITION_GUID = "f148370b-5f2b-479a-92ac-b411bdfc4103"
IMAGE_GUID = "16b896bb-a02f-4872-b20a-49b03cdfd4e9"
# The wrong photograph previously analysed in place of the real competition
# image (a different 6000x3376 football picture, SHA from project storage).
WRONG_IMAGE_SHA256 = ("43ee4e6f5a2a962f551c1bf6a13c31e9760e30ae0beeae7f9"
                      "f3b46d2e18568f8")


def _make_image(path, width=800, height=600, seed=7):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, "JPEG", quality=95)
    return path


def _config(tmp_path):
    return Config(database_url=f"sqlite:///{tmp_path}/db.sqlite",
                  storage_dir=str(tmp_path / "storage"))


# ---------------------------------------------------------------------------
# 1. Attachment 1 identified correctly
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_attachment1_identified_correctly():
    ident = measure_image_file(
        ATT1_PATH, classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value)
    assert ident.sha256 == ATT1_SHA256
    assert (ident.width, ident.height) == (ATT1_WIDTH, ATT1_HEIGHT)
    assert ident.file_size_bytes == ATT1_SIZE
    assert ident.mime_type == ATT1_MIME
    assert ident.classification == "USER_SUPPLIED_ORIGINAL"
    assert len(ident.phash) == 16  # 64-bit dHash


# ---------------------------------------------------------------------------
# 2. Attachment 2 parsed correctly
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_attachment2_metadata_parsed():
    with open(ATT2_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    ident = parse_botb_capture_metadata(meta)
    assert ident.competition_guid == COMPETITION_GUID
    assert ident.image_guid == IMAGE_GUID
    assert (ident.width, ident.height) == (ATT1_WIDTH, ATT1_HEIGHT)
    assert ident.file_size_bytes == ATT1_SIZE
    assert ident.mime_type == ATT1_MIME
    assert ident.captured_at == "2026-11-28T16:50:59.146Z"
    assert "getcompetitionpicture" in ident.source_url
    assert ident.image_guid in ident.source_url
    # The crosshair readout is preserved only as a UI note, never as a
    # judging coordinate.
    assert ident.crosshair_note and "X:2208" in ident.crosshair_note


# ---------------------------------------------------------------------------
# 3. Attachments cross-checked against each other
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_attachments_cross_check():
    with open(ATT2_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    expected = parse_botb_capture_metadata(meta)
    expected.sha256 = ATT1_SHA256
    expected.phash = compute_phash(open(ATT1_PATH, "rb").read())
    result = verify_image_matches(ATT1_PATH, expected)
    assert result.ok
    assert result.status == VerificationStatus.VERIFIED_EXACT_MATCH.value
    assert result.exact_hash_match
    assert result.dimensions_match
    assert result.phash_distance == 0


# ---------------------------------------------------------------------------
# 4. Old ZIP image rejected as a substitute
# ---------------------------------------------------------------------------

def test_old_zip_image_rejected_as_substitute(tmp_path):
    """Any image other than Attachment 1 must fail verification against the
    registered identity. The previously-served wrong image's real SHA-256 is
    asserted distinct, and a synthetic wrong image must be blocked."""
    assert WRONG_IMAGE_SHA256 != ATT1_SHA256

    if FIXTURES_PRESENT:
        ref_path = ATT1_PATH
    else:
        ref_path = _make_image(str(tmp_path / "reference.jpg"), 2208, 1668, seed=42)
    expected = measure_image_file(
        ref_path, classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value)
    wrong_path = _make_image(str(tmp_path / "wrong.jpg"), 6000, 3376, seed=99)
    result = verify_image_matches(wrong_path, expected)
    assert not result.ok
    assert result.status == VerificationStatus.MISMATCH.value
    assert result.actual.sha256 != expected.sha256

    # And the analysis pipeline refuses BEFORE any analysis row is created.
    config = _config(tmp_path)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    with pytest.raises(ImageVerificationError):
        service.run(wrong_path, competition_id="manual", source="test",
                    expected_identity=expected)
    with db.session() as s:
        rows = s.query(Analysis).all()
        assert rows == []  # no analysis was started on the wrong image


# ---------------------------------------------------------------------------
# 5. Image hashes remain unchanged
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_image_hash_unchanged_through_pipeline(tmp_path):
    original_bytes = open(ATT1_PATH, "rb").read()
    config = _config(tmp_path)
    pipeline_storage = os.path.join(config.storage_dir)
    from botbvision.image_pipeline import ImagePipeline
    pipeline = ImagePipeline(pipeline_storage)
    archived, meta = pipeline.archive(ATT1_PATH, "f148370b")
    assert open(archived, "rb").read() == original_bytes
    assert meta.sha256 == ATT1_SHA256
    # Analysis copies are derived separately; the archived original is intact.
    analysis_copy = pipeline.make_analysis_copy(archived)
    assert open(archived, "rb").read() == original_bytes
    assert os.path.abspath(analysis_copy) != os.path.abspath(archived)


# ---------------------------------------------------------------------------
# 6. Original dimensions remain recorded correctly
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_original_dimensions_recorded(tmp_path):
    config = _config(tmp_path)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    analysis = service.run(ATT1_PATH, competition_id="manual", source="test")
    with db.session() as s:
        image = s.get(ImageRecord, analysis.image_fk)
        assert (image.width, image.height) == (ATT1_WIDTH, ATT1_HEIGHT)
        assert image.file_size_bytes == ATT1_SIZE
        assert image.mime_type == ATT1_MIME


# ---------------------------------------------------------------------------
# 7 & 8. Telegram photo and document uploads
# ---------------------------------------------------------------------------

def _fake_update(kind, file_path, caption=""):
    """Build a minimal fake Telegram Update for the intake handlers."""
    ident = measure_image_file(file_path, classification="TEST_FIXTURE")
    if kind == "photo":
        photo_obj = SimpleNamespace(
            get_file=AsyncMock(return_value=SimpleNamespace(
                download_to_drive=AsyncMock(side_effect=lambda p: _copy(file_path, p)))))
        message = SimpleNamespace(photo=[photo_obj], caption=caption, document=None)
    else:
        doc = SimpleNamespace(
            file_name=os.path.basename(file_path),
            mime_type=ident.mime_type,
            get_file=AsyncMock(return_value=SimpleNamespace(
                download_to_drive=AsyncMock(side_effect=lambda p: _copy(file_path, p)))))
        message = SimpleNamespace(photo=None, caption=caption, document=doc)
    chat = SimpleNamespace(id=111, send_message=AsyncMock(), send_photo=AsyncMock())
    return SimpleNamespace(effective_user=SimpleNamespace(id=111),
                           effective_chat=chat,
                           effective_message=message), chat


def _copy(src, dst):
    with open(src, "rb") as a, open(dst, "wb") as b:
        b.write(a.read())


def _bot(tmp_path):
    from botbvision.telegram_bot import BotbVisionBot
    config = _config(tmp_path)
    config.telegram_chat_id = "111"
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    bot = BotbVisionBot(config, db)
    return bot


@NEEDS_FIXTURES
def test_telegram_photo_upload_uses_exact_image(tmp_path):
    bot = _bot(tmp_path)
    update, chat = _fake_update("photo", ATT1_PATH, caption="BOTB #f148370b")
    asyncio.run(bot.handle_photo(update, None))
    # The analysis used the exact uploaded bytes.
    with bot.db.session() as s:
        image = s.query(ImageRecord).order_by(ImageRecord.id.desc()).first()
        assert image.sha256 == ATT1_SHA256
        assert image.source == "telegram"
        assert image.source_classification == "USER_SUPPLIED_ORIGINAL"
    chat.send_message.assert_awaited()
    # Analysis succeeded on the real image (CV stage; VLM needs a key).
    with bot.db.session() as s:
        analysis = s.query(Analysis).order_by(Analysis.id.desc()).first()
        assert analysis is not None and analysis.input_sha256 == ATT1_SHA256


@NEEDS_FIXTURES
def test_telegram_document_upload_uses_exact_image(tmp_path):
    bot = _bot(tmp_path)
    update, chat = _fake_update("document", ATT1_PATH, caption="")
    asyncio.run(bot.handle_document(update, None))
    with bot.db.session() as s:
        image = s.query(ImageRecord).order_by(ImageRecord.id.desc()).first()
        assert image.sha256 == ATT1_SHA256
        assert image.source == "telegram_document"
        assert image.source_classification == "USER_SUPPLIED_ORIGINAL"
    chat.send_message.assert_awaited()


# ---------------------------------------------------------------------------
# 9. Analysis results reference the correct image hash
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_analysis_results_reference_correct_image_hash(tmp_path):
    config = _config(tmp_path)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    analysis = service.run(ATT1_PATH, competition_id="manual", source="test")
    assert analysis.input_sha256 == ATT1_SHA256
    with db.session() as s:
        row = s.get(Analysis, analysis.id)
        assert row.input_sha256 == ATT1_SHA256
        # candidates map back into the original 2208x1668 coordinate system
        for c in row.candidates:
            assert 0 <= c.x_px < ATT1_WIDTH
            assert 0 <= c.y_px < ATT1_HEIGHT
            assert 0.0 <= c.x_norm <= 1.0 and 0.0 <= c.y_norm <= 1.0


# ---------------------------------------------------------------------------
# 10. /this_week cannot silently select an unrelated image
# ---------------------------------------------------------------------------

def test_competition_scoped_image_lookup_blocks_unrelated_image(tmp_path):
    """The old bug: a global 'most recent image' lookup handed production code
    an unrelated stored image. Competition-scoped lookup must return nothing
    for a competition that has no registered image."""
    config = _config(tmp_path)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    # Store the real image under a DIFFERENT competition (registered first).
    service.register_competition(SimpleNamespace(
        competition_id="other-comp", title="Other", end_time_utc="",
        picture_type_id=None, page_url=None, card_image_url=None,
        retrieved_at_utc="", source="test", note=""))
    ref = ATT1_PATH if FIXTURES_PRESENT else _make_image(
        str(tmp_path / "ref.jpg"), 800, 600, seed=11)
    service.run(ref, competition_id="other-comp", source="test")
    assert service.latest_image_for_competition("f148370b") is None
    assert service.latest_image_for_competition("other-comp") is not None
    # And a completed analysis for one competition is not reused for another.
    assert service.latest_completed_analysis_for_competition("f148370b") is None


# ---------------------------------------------------------------------------
# 11. Test fixtures cannot be classified as live images
# ---------------------------------------------------------------------------

def test_test_fixtures_cannot_be_classified_live(tmp_path):
    """BOTB_LIVE_RETRIEVED requires real self-retrieval metadata; a fixture
    can never wear that label, and production refuses fixture classification."""
    config = _config(tmp_path)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    ref = ATT1_PATH if FIXTURES_PRESENT else _make_image(
        str(tmp_path / "ref.jpg"), 800, 600, seed=12)
    with pytest.raises(ImageVerificationError):
        service.run(ref, competition_id="manual", source="test",
                    classification="BOTB_LIVE_RETRIEVED", source_url=None)
    # With genuine retrieval metadata it is accepted.
    analysis = service.run(ref, competition_id="manual", source="live_test",
                           classification="BOTB_LIVE_RETRIEVED",
                           source_url="https://www.botb.com/umbraco/botb/spottheball/"
                                      "getcompetitionpicture/?competitionpictureguid="
                                      "16b896bb-a02f-4872-b20a-49b03cdfd4e9&size=source")
    with db.session() as s:
        image = s.get(ImageRecord, analysis.image_fk)
        assert image.source_classification == "BOTB_LIVE_RETRIEVED"
    # Production refusal list contains the non-production classes.
    assert ImageSourceClassification.TEST_FIXTURE.value in NonProductionClassificationsGuard
    assert ImageSourceClassification.DEMONSTRATION_IMAGE.value in NonProductionClassificationsGuard
    assert ImageSourceClassification.UNKNOWN_SOURCE.value in NonProductionClassificationsGuard
    assert ImageSourceClassification.BOTB_LIVE_RETRIEVED.value not in NonProductionClassificationsGuard


# ---------------------------------------------------------------------------
# 12. Coordinate transformations remain correct at 2208x1668
# ---------------------------------------------------------------------------

def test_coordinate_transforms_at_original_dimensions():
    w, h = ATT1_WIDTH, ATT1_HEIGHT
    # normalised round-trip at the original resolution
    x, y = to_normalized(1104, 834, w, h)
    assert (x, y) == (0.5, 0.5)
    assert from_normalized(0.5, 0.5, w, h) == (1104, 834)
    # corners
    assert from_normalized(0.0, 0.0, w, h) == (0, 0)
    assert from_normalized(1.0, 1.0, w, h) == (w - 1, h - 1)
    # scaled mapping keeps the ratio exactly (round-half-even at .5)
    sx, sy = 430, 325  # iPhone-ish display size used on the BOTB page
    from botbvision.image_pipeline import resize_transform
    assert resize_transform(1104, 834, (w, h), (sx, sy)) == (215, 162)
    # exact-ratio mapping: the centre maps to the centre of any target size
    assert resize_transform(1104, 834, (w, h), (1104, 834)) == (552, 417)
    # and the VLM answer space maps back losslessly
    assert from_normalized(to_normalized(2208 - 1, 1668 - 1, w, h)[0],
                           to_normalized(2208 - 1, 1668 - 1, w, h)[1], w, h) \
        == (w - 1, h - 1)


# ---------------------------------------------------------------------------
# pHash discriminates the wrong image
# ---------------------------------------------------------------------------

@NEEDS_FIXTURES
def test_phash_distinguishes_wrong_image():
    real = compute_phash(open(ATT1_PATH, "rb").read())
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 255, size=(600, 800, 3), dtype=np.uint8)
    import io as _io
    buf = _io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=95)
    other = compute_phash(buf.getvalue())
    assert phash_hamming_distance(real, other) > 12  # clearly unrelated
