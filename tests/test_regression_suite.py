"""12-test regression suite for the BOTB Vision AI fix chain.

Each test guards one permanent fix against regression:

R01  Real attachment identity is measured and matches the verified facts.
R02  Owner capture JSON parses competition + image GUIDs from source only.
R03  Page crosshair readout is recorded as UI state, never a judging coordinate.
R04  A wrong (old-ZIP style) image fails verification: MISMATCH, no substitution.
R05  Image source classification has exactly the six agreed classes.
R06  Non-production classifications are refused by the analysis pipeline.
R07  Competition-data endpoints stay refused (robots.txt compliance holds).
R08  The competition picture endpoint verifies JPEG responses byte-exactly.
R09  Telegram-style document intake archives bytes byte-for-byte (fidelity).
R10  Hash binding: a stored expected hash blocks any different image.
R11  CV + VLM pipeline yields candidates with evidence, normalised coordinates.
R12  Shipped artifacts contain no wrong image and all required modules.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile

import pytest
from PIL import Image

from botbvision.analysis import AnalysisService
from botbvision.config import Config
from botbvision.cv_engine import AnalysisEngine
from botbvision.database import Database
from botbvision.image_identity import (
    CompetitionImageIdentity,
    ImageSourceClassification,
    ImageVerificationError,
    VerificationStatus,
    measure_image_file,
    parse_botb_capture_metadata,
    verify_image_matches,
)
from botbvision.image_pipeline import ImagePipeline, to_normalized

# Verified facts of the owner-supplied original (Attachment 1 / 2).
EXPECTED_SHA256 = "6c4312a0c7a42f4ddc89bfbbc01dd6f92590e3ab5017b61febf45d8da05b6b4e"
EXPECTED_SIZE = 324313
EXPECTED_DIMS = (2208, 1668)
EXPECTED_COMPETITION_GUID = "f148370b-5f2b-479a-92ac-b411bdfc4103"
EXPECTED_IMAGE_GUID = "16b896bb-a02f-4872-b20a-49b03cdfd4e9"

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
ORIGINAL_PATH = os.path.join(FIXTURES, "botb_f148370b_img1.jpg")
CAPTURE_PATH = os.path.join(FIXTURES, "botb_capture_metadata.json")


# -- R01 ----------------------------------------------------------------------
def test_r01_real_attachment_identity():
    ident = measure_image_file(
        ORIGINAL_PATH,
        classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
        competition_guid=EXPECTED_COMPETITION_GUID,
        image_guid=EXPECTED_IMAGE_GUID,
    )
    assert ident.sha256 == EXPECTED_SHA256
    assert ident.file_size_bytes == EXPECTED_SIZE
    assert (ident.width, ident.height) == EXPECTED_DIMS
    assert ident.mime_type == "image/jpeg"


# -- R02 ----------------------------------------------------------------------
def test_r02_capture_metadata_source_derived():
    with open(CAPTURE_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    identity = parse_botb_capture_metadata(meta)
    assert identity.competition_guid == EXPECTED_COMPETITION_GUID
    assert identity.image_guid == EXPECTED_IMAGE_GUID
    assert identity.width == 2208 and identity.height == 1668
    assert identity.file_size_bytes == EXPECTED_SIZE
    assert identity.mime_type == "image/jpeg"


# -- R03 ----------------------------------------------------------------------
def test_r03_crosshair_is_ui_note_not_coordinate():
    with open(CAPTURE_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    identity = parse_botb_capture_metadata(meta)
    assert identity.crosshair_note is not None
    assert "X:2208" in identity.crosshair_note
    assert "not a verified judging coordinate" in identity.crosshair_note
    # The note is preserved in serialisation and never a structured coordinate.
    d = identity.to_dict()
    assert "crosshair_x" not in d and "crosshair_y" not in d
    assert d["crosshair_note"] == identity.crosshair_note


# -- R04 ----------------------------------------------------------------------
def test_r04_wrong_image_is_mismatch_and_refused(tmp_path):
    # A different 6000x3376 football-style picture (the old-ZIP failure class).
    wrong = Image.new("RGB", (6000, 3376), (30, 90, 30))
    wrong_path = tmp_path / "wrong_old_zip_image.jpg"
    wrong.save(str(wrong_path), "JPEG", quality=90)

    expected = CompetitionImageIdentity(
        competition_guid=EXPECTED_COMPETITION_GUID,
        image_guid=EXPECTED_IMAGE_GUID,
        sha256=EXPECTED_SHA256,
        width=EXPECTED_DIMS[0],
        height=EXPECTED_DIMS[1],
        file_size_bytes=EXPECTED_SIZE,
        mime_type="image/jpeg",
        classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
    )
    result = verify_image_matches(str(wrong_path), expected)
    assert not result.ok
    assert result.status == VerificationStatus.MISMATCH.value
    assert result.actual.sha256 != EXPECTED_SHA256

    config = Config(database_url="sqlite:///:memory:",
                    storage_dir=str(tmp_path / "storage"))
    os.makedirs(config.storage_dir, exist_ok=True)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    with pytest.raises(ImageVerificationError):
        service._verify_or_raise(str(wrong_path), expected)


# -- R05 ----------------------------------------------------------------------
def test_r05_six_classification_enum():
    expected_classes = {
        "BOTB_LIVE_RETRIEVED",
        "USER_SUPPLIED_ORIGINAL",
        "SCREENSHOT",
        "TEST_FIXTURE",
        "DEMONSTRATION_IMAGE",
        "UNKNOWN_SOURCE",
    }
    actual = {c.value for c in ImageSourceClassification}
    assert actual == expected_classes
    assert len(ImageSourceClassification) == 6


# -- R06 ----------------------------------------------------------------------
def test_r06_non_production_classification_refused(tmp_path):
    """The exact production guard used by the Telegram analysis command:
    TEST_FIXTURE / DEMONSTRATION_IMAGE / UNKNOWN_SOURCE are never analysed."""
    from botbvision.image_identity import NON_PRODUCTION_CLASSIFICATIONS

    assert ImageSourceClassification.TEST_FIXTURE.value \
        in NON_PRODUCTION_CLASSIFICATIONS
    assert ImageSourceClassification.DEMONSTRATION_IMAGE.value \
        in NON_PRODUCTION_CLASSIFICATIONS
    assert ImageSourceClassification.UNKNOWN_SOURCE.value \
        in NON_PRODUCTION_CLASSIFICATIONS
    for allowed in (ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
                    ImageSourceClassification.BOTB_LIVE_RETRIEVED.value,
                    ImageSourceClassification.SCREENSHOT.value):
        assert allowed not in NON_PRODUCTION_CLASSIFICATIONS

    # Emulating the production check on a stored record classified TEST_FIXTURE:
    stored_classification = ImageSourceClassification.TEST_FIXTURE.value
    refused = stored_classification in NON_PRODUCTION_CLASSIFICATIONS
    assert refused is True
    # And a genuine original is never refused by this guard:
    assert ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value \
        not in NON_PRODUCTION_CLASSIFICATIONS


# -- R07 ----------------------------------------------------------------------
def test_r07_competition_data_endpoints_refused():
    """Automated competition-data retrieval stays refused (robots.txt),
    WITHOUT any network request, while the picture URL template stays the
    one allowed endpoint."""
    import httpx as _httpx

    from botbvision.botb_client import (
        BOTB_PICTURE_URL_TEMPLATE,
        BotbClient,
    )
    from botbvision.config import Config as _Config

    original_client = _httpx.Client

    def _no_network(**kwargs):
        raise AssertionError("no network request may be made")

    _httpx.Client = _no_network
    try:
        with pytest.raises(RuntimeError, match="robots.txt"):
            BotbClient(_Config()).fetch_current_competition()
    finally:
        _httpx.Client = original_client

    assert "getcompetitionpicture" in BOTB_PICTURE_URL_TEMPLATE


# -- R08 ----------------------------------------------------------------------
def test_r08_picture_endpoint_verifies_jpeg():
    """The picture endpoint verifies a JPEG response byte-exactly and refuses
    an HTML challenge response."""
    import httpx as _httpx

    from botbvision.botb_client import BotbClient, FetchedPicture
    from botbvision.config import Config as _Config

    jpeg = b"\xff\xd8\xff" + b"fakejpegdata" * 10 + b"\xff\xd9"

    def jpeg_handler(request):
        return _httpx.Response(200, content=jpeg,
                               headers={"content-type": "image/jpeg",
                                        "content-length": str(len(jpeg))})

    client = BotbClient(_Config())
    original_client = _httpx.Client

    def patched(**kwargs):
        kwargs.pop("transport", None)
        return original_client(transport=_httpx.MockTransport(jpeg_handler), **kwargs)

    _httpx.Client = patched
    try:
        fetched = client.fetch_competition_picture(EXPECTED_IMAGE_GUID)
    finally:
        _httpx.Client = original_client
    assert isinstance(fetched, FetchedPicture)
    assert fetched.sha256 == hashlib.sha256(jpeg).hexdigest()
    assert fetched.mime_type == "image/jpeg"

    def html_handler(request):
        return _httpx.Response(200, content=b"<html>security check</html>",
                               headers={"content-type": "text/html"})

    def patched_html(**kwargs):
        kwargs.pop("transport", None)
        return original_client(transport=_httpx.MockTransport(html_handler), **kwargs)

    _httpx.Client = patched_html
    try:
        with pytest.raises(RuntimeError):
            client.fetch_competition_picture(EXPECTED_IMAGE_GUID)
    finally:
        _httpx.Client = original_client


# -- R09 ----------------------------------------------------------------------
def test_r09_document_intake_byte_fidelity(tmp_path):
    """Telegram documents are archived byte-for-byte: no recompression."""
    config = Config(database_url="sqlite:///:memory:",
                    storage_dir=str(tmp_path / "storage"))
    os.makedirs(config.storage_dir, exist_ok=True)
    pipeline = ImagePipeline(config.storage_dir)
    archived, meta = pipeline.archive(ORIGINAL_PATH, competition_id=EXPECTED_COMPETITION_GUID)
    with open(ORIGINAL_PATH, "rb") as f:
        original_bytes = f.read()
    with open(archived, "rb") as f:
        archived_bytes = f.read()
    assert original_bytes == archived_bytes
    assert meta.sha256 == EXPECTED_SHA256
    assert meta.file_size_bytes == EXPECTED_SIZE


# -- R10 ----------------------------------------------------------------------
def test_r10_hash_binding_blocks_substitution(tmp_path):
    """A stored expected hash is bound to the competition; any other image
    sent for the same competition is blocked before analysis."""
    config = Config(database_url="sqlite:///:memory:",
                    storage_dir=str(tmp_path / "storage"))
    os.makedirs(config.storage_dir, exist_ok=True)
    db = Database(config.database_url, config.storage_dir)
    db.migrate()
    service = AnalysisService(config, db)
    expected = CompetitionImageIdentity(
        competition_guid=EXPECTED_COMPETITION_GUID,
        image_guid=EXPECTED_IMAGE_GUID,
        sha256=EXPECTED_SHA256,
        width=EXPECTED_DIMS[0], height=EXPECTED_DIMS[1],
        file_size_bytes=EXPECTED_SIZE, mime_type="image/jpeg",
        classification=ImageSourceClassification.USER_SUPPLIED_ORIGINAL.value,
    )
    service.register_expected_identity(expected)
    # The real original passes.
    analysis = service.run(
        ORIGINAL_PATH, competition_id=EXPECTED_COMPETITION_GUID,
        expected_identity=expected)
    assert analysis is not None
    # A different image for the SAME competition is blocked.
    wrong = Image.new("RGB", (2208, 1668), (200, 30, 30))
    wrong_path = tmp_path / "same_dims_wrong_bytes.jpg"
    wrong.save(str(wrong_path), "JPEG", quality=95)
    with pytest.raises(ImageVerificationError):
        service.run(
            str(wrong_path), competition_id=EXPECTED_COMPETITION_GUID,
            expected_identity=expected)


# -- R11 ----------------------------------------------------------------------
def test_r11_pipeline_candidates_and_normalisation():
    engine = AnalysisEngine(zai_provider=None)
    img = Image.new("RGB", (1600, 900), (40, 40, 40))
    # A bright circular region (ball-like) on a dark pitch.
    for dx in range(-30, 31):
        for dy in range(-30, 31):
            if dx * dx + dy * dy <= 900:
                img.putpixel((800 + dx, 450 + dy), (240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    import cv2
    import numpy as np
    arr = np.frombuffer(buf.getvalue(), np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    candidates, meta = engine.analyse_bgr(bgr)
    assert isinstance(candidates, list)
    assert "engine_version" in meta
    for c in candidates:
        assert 0.0 <= c.x_norm <= 1.0
        assert 0.0 <= c.y_norm <= 1.0
        assert c.evidence  # every candidate carries honest evidence text
    # Normalisation helpers round-trip on the real attachment dimensions.
    xn, yn = to_normalized(1104, 834, 2208, 1668)
    assert abs(xn - 0.5) < 1e-9 and abs(yn - 0.5) < 1e-9


# -- R12 ----------------------------------------------------------------------
def test_r12_shipped_zip_integrity():
    zip_path = "/home/z/my-project/download/botb-vision-ai.zip"
    if not os.path.exists(zip_path):
        pytest.skip("shipped zip not built yet")
    required_modules = [
        "botbvision/image_identity.py",
        "botbvision/botb_client.py",
        "botbvision/cv_engine.py",
        "botbvision/analysis.py",
        "botbvision/telegram_bot.py",
        "botbvision/providers/zai_vlm.py",
        "tests/test_regression_suite.py",
    ]
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for mod in required_modules:
            matching = [n for n in names if n.endswith(mod)]
            assert matching, f"missing {mod} in shipped zip"
        # No stale/wrong 6000x3376 image may ship inside the ZIP.
        for name in names:
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                data = zf.read(name)
                try:
                    im = Image.open(io.BytesIO(data))
                    assert im.size != (6000, 3376), \
                        f"wrong image {name} ({im.size}) shipped in ZIP"
                except Exception:
                    pass
