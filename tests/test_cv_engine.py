"""CV engine and fusion tests using synthetic images."""

import numpy as np
import pytest

from botbvision.cv_engine import Candidate, FusionStage, LocalVisionStage
from botbvision.providers.zai_vlm import VLMCandidate


def _synthetic_image(width=800, height=600, circle_center=(400, 300), radius=30):
    img = np.full((height, width, 3), 120, dtype=np.uint8)
    # strong contrast circle to give saliency / HoughCircles something to find
    cv2 = pytest.importorskip("cv2")
    cv2.circle(img, circle_center, radius, (10, 10, 10), -1)
    cv2.circle(img, circle_center, radius + 12, (230, 230, 230), 8)
    return img


def test_local_stage_returns_candidates():
    img = _synthetic_image()
    stage = LocalVisionStage()
    candidates, observations = stage.analyse(img)
    assert isinstance(candidates, list)
    assert isinstance(observations, list)
    for c in candidates:
        assert 0.0 <= c.x_norm <= 1.0
        assert 0.0 <= c.y_norm <= 1.0
        assert 0.0 <= c.confidence <= 1.0


def test_local_stage_confidence_bounded():
    img = _synthetic_image()
    stage = LocalVisionStage()
    candidates, _ = stage.analyse(img)
    for c in candidates:
        # head-based weak evidence must never exceed 0.5
        if "haarcascade" in (c.model or ""):
            assert c.confidence <= 0.5


def test_fusion_deduplicates():
    local = [VLMCandidate(x_norm=0.5, y_norm=0.5, confidence=0.4,
                          evidence="saliency", model="opencv-saliency")]
    vlm = [VLMCandidate(x_norm=0.51, y_norm=0.49, confidence=0.8,
                        evidence="gaze", model="glm-5.3-flashx")]
    merged = FusionStage.fuse(local, vlm, 1000, 800)
    assert len(merged) == 1
    best = merged[0]
    # merged confidence should be boosted by agreement
    assert best.confidence > 0.4
    assert any("zai-vlm" in m for m in best.methods)
    assert any("opencv" in m for m in best.methods)


def test_fusion_orders_and_caps():
    vlm = [VLMCandidate(x_norm=i / 20, y_norm=0.5, confidence=i / 10,
                        evidence="", model="m") for i in range(1, 10)]
    merged = FusionStage.fuse([], vlm, 1000, 800, max_candidates=5)
    assert len(merged) <= 5
    confs = [c.confidence for c in merged]
    assert confs == sorted(confs, reverse=True)


def test_candidate_pixel_coordinates_consistent():
    cand = Candidate(x_px=0, y_px=0, x_norm=0.25, y_norm=0.75, confidence=0.9,
                     evidence="", contradictory_evidence="", methods=["t"],
                     image_width=800, image_height=600)
    d = cand.as_dict()
    assert d["x_px"] == 0 and d["x_norm"] == 0.25
    assert d["coordinate_system"] == {"width": 800, "height": 600}


def test_engine_local_only_analysis():
    cv2 = pytest.importorskip("cv2")
    from botbvision.cv_engine import AnalysisEngine

    img = _synthetic_image()
    engine = AnalysisEngine(zai_provider=None)
    candidates, meta = engine.analyse_bgr(img)
    assert meta["vlm_model"] is None
    assert meta["engine_version"].startswith("cv-engine")
    assert isinstance(candidates, list)


def test_tile_coordinate_mapping_end_to_end():
    """Candidate found inside a tile must map back to original coordinates."""
    from botbvision.image_pipeline import Tile, to_normalized

    tile = Tile(index=1, x0=1024, y0=512, x1=2048, y1=1536, tile_width=1024,
                tile_height=1024, path="tile.png")
    orig_w, orig_h = 2400, 1600
    # candidate at tile-relative (300, 400)
    tx, ty = 300, 400
    ox = tile.x0 + tx
    oy = tile.y0 + ty
    assert (ox, oy) == (1324, 912)
    x_norm, y_norm = to_normalized(ox, oy, orig_w, orig_h)
    assert x_norm == pytest.approx(1324 / 2400)
    assert y_norm == pytest.approx(912 / 1600)
