"""Multi-stage Spot-the-Ball analysis engine.

Stage A (local, deterministic, OpenCV):
  - saliency-based hotspot detection
  - circular blob / ball-like region detection
  - face detection (head positions) and centre-of-mass of detected people

Stage B (remote, Z.ai GLM vision model):
  - semantic reasoning over gaze, posture, trajectory (see providers/zai_vlm)

Stage C (fusion):
  - merge candidates from all stages, de-duplicate spatially, blend confidence
  - separate local evidence from model inference

The engine NEVER claims a candidate is the true ball position. Every candidate
 carries supporting evidence, contradictory evidence and the methods used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .image_pipeline import Tile, from_normalized, tile_to_original, to_normalized
from .providers.zai_vlm import VLMCandidate, VLMResponse

log = logging.getLogger(__name__)

ENGINE_VERSION = "cv-engine-0.1.1"
# Two candidates closer than this (normalised) are merged.
MERGE_DISTANCE_NORM = 0.06


@dataclass
class Candidate:
    x_px: int
    y_px: int
    x_norm: float
    y_norm: float
    confidence: float
    evidence: str
    contradictory_evidence: str
    methods: List[str]
    image_width: int
    image_height: int

    def as_dict(self) -> dict:
        return {
            "x_px": self.x_px, "y_px": self.y_px,
            "x_norm": self.x_norm, "y_norm": self.y_norm,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "contradictory_evidence": self.contradictory_evidence,
            "methods": self.methods,
            "coordinate_system": {"width": self.image_width, "height": self.image_height},
        }


class LocalVisionStage:
    """Deterministic OpenCV heuristics. Evidence is conservative and honest.

    Large images are analysed at a bounded working resolution and coordinates
    are reported normalised, which is resolution-invariant, so the mapping
    back to the original image is exact (verified by tests).
    """

    MAX_CV_SIDE = 1600  # px on the longest side for the CV working copy

    def __init__(self) -> None:
        self._face_cascade = None
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        try:
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:  # noqa: BLE001 - cascade file missing is non-fatal
            log.warning("face cascade unavailable; head detection disabled")

    def analyse(self, image_bgr: np.ndarray) -> Tuple[List[VLMCandidate], List[str]]:
        """Return candidate positions (normalised) plus observations."""
        h, w = image_bgr.shape[:2]
        observations: List[str] = []

        # Bound the working resolution: OpenCV stages (Gaussian saliency,
        # HoughCircles, Haar cascades) are superlinear in pixel count. All
        # outputs are normalised, so analysing a uniform downscale is exact.
        scale = 1.0
        if max(w, h) > self.MAX_CV_SIDE:
            scale = self.MAX_CV_SIDE / max(w, h)
            image_bgr = cv2.resize(image_bgr,
                                   (max(1, round(w * scale)), max(1, round(h * scale))),
                                   interpolation=cv2.INTER_AREA)
            h, w = image_bgr.shape[:2]
            observations.append(
                f"CV stages ran on a bounded {w}x{h} working copy "
                f"(scale {scale:.3f} of the original); all coordinates are "
                "normalised, so mapping to the original is exact")

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        candidates: List[VLMCandidate] = []

        # Stage A1: saliency hotspots (regions that draw visual attention).
        saliency = cv2.normalize(gray.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
        try:
            from cv2.saliency import StaticSaliencySpectralResidual  # type: ignore
            sal = StaticSaliencySpectralResidual_create()
            ok, sal_map = sal.computeSaliency(image_bgr)
            if ok:
                saliency = sal_map
        except Exception:  # noqa: BLE001 - opencv-contrib not installed
            pass

        sal_blurred = cv2.GaussianBlur(saliency, (0, 0), max(w, h) / 40)
        for _ in range(2):
            flat_idx = np.argmax(sal_blurred)
            y, x = np.unravel_index(flat_idx, sal_blurred.shape)
            peak = float(sal_blurred[y, x])
            if peak <= 0.05:
                break
            candidates.append(VLMCandidate(
                x_norm=x / w, y_norm=y / h,
                confidence=round(min(peak * 0.9, 0.75), 3),
                evidence="visual saliency hotspot (low-level image attention)",
                model="opencv-saliency",
            ))
            # Suppress this peak before finding the next one.
            cv2.circle(sal_blurred, (int(x), int(y)), max(w, h) // 12, 0.0, -1)

        # Stage A2: ball-like circular blobs.
        blur = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2,
                                   minDist=max(w, h) // 8,
                                   param1=120, param2=40,
                                   minRadius=max(4, w // 200), maxRadius=w // 10)
        if circles is not None:
            for c in circles[0][:3]:
                cx, cy, r = float(c[0]), float(c[1]), float(c[2])
                r_orig = int(r / scale) if scale < 1.0 else int(r)
                candidates.append(VLMCandidate(
                    x_norm=cx / w, y_norm=cy / h,
                    confidence=0.45,
                    evidence=f"circular region of radius ~{r_orig} px in the original image (ball-like shape)",
                    model="opencv-houghcircles",
                ))
                observations.append(
                    f"circular blob at original-image ({int(cx / scale)},{int(cy / scale)}) r={r_orig}")

        # Stage A3: faces -> head positions. Gaze direction is NOT claimed.
        if self._face_cascade is not None and not self._face_cascade.empty():
            faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                                        minNeighbors=5, minSize=(24, 24))
            for (fx, fy, fw, fh) in faces[:8]:
                obs_x, obs_y = int(fx / scale), int(fy / scale)
                obs_w = int(fw / scale)
                observations.append(
                    f"face/head detected at original-image ({obs_x},{obs_y}) size {obs_w}x{obs_w}")
                # A head alone is weak evidence: heads often look AWAY from ball.
                candidates.append(VLMCandidate(
                    x_norm=(fx + fw / 2) / w,
                    y_norm=(fy + fh / 2 + fh * 3) / h,  # below head: chest/flight height
                    confidence=0.15,
                    evidence="head position detected; ball often at chest-to-head height in crossing/plays",
                    contradictory_evidence="head direction does not prove gaze; face may look away from ball",
                    model="opencv-haarcascade",
                ))

        return candidates, observations


class FusionStage:
    """Merge candidates from all stages, de-duplicate and blend confidence."""

    @staticmethod
    def fuse(local: List[VLMCandidate], vlm: List[VLMCandidate],
             width: int, height: int, max_candidates: int = 5) -> List[Candidate]:
        merged: List[Candidate] = []

        def add(cand: Candidate) -> None:
            for existing in merged:
                d = np.hypot(existing.x_norm - cand.x_norm, existing.y_norm - cand.y_norm)
                if d < MERGE_DISTANCE_NORM:
                    # Blend evidence-weighted confidence.
                    existing.confidence = min(1.0, 0.5 * existing.confidence + 0.6 * cand.confidence)
                    for method in cand.methods:
                        if method not in existing.methods:
                            existing.methods.append(method)
                    if cand.evidence and cand.evidence not in existing.evidence:
                        existing.evidence = (existing.evidence + "; " + cand.evidence)[:1500]
                    return
            merged.append(cand)

        for c in vlm:
            x_px, y_px = from_normalized(c.x_norm, c.y_norm, width, height)
            add(Candidate(
                x_px=x_px, y_px=y_px,
                x_norm=round(c.x_norm, 6), y_norm=round(c.y_norm, 6),
                confidence=min(0.95, 0.5 + 0.5 * c.confidence),  # model inference capped below certainty
                evidence=c.evidence or "VLM semantic analysis",
                contradictory_evidence=c.contradictory_evidence,
                methods=["zai-vlm:" + (c.model or "vision")],
                image_width=width, image_height=height,
            ))

        for c in local:
            x_px, y_px = from_normalized(c.x_norm, c.y_norm, width, height)
            add(Candidate(
                x_px=x_px, y_px=y_px,
                x_norm=round(c.x_norm, 6), y_norm=round(c.y_norm, 6),
                confidence=c.confidence,  # local evidence stays at its measured strength
                evidence=c.evidence,
                contradictory_evidence=c.contradictory_evidence,
                methods=["cv:" + (c.model or "opencv")],
                image_width=width, image_height=height,
            ))

        merged.sort(key=lambda c: c.confidence, reverse=True)
        return merged[:max_candidates]


class AnalysisEngine:
    """Orchestrates local CV + VLM analysis for one image (or tile set)."""

    def __init__(self, zai_provider=None, local_stage: Optional[LocalVisionStage] = None) -> None:
        self.zai = zai_provider
        self.local = local_stage or LocalVisionStage()

    def analyse_bgr(self, image_bgr: np.ndarray,
                    tile: Optional[Tile] = None,
                    original_size: Optional[Tuple[int, int]] = None) -> Tuple[List[Candidate], dict]:
        """Analyse one image array. If a tile is given together with the
        original image size (width, height), all coordinates are mapped back
        into the ORIGINAL image coordinate system exactly."""
        h, w = image_bgr.shape[:2]
        local_candidates, observations = self.local.analyse(image_bgr)

        vlm_candidates: List[VLMCandidate] = []
        vlm_response: Optional[VLMResponse] = None
        if self.zai is not None:
            try:
                import tempfile, os as _os
                tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
                tmp.close()
                cv2.imwrite(tmp.name, image_bgr)
                vlm_response = self.zai.analyse_image(tmp.name)
                _os.unlink(tmp.name)
                vlm_candidates = vlm_response.candidates
            except Exception as exc:  # noqa: BLE001 - VLM failure must not kill local stage
                log.warning("VLM stage failed: %s", exc)
                observations.append("VLM stage unavailable; local CV evidence only")

        out_w, out_h = original_size if (tile is not None and original_size) else (w, h)
        candidates = FusionStage.fuse(local_candidates, vlm_candidates, w, h)
        if tile is not None and original_size:
            for c in candidates:
                tx = int(c.x_norm * tile.tile_width)
                ty = int(c.y_norm * tile.tile_height)
                ox, oy = tile_to_original(tx, ty, tile)
                c.x_px, c.y_px = ox, oy
                c.x_norm, c.y_norm = to_normalized(ox, oy, out_w, out_h)
                c.image_width, c.image_height = out_w, out_h
        meta = {
            "engine_version": ENGINE_VERSION,
            "local_observations": observations,
            "vlm_model": vlm_response.model if vlm_response else None,
            "vlm_reasoning": vlm_response.reasoning_summary if vlm_response else "",
            "vlm_usage": vlm_response.usage if vlm_response else {},
            "vlm_latency_ms": vlm_response.latency_ms if vlm_response else None,
        }
        return candidates, meta
