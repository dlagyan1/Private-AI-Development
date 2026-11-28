"""Generate an annotated analysis image showing candidate positions."""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np

from .cv_engine import Candidate

# BGR colours for candidate ranks: best = green, then amber, then grey shades
RANK_COLOURS = [
    (80, 220, 80), (60, 180, 255), (200, 200, 200),
    (170, 170, 170), (140, 140, 140),
]


def annotate(image_path: str, candidates: List[Candidate], out_path: str,
             draw_alternatives: bool = True) -> str:
    """Draw the best candidate prominently plus alternatives with uncertainty."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    h, w = image.shape[:2]
    vis = image.copy()
    scale = max(w, h) / 1400.0
    thickness = max(2, int(3 * scale))
    font_scale = max(0.5, 0.8 * scale)

    rest = candidates[1:] if draw_alternatives else []
    for idx, cand in enumerate(rest, start=2):
        colour = RANK_COLOURS[min(idx, len(RANK_COLOURS) - 1)]
        cx, cy = int(cand.x_norm * w), int(cand.y_norm * h)
        radius = max(8, int(20 * scale))
        cv2.circle(vis, (cx, cy), radius, colour, thickness)
        cv2.putText(vis, f"#{idx} {cand.confidence:.2f}", (cx + radius + 4, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, colour, max(1, thickness // 2))

    if candidates:
        best = candidates[0]
        cx, cy = int(best.x_norm * w), int(best.y_norm * h)
        radius = max(12, int(28 * scale))
        colour = RANK_COLOURS[0]
        cv2.circle(vis, (cx, cy), radius, colour, thickness)
        cv2.line(vis, (cx - radius // 2, cy), (cx + radius // 2, cy), colour, thickness)
        cv2.line(vis, (cx, cy - radius // 2), (cx, cy + radius // 2), colour, thickness)
        label = f"BEST conf={best.confidence:.2f} ({best.x_px},{best.y_px})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        lx = min(max(cx - tw // 2, 4), w - tw - 4)
        ly = max(cy + radius + th + 8, th + 8)
        cv2.rectangle(vis, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 4), (30, 30, 30), -1)
        cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), max(1, thickness // 2))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, vis)
    return out_path
