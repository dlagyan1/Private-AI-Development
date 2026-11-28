"""Original image processing pipeline.

Rules enforced by this module:
- The original file is archived first, byte-for-byte, and never modified.
- The SHA-256 hash is computed on the original bytes.
- Dimensions, format and metadata are measured per image; nothing is assumed.
- Analysis copies are generated separately from the archived original.
- Tiling maps every tile coordinate back to original-image coordinates exactly.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps

log = logging.getLogger(__name__)

# Images at or above this many pixels on the long side get tiled for analysis.
TILE_THRESHOLD = 2000
DEFAULT_TILE_SIZE = 1024


@dataclass
class ImageMeta:
    sha256: str
    width: int
    height: int
    file_format: str
    file_size_bytes: int
    is_full_resolution: bool
    exif: Dict[str, str] = field(default_factory=dict)


@dataclass
class Tile:
    index: int
    x0: int  # in original-image pixels
    y0: int
    x1: int
    y1: int
    tile_width: int
    tile_height: int
    path: str


class ImagePipeline:
    def __init__(self, storage_dir: str = "storage") -> None:
        self.storage_dir = storage_dir
        self.originals_dir = os.path.join(storage_dir, "originals")
        self.analysis_dir = os.path.join(storage_dir, "analysis")
        os.makedirs(self.originals_dir, exist_ok=True)
        os.makedirs(self.analysis_dir, exist_ok=True)

    # -- archive & measure ---------------------------------------------------
    def archive(self, source_path: str, competition_id: str = "unsorted") -> Tuple[str, ImageMeta]:
        """Copy the original file into permanent storage without modification.

        Returns (archived_path, metadata). The source file is left untouched.
        """
        if not os.path.isfile(source_path):
            raise FileNotFoundError(f"image not found: {source_path}")

        with open(source_path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()

        target_dir = os.path.join(self.originals_dir, competition_id)
        os.makedirs(target_dir, exist_ok=True)
        ext = os.path.splitext(source_path)[1].lower() or ".jpg"
        archived = os.path.join(target_dir, f"{sha}{ext}")
        if not os.path.exists(archived):
            shutil.copy2(source_path, archived)

        meta = self._measure(io.BytesIO(raw), size_bytes=len(raw))
        meta.sha256 = sha
        log.info("archived original %s (%dx%d %s)", sha[:12], meta.width, meta.height, meta.file_format)
        return archived, meta

    def _measure(self, stream: io.BytesIO, size_bytes: int) -> ImageMeta:
        # ImageOps.exif_transpose would ALTER orientation; we deliberately do
        # not apply it here - metadata is reported, pixels stay original.
        with Image.open(stream) as im:
            width, height = im.size
            fmt = (im.format or "UNKNOWN").lower()
            exif = {}
            try:
                raw_exif = im.getexif()
                for tag_id, value in raw_exif.items():
                    exif[str(tag_id)] = str(value)[:200]
            except Exception:  # noqa: BLE001 - EXIF is optional metadata
                pass
        # A "thumbnail" is a heuristic classification based on measured size,
        # not an assumption: competition originals are expected to be large.
        is_full = min(width, height) >= 800
        return ImageMeta(
            sha256="",  # caller assigns the hash of the original bytes
            width=width,
            height=height,
            file_format=fmt,
            file_size_bytes=size_bytes,
            is_full_resolution=is_full,
            exif=exif,
        )

    def measure_file(self, path: str) -> ImageMeta:
        with open(path, "rb") as f:
            raw = f.read()
        meta = self._measure(io.BytesIO(raw), size_bytes=len(raw))
        meta.sha256 = hashlib.sha256(raw).hexdigest()
        return meta

    # -- analysis copy ---------------------------------------------------------
    def make_analysis_copy(self, archived_path: str, max_side: int = 1600) -> str:
        """Create a separate analysis copy (downscaled for VLM input).

        The archived original is never touched. Returns the copy path.
        """
        sha = os.path.splitext(os.path.basename(archived_path))[0]
        out_path = os.path.join(self.analysis_dir, f"{sha}_a{max_side}.jpg")
        with Image.open(archived_path) as im:
            im = ImageOps.exif_transpose(im)  # orientation-corrected copy only
            scale = min(1.0, max_side / max(im.size))
            if scale < 1.0:
                im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
            im.convert("RGB").save(out_path, "JPEG", quality=92)
        return out_path

    # -- tiling ---------------------------------------------------------------
    def tile_image(self, archived_path: str, tile_size: int = DEFAULT_TILE_SIZE,
                   overlap: int = 64) -> List[Tile]:
        """Tile a large image with overlap. Every tile records its exact
        bounding box in ORIGINAL image pixel coordinates so that coordinates
        found in a tile can be mapped back losslessly."""
        with Image.open(archived_path) as im:
            width, height = im.size
            if max(width, height) < TILE_THRESHOLD:
                return [Tile(index=0, x0=0, y0=0, x1=width, y1=height,
                             tile_width=width, tile_height=height, path=archived_path)]

            step = tile_size - overlap
            tiles: List[Tile] = []
            index = 0
            sha = os.path.splitext(os.path.basename(archived_path))[0]
            tile_dir = os.path.join(self.analysis_dir, f"{sha}_tiles")
            os.makedirs(tile_dir, exist_ok=True)

            ys = list(range(0, max(height - overlap, 1), step))
            xs = list(range(0, max(width - overlap, 1), step))
            for y0 in ys:
                for x0 in xs:
                    x1 = min(x0 + tile_size, width)
                    y1 = min(y0 + tile_size, height)
                    crop = im.crop((x0, y0, x1, y1))
                    tile_path = os.path.join(tile_dir, f"tile_{index:03d}.png")
                    crop.save(tile_path, "PNG")
                    tiles.append(Tile(index=index, x0=x0, y0=y0, x1=x1, y1=y1,
                                      tile_width=x1 - x0, tile_height=y1 - y0,
                                      path=tile_path))
                    index += 1
            return tiles


# ---------------------------------------------------------------------------
# Coordinate transformations
# ---------------------------------------------------------------------------

def tile_to_original(x_tile: int, y_tile: int, tile: Tile) -> Tuple[int, int]:
    """Map a pixel coordinate from a tile to the original image coordinates."""
    x = tile.x0 + max(0, min(x_tile, tile.tile_width - 1))
    y = tile.y0 + max(0, min(y_tile, tile.tile_height - 1))
    return x, y


def resize_transform(x: int, y: int, from_size: Tuple[int, int], to_size: Tuple[int, int]) -> Tuple[int, int]:
    """Map a coordinate between two differently-scaled versions of one image."""
    fw, fh = from_size
    tw, th = to_size
    if fw <= 0 or fh <= 0:
        raise ValueError("invalid source size")
    return int(round(x * tw / fw)), int(round(y * th / fh))


def to_normalized(x: int, y: int, width: int, height: int) -> Tuple[float, float]:
    """Convert pixel coordinates to normalized [0, 1] coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("invalid image size")
    return round(x / width, 6), round(y / height, 6)


def from_normalized(x_norm: float, y_norm: float, width: int, height: int) -> Tuple[int, int]:
    """Convert normalized [0, 1] coordinates back to pixels, clamped in-range."""
    x = int(round(min(max(x_norm, 0.0), 1.0) * width))
    y = int(round(min(max(y_norm, 0.0), 1.0) * height))
    return min(max(x, 0), width - 1), min(max(y, 0), height - 1)
