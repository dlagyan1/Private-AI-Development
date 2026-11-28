"""Image pipeline tests: archiving, hashing, measuring, tiling, transforms."""

import hashlib
import io
import os

import numpy as np
from PIL import Image

from botbvision.image_pipeline import (
    ImagePipeline,
    from_normalized,
    resize_transform,
    tile_to_original,
    to_normalized,
)


def _make_image(path: str, width: int, height: int, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path, "JPEG", quality=95)
    return path


def test_archive_preserves_original_bytes(tmp_path):
    src = _make_image(str(tmp_path / "img.jpg"), 640, 480)
    original_bytes = open(src, "rb").read()

    pipeline = ImagePipeline(str(tmp_path / "storage"))
    archived, meta = pipeline.archive(src, "comp123")

    assert open(archived, "rb").read() == original_bytes
    assert meta.sha256 == hashlib.sha256(original_bytes).hexdigest()
    assert (meta.width, meta.height) == (640, 480)
    assert meta.file_format == "jpeg"
    assert meta.file_size_bytes == len(original_bytes)


def test_archive_is_deterministic(tmp_path):
    src = _make_image(str(tmp_path / "img.jpg"), 300, 200)
    pipeline = ImagePipeline(str(tmp_path / "storage"))
    a1, m1 = pipeline.archive(src)
    a2, m2 = pipeline.archive(src)
    assert a1 == a2 and m1.sha256 == m2.sha256


def test_thumbnail_detection(tmp_path):
    small = _make_image(str(tmp_path / "small.jpg"), 320, 240)
    large = _make_image(str(tmp_path / "large.jpg"), 2400, 1600)
    pipeline = ImagePipeline(str(tmp_path / "storage"))
    assert not pipeline.measure_file(small).is_full_resolution
    assert pipeline.measure_file(large).is_full_resolution


def test_small_image_single_tile(tmp_path):
    src = _make_image(str(tmp_path / "img.jpg"), 800, 600)
    pipeline = ImagePipeline(str(tmp_path / "storage"))
    tiles = pipeline.tile_image(src)
    assert len(tiles) == 1
    assert (tiles[0].x0, tiles[0].y0, tiles[0].x1, tiles[0].y1) == (0, 0, 800, 600)


def test_large_image_tiles_cover_image(tmp_path):
    src = _make_image(str(tmp_path / "img.jpg"), 2400, 1600)
    pipeline = ImagePipeline(str(tmp_path / "storage"))
    tiles = pipeline.tile_image(src, tile_size=1024, overlap=64)
    assert len(tiles) > 1
    covered_x = any(t.x0 == 0 for t in tiles) and any(t.x1 >= 2400 for t in tiles)
    covered_y = any(t.y0 == 0 for t in tiles) and any(t.y1 >= 1600 for t in tiles)
    assert covered_x and covered_y
    for t in tiles:
        assert t.tile_width <= 1024 and t.tile_height <= 1024


def test_tile_to_original_roundtrip():
    from botbvision.image_pipeline import Tile

    tile = Tile(index=0, x0=512, y0=256, x1=1536, y1=1280, tile_width=1024,
                tile_height=1024, path="x")
    assert tile_to_original(0, 0, tile) == (512, 256)
    assert tile_to_original(1023, 1023, tile) == (1535, 1279)
    assert tile_to_original(500, 700, tile) == (1012, 956)


def test_normalized_roundtrip():
    x, y = to_normalized(500, 300, 1000, 600)
    assert (x, y) == (0.5, 0.5)
    assert from_normalized(0.5, 0.5, 1000, 600) == (500, 300)
    assert from_normalized(1.5, -0.2, 1000, 600) == (999, 0)


def test_resize_transform():
    assert resize_transform(100, 50, (1000, 500), (500, 250)) == (50, 25)
    # upscale
    assert resize_transform(250, 250, (500, 500), (1000, 1000)) == (500, 500)
