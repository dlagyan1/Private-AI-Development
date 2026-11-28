"""Image identity system: prevents wrong/old/stale images from being analysed.

Every competition image carries a verifiable identity:
- competition GUID (which BOTB competition the image belongs to)
- image GUID (BOTB's own competitionpictureguid)
- SHA-256 of the exact original bytes
- perceptual hash (dHash, 64-bit, pure Pillow) for near-duplicate detection
- original dimensions, file size, MIME type
- source URL and capture timestamp
- image source classification and verification status

Source classifications (mutually exclusive):
- BOTB_LIVE_RETRIEVED   the application retrieved the bytes itself from BOTB and
                        verified the response metadata; never set without real
                        retrieval metadata attached.
- USER_SUPPLIED_ORIGINAL the owner uploaded the original photograph (Telegram
                        photo/document or web upload).
- SCREENSHOT            a screen capture, resized or re-encoded render.
- TEST_FIXTURE          generated/synthetic test image; production code must
                        refuse to analyse one outside test context.
- DEMONSTRATION_IMAGE   bundled demo material; never a competition image.
- UNKNOWN_SOURCE        unclassified; analysis is blocked until classified.

The old ZIP photograph (a different 6000x3376 football picture) was previously
selected silently. This module exists so that can never happen again: every
analysis either verifies the exact expected identity or refuses to run.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import mimetypes
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Tuple

from PIL import Image

log = logging.getLogger(__name__)

# dHash grid: 9x8 grayscale -> 64-bit difference hash.
_DHASH_WIDTH = 9
_DHASH_HEIGHT = 8


class ImageSourceClassification(str, Enum):
    BOTB_LIVE_RETRIEVED = "BOTB_LIVE_RETRIEVED"
    USER_SUPPLIED_ORIGINAL = "USER_SUPPLIED_ORIGINAL"
    SCREENSHOT = "SCREENSHOT"
    TEST_FIXTURE = "TEST_FIXTURE"
    DEMONSTRATION_IMAGE = "DEMONSTRATION_IMAGE"
    UNKNOWN_SOURCE = "UNKNOWN_SOURCE"


class VerificationStatus(str, Enum):
    NOT_VERIFIED = "NOT_VERIFIED"
    VERIFIED_EXACT_MATCH = "VERIFIED_EXACT_MATCH"          # sha256 identical
    VERIFIED_PERCEPTUAL_MATCH = "VERIFIED_PERCEPTUAL_MATCH"  # phash near-match
    MISMATCH = "MISMATCH"
    CONFIRMED_MATCHES_LIVE = "CONFIRMED_MATCHES_LIVE"      # user-supplied but
    # byte-identical to what the application retrieved live from BOTB itself.


class ImageVerificationError(RuntimeError):
    """Raised when an image does not match its expected identity.

    Analysis is stopped BEFORE any AI/CV work: a mismatched image is never
    analysed and never silently substituted.
    """

    def __init__(self, message: str, expected_sha256: str = "", actual_sha256: str = "") -> None:
        super().__init__(message)
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256


# Classifications that must never reach production analysis.
NON_PRODUCTION_CLASSIFICATIONS = {
    ImageSourceClassification.TEST_FIXTURE.value,
    ImageSourceClassification.DEMONSTRATION_IMAGE.value,
    ImageSourceClassification.UNKNOWN_SOURCE.value,
}


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_phash(data: bytes) -> str:
    """64-bit difference hash (dHash) over a grayscale downscale.

    Pure Pillow, deterministic, independent of format metadata. Two visually
    identical images at different encodings produce the same or near hash.
    """
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("L").resize((_DHASH_WIDTH, _DHASH_HEIGHT), Image.LANCZOS)
        px = list(im.getdata())
    bits = 0
    for row in range(_DHASH_HEIGHT):
        for col in range(_DHASH_WIDTH - 1):
            left = px[row * _DHASH_WIDTH + col]
            right = px[row * _DHASH_WIDTH + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:016x}"


def phash_hamming_distance(a: str, b: str) -> int:
    """Hamming distance between two hex dHash strings."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def sniff_mime(data: bytes, path: str = "") -> str:
    """Determine MIME from magic bytes first, then extension fallback."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    guess, _ = mimetypes.guess_type(path)
    return guess or "application/octet-stream"


@dataclass
class CompetitionImageIdentity:
    """Full verifiable identity of one competition image."""

    competition_guid: Optional[str] = None
    image_guid: Optional[str] = None
    sha256: str = ""
    phash: str = ""
    width: int = 0
    height: int = 0
    file_size_bytes: int = 0
    mime_type: str = ""
    source_url: Optional[str] = None
    captured_at: Optional[str] = None
    classification: str = ImageSourceClassification.UNKNOWN_SOURCE.value
    verification_status: str = VerificationStatus.NOT_VERIFIED.value
    # The BOTB page's crosshair readout is UI state (e.g. "X:2208 Y:1664" is
    # the bottom-right corner of the image), NOT a judged ball position. It is
    # recorded only so it can never be mistaken for one.
    crosshair_note: Optional[str] = None
    retrieval_metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "competition_guid": self.competition_guid,
            "image_guid": self.image_guid,
            "sha256": self.sha256,
            "phash": self.phash,
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
            "mime_type": self.mime_type,
            "source_url": self.source_url,
            "captured_at": self.captured_at,
            "classification": self.classification,
            "verification_status": self.verification_status,
            "crosshair_note": self.crosshair_note,
        }


# BOTB capture-JSON field patterns (Attachment 2 style).
GUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def parse_botb_capture_metadata(meta: Dict) -> CompetitionImageIdentity:
    """Build an identity from a BOTB Spot-the-Ball page capture JSON.

    Only source-derived facts are used; nothing is invented. The crosshair
    text is preserved as a note but explicitly flagged as UI state.
    """
    image = meta.get("image") or {}
    if not image.get("found"):
        raise ImageVerificationError("capture metadata records no competition image")

    src_url = image.get("src") or (image.get("resourceTiming") or {}).get("url") or ""
    image_guid = None
    m = re.search(r"competitionpictureguid=([0-9a-fA-F-]{36})", src_url)
    if m and GUID_RE.match(m.group(1)):
        image_guid = m.group(1).lower()

    crosshair = meta.get("crosshair") or {}
    crosshair_note = None
    if crosshair.get("text"):
        crosshair_note = (
            f"page UI crosshair readout '{crosshair['text']}' captured; this is "
            "UI state, not a verified judging coordinate")

    return CompetitionImageIdentity(
        competition_guid=(meta.get("competitionGuid") or "").lower() or None,
        image_guid=image_guid,
        sha256="",
        phash="",
        width=int(image.get("naturalWidth") or image.get("fileWidth") or 0),
        height=int(image.get("naturalHeight") or image.get("fileHeight") or 0),
        file_size_bytes=int(image.get("fileSizeBytes") or 0),
        mime_type=image.get("mimeType") or "",
        source_url=src_url or None,
        captured_at=meta.get("savedAt"),
        classification=ImageSourceClassification.UNKNOWN_SOURCE.value,
        verification_status=VerificationStatus.NOT_VERIFIED.value,
        crosshair_note=crosshair_note,
    )


def load_botb_capture_metadata(path: str) -> CompetitionImageIdentity:
    with open(path, "r", encoding="utf-8") as f:
        return parse_botb_capture_metadata(json.load(f))


def measure_image_file(path: str, classification: str,
                       competition_guid: Optional[str] = None,
                       image_guid: Optional[str] = None,
                       source_url: Optional[str] = None,
                       captured_at: Optional[str] = None) -> CompetitionImageIdentity:
    """Measure an image file and build its identity. The file is opened for
    measurement only; bytes are never modified."""
    with open(path, "rb") as f:
        data = f.read()
    ident = CompetitionImageIdentity(
        competition_guid=competition_guid,
        image_guid=image_guid,
        sha256=compute_sha256(data),
        phash=compute_phash(data),
        file_size_bytes=len(data),
        mime_type=sniff_mime(data, path),
        source_url=source_url,
        captured_at=captured_at,
        classification=classification,
    )
    with Image.open(io.BytesIO(data)) as im:
        ident.width, ident.height = im.size
    return ident


def verify_image_matches(path: str, expected: CompetitionImageIdentity,
                         max_phash_distance: int = 8) -> "VerificationResult":
    """Verify an image file against an expected identity.

    Exact byte identity (SHA-256) is authoritative. If hashes differ, a
    perceptual comparison reports how different the images are, but the
    result is MISMATCH - a visually similar image is NOT the same evidence.
    """
    actual = measure_image_file(path, classification=expected.classification)
    exact = actual.sha256 == expected.sha256
    expected_sha = expected.sha256 or compute_sha256(b"")
    if exact:
        status = VerificationStatus.VERIFIED_EXACT_MATCH.value
        ok = True
    else:
        distance = None
        if expected.phash and actual.phash:
            distance = phash_hamming_distance(expected.phash, actual.phash)
        status = VerificationStatus.MISMATCH.value
        ok = False

    dims_ok = (
        not expected.width or not expected.height
        or (actual.width, actual.height) == (expected.width, expected.height)
    )
    if not dims_ok and ok:
        ok = False
        status = VerificationStatus.MISMATCH.value

    phash_distance = None
    if expected.phash and actual.phash:
        phash_distance = phash_hamming_distance(expected.phash, actual.phash)

    return VerificationResult(
        ok=ok, status=status, expected=expected, actual=actual,
        exact_hash_match=exact, dimensions_match=dims_ok,
        phash_distance=phash_distance,
    )


@dataclass
class VerificationResult:
    ok: bool
    status: str
    expected: CompetitionImageIdentity
    actual: CompetitionImageIdentity
    exact_hash_match: bool
    dimensions_match: bool
    phash_distance: Optional[int] = None

    def explain(self) -> str:
        lines = [
            f"verification: {self.status}",
            f"expected sha256 {self.expected.sha256 or '(none)'}",
            f"actual   sha256 {self.actual.sha256}",
            f"dims expected {self.expected.width}x{self.expected.height} "
            f"actual {self.actual.width}x{self.actual.height}",
        ]
        if self.phash_distance is not None:
            lines.append(f"perceptual distance: {self.phash_distance}/64 bits")
        if not self.ok:
            lines.append(
                "IMAGE IDENTITY MISMATCH: the supplied image is NOT the expected "
                "competition image. Analysis is stopped; no substitution is performed.")
        return "\n".join(lines)
