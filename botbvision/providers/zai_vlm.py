"""Z.ai vision-language provider layer.

Verified against official Z.ai developer documentation (docs.z.ai):
- Endpoint:      POST https://api.z.ai/api/paas/v4/chat/completions
- Auth:          Authorization: Bearer <ZAI_API_KEY>
- Image input:   messages[].content[] block {"type": "image_url",
                 "image_url": {"url": "<https url or base64 data url>"}}
- Vision models: glm-5.3-flashx / glm-5.3-flash (image+video+file input)

The provider is modular: it implements the VisionProvider interface so the
model can be swapped without rewriting the application. A real connectivity
test is required before any success is claimed (see scripts/selftest.py).
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import httpx

from ..config import Config, ZAI_CHAT_COMPLETIONS_URL, redact_exception

log = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    pass


@dataclass
class VLMCandidate:
    """A ball-position candidate returned by (or derived for) a VLM."""

    x_norm: float
    y_norm: float
    confidence: float
    evidence: str = ""
    contradictory_evidence: str = ""
    model: str = ""


@dataclass
class VLMResponse:
    model: str
    raw_text: str
    candidates: List[VLMCandidate]
    reasoning_summary: str = ""
    usage: Dict = field(default_factory=dict)
    latency_ms: int = 0


def build_data_url(image_path: str) -> str:
    """Encode a local image file as a base64 data URL for the API."""
    mime, _ = mimetypes.guess_type(image_path)
    mime = mime or "image/jpeg"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


ANALYSIS_PROMPT = """You are analysing a single photograph from a Spot-the-Ball
competition: the ball has been digitally removed and players' gaze and posture
are the main clues.

Carefully analyse:
1. Players' body positions and posture (leaning, jumping, balance).
2. Head orientation and neck/shoulder direction.
3. Eye gaze direction - ONLY where faces are clearly visible; state uncertainty.
4. Leg and foot positioning.
5. Possible ball trajectory implied by players' movements.
6. Spatial relationships between players and empty space.

Return STRICT JSON only, no markdown fences, with this exact shape:
{
  "reasoning_summary": "2-4 sentences separating visible evidence from inference",
  "candidates": [
    {
      "x_norm": 0.0-1.0,
      "y_norm": 0.0-1.0,
      "confidence": 0.0-1.0,
      "evidence": "specific visible cues supporting this position",
      "contradictory_evidence": "cues that argue against this position"
    }
  ]
}
Provide between 3 and 5 candidates, ordered by confidence. Normalised
coordinates use the top-left origin: x rightwards, y downwards."""


class ZaiVisionProvider:
    """Modular provider for Z.ai GLM vision models."""

    name = "zai"

    def __init__(self, config: Config, client: Optional[httpx.Client] = None) -> None:
        self.config = config
        self._client = client or httpx.Client(timeout=config.zai_timeout_seconds)

    # -- low-level request ---------------------------------------------------
    def _post_chat(self, model: str, messages: List[Dict], temperature: float = 0.4) -> Dict:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.zai_api_key}",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        attempt = 0
        last_error: Optional[str] = None
        while attempt <= self.config.zai_max_retries:
            attempt += 1
            try:
                resp = self._client.post(ZAI_CHAT_COMPLETIONS_URL,
                                         headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                last_error = redact_exception(exc)
                log.warning("z.ai timeout (attempt %d/%d)", attempt, self.config.zai_max_retries + 1)
                time.sleep(min(2 ** attempt, 10))
                continue
            except httpx.HTTPError as exc:
                raise ProviderError(redact_exception(exc)) from exc

            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", "2") or "2")
                log.warning("z.ai rate limited; retrying in %.1fs", retry_after)
                time.sleep(min(retry_after, 30))
                last_error = "rate limited (HTTP 429)"
                continue
            if resp.status_code >= 500:
                last_error = f"server error (HTTP {resp.status_code})"
                time.sleep(min(2 ** attempt, 10))
                continue
            if resp.status_code >= 400:
                # Client error: surface it, do not retry blindly.
                raise ProviderError(
                    f"z.ai client error HTTP {resp.status_code}: {redact_exception(Exception(resp.text[:300]))}"
                )
            return resp.json()
        raise ProviderError(f"z.ai request failed after retries: {last_error}")

    # -- public API ------------------------------------------------------------
    def analyse_image(self, image_path: str) -> VLMResponse:
        """Send one image for Spot-the-Ball analysis; tries primary model then
        verified fallback. Returns structured candidates (never a single guess)."""
        if not self.config.zai_api_key:
            raise ProviderError(
                "ZAI_API_KEY is not configured; set it as an environment variable "
                "or repository secret before enabling AI analysis"
            )
        data_url = build_data_url(image_path)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": ANALYSIS_PROMPT},
            ],
        }]

        models = [self.config.zai_primary_model, self.config.zai_fallback_model]
        errors: List[str] = []
        for model in models:
            try:
                started = time.monotonic()
                result = self._post_chat(model, messages)
                latency = int((time.monotonic() - started) * 1000)
                return self._parse_response(model, result, latency)
            except ProviderError as exc:
                errors.append(f"{model}: {exc}")
                log.warning("model %s failed: %s", model, exc)
        raise ProviderError("; ".join(errors))

    # -- parsing -----------------------------------------------------------------
    def _parse_response(self, model: str, result: Dict, latency_ms: int) -> VLMResponse:
        choices = result.get("choices") or []
        raw_text = ""
        if choices:
            message = choices[0].get("message") or {}
            raw_text = message.get("content") or ""
        usage = result.get("usage") or {}

        candidates: List[VLMCandidate] = []
        reasoning = ""
        parsed = _extract_json(raw_text)
        if parsed and isinstance(parsed.get("candidates"), list):
            reasoning = str(parsed.get("reasoning_summary") or "")
            for item in parsed["candidates"]:
                try:
                    x = float(item["x_norm"])
                    y = float(item["y_norm"])
                    conf = float(item.get("confidence", 0.5))
                except (KeyError, TypeError, ValueError):
                    continue
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    continue
                candidates.append(VLMCandidate(
                    x_norm=min(max(x, 0.0), 1.0),
                    y_norm=min(max(y, 0.0), 1.0),
                    confidence=min(max(conf, 0.0), 1.0),
                    evidence=str(item.get("evidence", ""))[:1000],
                    contradictory_evidence=str(item.get("contradictory_evidence", ""))[:1000],
                    model=model,
                ))
        if not candidates:
            log.warning("no valid candidates parsed from model response")
        return VLMResponse(model=model, raw_text=raw_text[:8000], candidates=candidates,
                           reasoning_summary=reasoning, usage=dict(usage), latency_ms=latency_ms)


def _extract_json(text: str) -> Optional[Dict]:
    """Best-effort extraction of the first JSON object from model output."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None
