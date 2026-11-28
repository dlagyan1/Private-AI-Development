# Architecture

## Data flow

```
Telegram photo / web upload
        |
        v
ImagePipeline.archive()          original bytes archived, SHA-256, dimensions,
        |                        format, EXIF, thumbnail/full-res classification
        v
AnalysisEngine
  |-- LocalVisionStage (OpenCV)  saliency hotspots, circular blobs, head
  |                              positions -> normalised candidates + evidence
  |-- ZaiVisionProvider          GLM vision model (image_url data URL) ->
  |                              JSON candidates with evidence/contradictions
  |-- FusionStage                de-duplicate (dist < 0.06 normalised), blend
        |                        confidence, cap model certainty at 0.95
        v
annotator.annotate()             annotated JPG: best candidate + alternatives
        |
        v
Database (SQLite)                images, analyses, candidates, logs,
                                 integration status, ground truth (manual only)
        |
        v
Telegram reply / web result page ranked candidates: px + normalised coords,
                                 confidence, evidence, uncertainty note
```

## Coordinate systems

- Every image is measured independently; nothing is assumed.
- Large images (>= 2000 px long side) are tiled with 64 px overlap; every tile
  records its bounding box in original coordinates, and candidate positions
  found in a tile are mapped back losslessly (`tile_to_original`).
- All candidates carry both pixel and normalised coordinates plus the
  coordinate-system dimensions.

## Honesty rules encoded in the engine

- Eye gaze and body direction are recorded as *evidence*, never as proof of
  ball location; head-derived candidates get confidence <= 0.15.
- Model-inferred confidence is capped at 0.95.
- `GroundTruth` rows exist only for human-verified labels; nothing writes
  ground truth automatically.
- Metrics (mean pixel error, top-k accuracy, calibration) can only be computed
  against verified ground truth; the system reports "no verified ground truth
  yet" rather than inventing numbers.

## Extending

- Swap models: change `ZAI_PRIMARY_MODEL`/`ZAI_FALLBACK_MODEL` env vars - the
  provider validates and falls back automatically.
- Swap provider: implement the same interface as `ZaiVisionProvider`
  (`analyse_image` returning `VLMResponse`); the engine does not import the
  provider directly.
- Add metrics: when you have verified ground truth, add an evaluation script
  that reads `ground_truth` + `candidates` tables and computes mean pixel
  error, normalised error and top-k accuracy.

## Image identity & verification gate

```
owner upload / live retrieval
        |
        v
image_identity.measure_image_file()   sha256, dHash phash, dims, size, MIME
        |
        v
verify_image_matches(expected)        EXACT match required when an identity
        |                             is registered; mismatch raises
        |                             ImageVerificationError BEFORE analysis
        v
AnalysisService.run()                 source classification recorded
  (TEST_FIXTURE / DEMONSTRATION / UNKNOWN refused in production)
        |
        v
Database schema v2                    images: phash, source_classification,
        |                             verification_status, competition_guid,
        |                             image_guid, source_url, capture ts, MIME
        |                             analyses: input_sha256
        v
BotbClient.fetch_competition_picture  optional self-retrieval from BOTB's
                                      public endpoint; CONFIRMED_MATCHES_LIVE
```

Incident note: an earlier build silently analysed a stored, unrelated
6000x3376 football photograph in place of the real competition image. The
identity system, competition-scoped image lookup and the pre-analysis
verification gate exist to make that class of failure impossible.
