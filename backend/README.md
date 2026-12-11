# Backend

The Python side of the project has two parts. Command-line tools run the offline analysis and write one SQLite database per run. A read-only FastAPI app serves those runs to the dashboard. Setup and the main commands are in the [main README](../README.md).

## Tech stack

| Purpose | Library |
| --- | --- |
| Video decoding, image operations, ORB features and RANSAC, H.264 writing | OpenCV 4.14 |
| Detection and tracking | Ultralytics 8.4 (YOLO11, YOLOv8, ByteTrack), `lap` |
| Tiling experiments | SAHI |
| Tracking metrics | motmetrics |
| Rule profiles | PyYAML |
| Storage | SQLite (standard library) |
| API | FastAPI, Uvicorn |
| Optional captions | OpenAI Python SDK |
| Tests | unittest |

`requirements-server.txt` (API) is separate from `requirements-pipeline.txt` (video and ML). The API imports only the analysis, rules and storage modules, so the server image needs no ML libraries.

## Module map

**Command-line entry points** (run with `.\.venv\Scripts\python.exe -m <module>`):

| Module | Purpose |
| --- | --- |
| `backend.run_pipeline` | Index and analyze a video into a new run |
| `backend.text_scenario` | Build a run from a simulated text patrol |
| `backend.visdrone_suite` | VisDrone validation: cache detections and camera motion, tune, evaluate |
| `backend.visdrone_runs` | Build verified dashboard runs from VisDrone sequences |
| `backend.query` | Search a run's frame index by time or object |
| `backend.export_video` | Render an annotated video and JSON summary from a stored run |
| `backend.browser_video` | Re-encode a video frame for frame to browser-playable H.264 |
| `backend.evaluate` | Score a run against hand-reviewed frame annotations |
| `backend.benchmark` | Compare model runtimes on one clip |
| `backend.pipeline.captioner` | Opt-in captions from a vision model (paid API) |
| `backend.visdrone`, `visdrone_tracking`, `visdrone_video`, `visdrone_pipeline_eval` | Earlier VisDrone detection and tracking experiments |

**Library modules:**

| Module | Role |
| --- | --- |
| `pipeline/sampler.py` | `VideoFrames`: decodes every frame with its timestamp |
| `pipeline/detector.py` | `YoloDetector`: COCO YOLO with ByteTrack, limited to person, car, motorcycle, bus and truck |
| `pipeline/aerial_detector.py` | `VisDroneDetector`: SHA-256-pinned VisDrone checkpoint loaded with restricted unpickling |
| `pipeline/tiling.py` | Whole-frame pass plus overlapping full-resolution tiles, merged with class-aware NMS; tile-edge fragments are dropped |
| `pipeline/entities.py` | Zone lookup from a box's bottom-centre point; `EntityResolver` keeps provisional IDs across short track gaps |
| `pipeline/camera_motion.py` | Drone motion between samples: ORB matches, RANSAC similarity transform, warp and plain-language description |
| `pipeline/postprocess.py` | Ground-truth matching with error causes, per-class thresholds, duplicate suppression, motion-compensated ByteTrack |
| `pipeline/telemetry.py` | Simulated battery and altitude; timezone-aware scenario clock |
| `pipeline/video_writer.py` | H.264 writer (Windows Media Foundation) with an MPEG-4 fallback |
| `rules/engine.py`, `rules/*.yaml` | Rule engine, recommended actions and rule profiles |
| `analysis.py` | Run summary, analysis report and deterministic question answering |
| `store/schema.sql`, `store/index.py` | Schema, additive migrations for older databases, frame index |
| `api/main.py` | FastAPI app |
| `paths.py` | Folder conventions and run-ID validation |

## Data model

Each run is a folder `data/outputs/runs/<run-id>/` with `analysis.db` and `report.json`.

| Table | Contents |
| --- | --- |
| `videos` | Run ID, source path, FPS (0 for text runs), scenario start time |
| `video_info` | Source width and height, so the dashboard can scale boxes |
| `frames` | Every decoded frame: number, video time, scenario time, `analyzed` flag, caption |
| `detections` | Box, class, confidence, track and entity IDs, zone, activity, ground-truth verdict |
| `entities` | Provisional objects: label, first and last sighting, visit count |
| `events` | First sightings, zone entries and exits, activity changes, each linked to a frame |
| `alerts` | Rule type, severity, message, first-seen time, entity |
| `telemetry` | Battery, altitude, source, location or scene, camera motion |
| `ground_truth` | Annotated boxes on analyzed frames, whether each was found, and why it was missed |

## How the pipelines work

### Real video (`run_pipeline`)

1. Decode and index every frame. Video time comes from the reported FPS; scenario time comes from `--start`.
2. Every `--sample-ms` (default 200 ms), run YOLO with ByteTrack on the frame.
3. Assign each detection to a zone using its bottom-centre point, then resolve provisional entities.
4. Write events for first sightings and observed zone transitions, and count a visit on each zone entry.
5. Add simulated telemetry, evaluate the rules and store any alerts.
6. Commit the run as one transaction, so a failure leaves nothing behind. Existing runs are never overwritten.

Zones are JSON polygons in normalized image coordinates (`data/inputs/zones/example.json`). They assume a fixed viewpoint.

### Text scenarios (`text_scenario`)

- **Headers:** `# title:`, `# purpose:`, `# start:`, and the expected outcome as `# expect-alert: <type> @ <zone>` or `# expect-alerts: none`.
- **Lines:** each gives time, location, battery, altitude and a description, for example `Time 22:16, location: warehouse, battery: 90, altitude: 30 | Frame 7: person in black jacket inside warehouse`.
- **Parsing:** a rule-based parser extracts each object's label (such as "blue Ford F150"), class, zone and activity (such as "climbing" or "carrying box").
- **Visits:** a new visit counts only if the drone saw the zone empty or the text states an arrival. Otherwise the object is logged as "seen again".
- **Output:** `analysis.db` and `report.json`, including a check of expected against observed alerts.

### Verified VisDrone runs (`visdrone_suite`, `visdrone_runs`)

1. **Cache.** Run each detector once on every sixth image at a low threshold (0.05). Cache the raw boxes with image hashes, plus camera motion between samples.
2. **Tune.** Sweep per-class thresholds on the development sequences only (086, 137, 182, 305).
3. **Evaluate.** Score the original pipeline, the final configuration and ablations on development and held-out (117, 268, 339) sequences. Detection precision, recall and F1 are reported per class with error causes; tracking IDF1 comes from motmetrics. The output is `data/outputs/benchmarks/visdrone-mot-val-suite_s6.json`.
4. **Build runs.** Each sequence gets a 30 fps H.264 video (960 px wide), analysis at full resolution, and per-frame ground truth and verdicts. Runs also store captions, motion-compensated activities ("stopped", "moving left"), telemetry with camera motion, the crowd rule and a report.

**Matching rules:**

- Matches are class-aware and greedy by confidence, at IoU 0.5 or higher.
- Person combines VisDrone "pedestrian" and "people". Cars, trucks and buses are scored. Vans, motorbikes and ignored regions are not.
- False-positive causes: background, poor box, duplicate, wrong class.
- Miss causes: missed, heavily occluded, under 16 px wide, detected as another class.

**Final configuration** (`FINAL` in `visdrone_suite.py`):

- VisDrone detector at 1280 px: person 0.45, car 0.575, truck 0.3, bus 0.75, motorcycle 0.4. Vans are counted as cars.
- YOLO11m at 1280 px: person 0.15, car 0.35.
- Same-class NMS at IoU 0.5, then cross-vehicle duplicate suppression at IoU 0.7.
- Frames at least 2560 px wide take cars from full-resolution tiles (threshold 0.65).
- ByteTrack is used for identity only, with camera-motion compensation, association on box overlap only (`match_thresh` 0.95), a 15-sample buffer and no per-track class vote.

## Rules

| Rule | Severity | Fires when | Used by |
| --- | --- | --- | --- |
| `possible_loitering` | high | A person stays in one zone for `loiter_seconds` at night, with no gap above `max_observation_gap_seconds` | all profiles |
| `restricted_zone_entry` | high | A person or vehicle is in a listed restricted zone | text scenarios |
| `after_hours_vehicle` | medium | A vehicle is seen at night (once per vehicle) | text scenarios |
| `repeated_after_hours_visits` | high | A vehicle reaches `repeat_visit_threshold` night visits | text scenarios |
| `low_battery` | high | Simulated battery is at or below `low_battery_percent` | all profiles |
| `crowd_gathering` | medium | At least `crowd_threshold` people are in one frame; it re-arms below 80% of that | VisDrone runs |

**Profiles:**

- `rules.yaml`: the default, with a 600 s dwell.
- `demo.yaml`: a 15 s dwell for short clips.
- `text_scenario.yaml`: 120 s dwell, 150 s gap, restricted warehouse, server room and pool, after-hours vehicles, escalation at 3 visits.

Night is 22:00-06:00 in every profile. Each alert stores a recommended action (`RECOMMENDATIONS` in `engine.py`), and the report attaches evidence frames.

## Reports and questions (`analysis.py`)

- `build_report` covers:
  - analysis coverage;
  - telemetry: battery, scene or route, camera motion;
  - remembered objects and zones;
  - logs;
  - alerts with recommendations and evidence frames;
  - rules, the scenario check, the ground-truth check and limitations.
- `summarize` writes one sentence from stored records. For video runs it reports peak per-frame counts by class.
- `answer_question` routes a question by keywords to fixed SQL lookups:
  - alerts;
  - accuracy against ground truth;
  - battery, telemetry or camera motion;
  - a named object ("blue Ford");
  - a zone, a summary, or object classes.

  Every answer returns evidence frames, and no text is generated by an LLM. If answering fails unexpectedly, `/ask` logs the error and returns a default message (`mode: "fallback"`) instead of an error.

## API (`api/main.py`)

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | Service status |
| `GET /api/runs` | Curated runs from `data/outputs/featured_runs.json`, with summaries |
| `GET /api/runs/{id}` | One run: counts, source size, ground-truth flag, summary |
| `GET /api/runs/{id}/report` | Full analysis report |
| `GET /api/runs/{id}/frames` | Paged frame index with captions, telemetry and ground-truth counts |
| `GET /api/runs/{id}/detections` | Paged boxes with verdicts and activities |
| `GET /api/runs/{id}/ground_truth` | Paged annotated boxes, found or missed |
| `GET /api/runs/{id}/entities` and `/entities/{entity_id}` | Provisional objects and their observation history |
| `GET /api/runs/{id}/events` and `/alerts` | Event log and alerts |
| `GET /api/runs/{id}/search?q=` | Object-class or event-text search |
| `POST /api/runs/{id}/ask` | Body `{"question": "..."}`; returns an answer with evidence |
| `GET /api/runs/{id}/video?asset=source` or `annotated` | MP4 with HTTP range support for seeking |
| `GET /*` | The built dashboard from `frontend/dist` |

Paged endpoints take `limit` and `offset`. Frames, detections, ground truth and search also take `start_ms` and `end_ms`.

**Safeguards:**

- Run IDs must match a strict pattern.
- Databases are opened read-only.
- Video files are served only from approved folders, with no path traversal.
- Inputs are validated and bounded, and no endpoint runs arbitrary SQL.
- There is no authentication, so deploy demo data only.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| Tests | Cover |
| --- | --- |
| `test_pipeline`, `test_index`, `test_entities`, `test_paths` | Frame indexing, transactions, zones, entity resolution, run IDs |
| `test_rules`, `test_text_scenario` | Every rule and every scenario's expected alerts |
| `test_verification` | Ground-truth matching, thresholds, tiling, camera motion, motion-compensated tracking, crowd rule, accuracy answers |
| `test_api` | Endpoints, filters, paging, video ranges, path isolation, ground-truth fields |
| `test_detector`, `test_aerial_detector`, `test_tiled_detector` | Detector adapters with mocked models |
| `test_export_video`, `test_evaluate`, `test_benchmark`, `test_captioner`, `test_visdrone*` | Exports, evaluators, benchmarks and the mocked caption API |

## Optional captions

`backend.pipeline.captioner` sends selected first-sighting frames to a vision model. It uploads images and costs money, so it runs only when you invoke it and only up to `--limit` requests. Set `OPENAI_API_KEY` in your environment. For Azure OpenAI, also set `OPENAI_BASE_URL` to your resource's v1 endpoint (`https://<resource>.openai.azure.com/openai/v1/`) and pass your deployment name as `--model`. The prompt asks the model to describe only what is visible and not to infer identity or intent. It is tested with a mock, not a live API.

If the model call fails, the command prints a default message ("Caption unavailable: the vision model did not respond...") instead of crashing. This covers a missing SDK or key, network errors, timeouts, quota limits, content filters and empty replies. That frame's caption stays empty, so the dashboard keeps its own description and a later run can retry it.

```powershell
.\.venv\Scripts\python.exe -m backend.pipeline.captioner --video-id <run-id> --model <vision-model> --limit 2
```
