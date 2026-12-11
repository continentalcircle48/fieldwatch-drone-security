# Drone Security Analyst: Scope and Work Plan

## Purpose

Build and demonstrate a property-security analyst that processes real video and simulated telemetry, retains searchable evidence, raises explainable alerts, and answers follow-up questions. The assignment requires a working deployed application, a report, and a 5-8 minute walkthrough in the candidate's own voice.

This is a working roadmap, not a claim that the items below are complete. Keep the existing outputs and record what was actually tested, including failures and limitations.

## Five Capability Reference

Use this as the system-level checklist when choosing and reviewing implementation work. The roadmap phases below contain the detailed tasks; this table keeps the assignment's five core capabilities visible throughout.

| Capability | Intended system behavior | Roadmap coverage | Key boundary |
| --- | --- | --- | --- |
| 1. Understand incoming observations | Associate each video frame with its timestamp, analyzed status, detections, and available telemetry; convert inputs into structured, queryable records. | Phases 1, 5, and 6 | Drone latitude/longitude/altitude describe the drone, not automatically the observed object's ground location. Object localization needs a fixed-view zone assumption or calibrated camera/spatial geometry. Mark simulated telemetry as simulated. |
| 2. Recognize objects and activity | Detect and classify people and vehicles; infer activities such as entry, stopping, or approach from ordered observations and zone transitions. | Phases 2, 3, and 5 | A single-frame object detection is not activity understanding. Activity claims need temporal or spatial evidence and must retain uncertainty. |
| 3. Maintain context and memory | Retain timestamped observations, provisional entities, visits, and alert history across a clip so questions can refer to earlier evidence. | Phases 3, 5, and 6 | Tracker/entity IDs are associations, not verified real-world identity. Repeated sightings do not prove the same vehicle or uninterrupted presence without supporting evidence. |
| 4. Assess risk and alert | Apply explicit, testable security/safety rules to detections, zones, elapsed time, and telemetry; provide severity, reason, and supporting evidence. | Phase 4, then Phases 6-7 for serving results | Keep observed facts (detection), interpretation (possible activity), and decision (alert) separate. Do not treat missing detections as confirmed absence or simulated telemetry as real drone state. |
| 5. Index and retrieve frames | Index every decoded frame by source video and timestamp; mark which frames were analyzed; retrieve by time/object and link events back to exact evidence frames. | Phases 1, 5, and 6 | Frame retrieval and event counting are different: detections over adjacent frames are observations, while unique events/entries require a defined transition rule and deduplication. Use the database before adding vector search. |

### End-to-End Evidence Contract

For every result shown to a reviewer, retain a traceable path from source frame and timestamp to detections, any temporal inference, the rule decision, and the displayed answer. Record source/model/configuration provenance where practical. Show when data is simulated, sampled, uncertain, or unavailable; never fill gaps by inventing identities, locations, activities, or telemetry.

## How to Use This Plan

- Check a subphase only after its deliverable and acceptance checks are complete; check the phase after all required subphases are complete. Optional items may remain unchecked.
- After each subphase, record the date, video and run ID, settings, test results, artifact locations, decision, and any unresolved issues under **Progress Notes** at the end of this file.
- Preserve existing inputs and outputs. Give new experiments distinct run IDs and filenames derived from the source video, model, and settings; do not silently overwrite prior results.
- Revisit the plan after each trial. Change one meaningful variable at a time when comparing alternatives, and record both improvements and regressions.
- **Required** items support the assignment or submission. **Enhancement** items are valuable only after the core experience works. **Future** items are production-scale ideas, not promises for the two-day prototype.

## Current Baseline

- A local offline pipeline decodes and indexes video frames in SQLite; sampled frames receive YOLO/ByteTrack detections, provisional entity IDs, simulated telemetry, and basic events and alerts.
- The current annotated export draws stored detections on held analyzed frames, preserves the source timing, and produces a JSON report. It is silent and uses MP4V.
- The existing overhead roundabout clip was processed locally. A short exploratory comparison used YOLO11n/11m and YOLOv8n/8m; no ground-truth accuracy or reliable speed ranking has been established.
- Early visual review found missed vehicles and a likely false truck detection. Some stored track IDs appear under multiple provisional entities; this is a diagnostic signal, not proof that the observations represent the same physical vehicle.
- Scenario time and telemetry are simulated. Entity matches, zone transitions, and loitering are provisional. The captioning adapter has mock tests but no confirmed live-model validation.
- FastAPI, the dashboard, deterministic grounded Q&A and summaries, and text-scenario analysis reports now exist locally. An LLM-backed agent, public deployment and submission artifacts remain to be built. Review the current code and tests again before starting each phase.

## Priorities and Timebox

For the assignment's two-day window, prioritize a reliable end-to-end demonstration and an honest report over an exhaustive model search. Aim to deploy an early functional version before polishing.

| Priority | Outcome |
| --- | --- |
| Must have | Real clip, indexed frames, meaningful observations, deterministic alerts, tests, working deployed demo, report, and voiced walkthrough. |
| Strong enhancement | Annotated video, clear dashboard, evidence-linked questions, and a concise summary. |
| Defer if necessary | Many model variants, custom re-identification, vector search, complex agent frameworks, and production-scale infrastructure. |

Suggested allocation: Day 1 for representative footage, bounded experiments, evidence and rules; Day 2 for API/dashboard, early deployment, validation, report, and recording. Adjust based on actual progress and the submission deadline.

## Phase 1: Inputs and Trial Runs [Required]

- [ ] **Phase 1 complete:** A suitable demo clip and reproducible baseline are available.

- [ ] **1.1 Select footage:** Obtain permission to use a short property-relevant clip, preferably a fixed or mostly stable aerial view with people, vehicles, and a meaningful gate or perimeter. Record source, license/permission, duration, resolution, FPS, and known limitations. Keep the roundabout clip as a separate detector stress test.
- [ ] **1.2 Prepare inputs:** Place the source under `data/inputs/videos/`; keep the original unchanged. Confirm it decodes, record a source hash, and verify frame timing. Treat fixed-FPS-derived timestamps as approximate for variable-frame-rate footage.
- [ ] **1.3 Define zones:** Draw and review normalized polygons against reference frames. Record what each zone means and whether camera movement invalidates the image-space polygons. Do not equate drone coordinates with an observed object's ground position.
- [ ] **1.4 Run a baseline:** Process the clip with a documented model, image size, confidence and sampling rate; save the database, annotated export, and report in a distinct filename-based run folder. Confirm indexed and analyzed frame counts, playback timing, and object/time queries.
- [ ] **1.5 Check demo scenarios:** Identify what the footage actually shows. Use explicitly simulated timestamps or telemetry where necessary; never stretch elapsed video time or describe scripted inputs as real drone data.

Acceptance: The source, settings, and output artifacts are traceable; the annotated video corresponds to the indexed clip; any unsupported security scenario is labeled as simulated or left unclaimed.

## Phase 2: Evaluate Detection and Tracking [Required]

- [ ] **Phase 2 complete:** A defensible baseline model and known quality limitations are documented.

- [ ] **2.1 Label a small evaluation set:** Select representative frames across the full demo clip, including small objects, occlusion, crowded scenes, and empty scenes. Annotate visible people and vehicles with boxes and classes; document the labeling protocol and uncertain cases. About 10-20 frames is a starting point, not a statistical guarantee.
- [ ] **2.2 Measure detection quality:** Compare predictions with labels using a stated matching method and IoU threshold. Report true positives, false positives, false negatives, precision, and recall by class where the sample permits; include examples of the false truck and missed objects.
- [ ] **2.3 Measure tracking:** For selected object trajectories, manually record identity switches, fragmentation, and missed intervals. Distinguish tracker IDs, provisional entity IDs, and real-world identity. Do not infer identity quality from total ID counts alone.
- [ ] **2.4 Compare models fairly:** Compare a small number of suitable installed models and 640/1280 image sizes on the same frames, classes, confidence threshold, and sampling schedule. Record warmup, device, model versions, end-to-end wall time, and per-stage timing separately; repeat runs if time permits. Model loading and decoding inclusion must be stated.
- [ ] **2.5 Try targeted changes:** Based on measured failures, test confidence thresholds, sampling rates, tiled inference, or an aerial-trained detector if appropriate. Retain the baseline and compare missed objects, false alarms, and runtime; do not assume higher detection counts mean higher accuracy.
- [ ] **2.6 Select a demo configuration:** Choose the simplest model and settings that meet the observed demo needs. Record evidence, tradeoffs, licensing, remaining errors, and whether processing is faster or slower than real time.

Acceptance: The report contains comparable measurements and visual examples, rather than unsupported accuracy, fragmentation, or cost claims. Results are labeled as limited to the evaluated clip and annotations.

## Phase 3: Entities and Temporal Events [Required]

- [ ] **Phase 3 complete:** The system records evidence-backed temporal observations without claiming verified identity.

- [ ] **3.1 Investigate entity splitting:** Reproduce cases where a track ID appears under multiple entities using stored detections and timestamps. Check whether each change reflects a long observation gap, an association change, tracker ID reuse, or another cause before changing the resolver.
- [ ] **3.2 Improve association conservatively:** Separate continuity of an active tracker ID from matching a new track fragment. Use bounded time, position, class, and zone evidence; reject ambiguous or conflicting matches and guard against ID reuse, simultaneous tracks, and implausible movement. Treat any association as provisional.
- [ ] **3.3 Test entity behavior:** Add focused tests for short/long gaps, retained IDs, tracker ID reuse, multiple nearby objects, class changes, zone changes, and ambiguous matches. Compare before/after on the same stored evidence without calling duplicate events verified false positives unless visually checked.
- [ ] **3.4 Improve events:** Record first observed, observed zone entry/exit, and dwell evidence with timestamps, source frame IDs, entity/track references, and confidence or uncertainty. Do not count initial presence as an entry or a vanished track as an exit.
- [ ] **3.5 Review repeat-visit logic:** Count only explicitly defined, evidence-backed transitions; distinguish image-zone entries from property entries. Do not claim a returning vehicle is the same one without validated identification evidence.

Acceptance: Tests cover regressions and ambiguous cases; representative events link back to frames; continuity across a missed observation is not presented as proven continuous presence.

## Phase 4: Security Rules and Simulated Telemetry [Required]

- [ ] **Phase 4 complete:** At least one meaningful security alert and one simulated safety scenario are demonstrable with evidence and tests.

- [ ] **4.1 Specify rules:** Define conditions, thresholds, severity, explanation, recommendation, and evidence for each rule. Prioritize after-hours person presence, restricted-zone entry, possible loitering, and low battery; add vehicle or repeat-entry rules only when their evidence is sufficient.
- [ ] **4.2 Externalize configuration:** If needed, evolve YAML into a validated list of rule definitions while keeping evaluation deterministic. Reject invalid thresholds or missing configuration and maintain an explicitly labeled short-threshold demo profile.
- [ ] **4.3 Improve telemetry simulation:** Add only useful scripted fields such as location label, altitude, heading, battery, dock state, and signal. Mark all as simulated, align them with video timestamps, and define reproducible anomalies for safety tests.
- [ ] **4.4 Avoid unsupported cross-signal conclusions:** Do not raise a person-in-zone alert when the relevant image evidence is unavailable, including when a drone is off-station. Distinguish no observation from confirmed absence.
- [ ] **4.5 Test edge cases:** Cover daytime versus nighttime, midnight rollover and timezones, dwell threshold boundaries, intermittent misses, alert deduplication/rearming, restricted-zone entry, low battery, and unavailable telemetry. Include negative examples and expected recommendations.

Acceptance: Each alert states what was observed, which rule fired, why it matters, and which frames/telemetry support it. Thresholds and simulated inputs are disclosed; no rule depends on an unverified claim of identity.

## Phase 5: Captions, Memory, and Search [Required Core / Enhancement]

- [ ] **Phase 5 complete:** Required frame retrieval works; optional model-generated context is grounded and clearly labeled.

- [ ] **5.1 Verify frame indexing:** Confirm every decoded source frame is indexed by video and time; analyzed and unanalyzed frames are distinguishable. Test queries by video, timestamp range, and object class, including zero matches and multiple videos.
- [ ] **5.2 Prepare keyframe captioning [Enhancement]:** Confirm a vision-capable model identifier, API access, pricing, limits, and data-handling permission. Keep the existing prompt's instruction not to infer identity or intent and to state uncertainty. Keep calls opt-in, bounded, and server-side; never store the API key in the repository or reports.
- [ ] **5.3 Structured attributes [Enhancement]:** If useful, request and validate structured fields such as visible color, object type, and activity, allowing unknown values. Preserve raw provenance, model name, timestamp, and uncertainty. Do not equate self-reported model confidence with calibrated accuracy or attach unverified attributes to the wrong entity.
- [ ] **5.4 Summaries [Enhancement]:** Generate segment and one-sentence video summaries from stored observations and alerts with timestamps or frame references. Compare summaries against the source clip and flag unsupported claims; provide a useful fallback when the API is unavailable.
- [ ] **5.5 Text search [Enhancement]:** Add SQLite FTS5 if caption search is needed, with synchronization and tests. Defer embeddings/vector search until a concrete query demonstrates that structured or full-text search is insufficient.

Acceptance: Required search works without an API key. Any generated text is identifiable as model-generated, can be traced to evidence, and fails gracefully without fabricated observations.

## Phase 6: API and Evidence-Grounded Q&A [Required Core / Enhancement]

- [ ] **Phase 6 complete:** The dashboard can retrieve the selected run and its evidence through a tested API.

- [ ] **6.1 Build the API:** Add read-only endpoints for available runs, video metadata, indexed frames, detections, events, alerts, and time/object filters. Use bounded pagination and validate run IDs and query parameters.
- [ ] **6.2 Serve video safely:** Provide browser-compatible seekable video with correct range requests. Restrict file access to approved run assets, prevent path traversal, and avoid exposing arbitrary local paths or API keys. Re-encode a permitted copy to H.264 if the host/browser requires it; preserve timing and label audio behavior.
- [ ] **6.3 Implement Q&A [Enhancement]:** Give the model a small allowlisted set of read-only tools for time, object, event, alert, and entity-history queries. Limit returned context and tool calls; include frame/time citations in answers and state when evidence is absent or uncertain. Do not expose arbitrary SQL or shell commands.
- [ ] **6.4 Test API and agent:** Cover filters, pagination, missing runs/files, invalid input, video seeking, evidence references, unavailable model service, and questions whose answer is unknown. Use mocks for repeatable tests and a separately authorized, cost-bounded live check.

Acceptance: API tests pass, queries return evidence from the selected run only, and the app remains usable when the optional AI service fails.

## Phase 7: Dashboard and Deployment [Required]

- [ ] **Phase 7 complete:** A reviewer can open a deployed link and independently explore the demo.

- [ ] **7.1 Build the dashboard:** Present the chosen video, analysis status, observation/event timeline, alert feed, frame search, and object filters in a clear, responsive interface. Clearly mark offline replay, sampled analysis, simulated telemetry, and provisional identities.
- [ ] **7.2 Connect video and evidence:** Clicking a frame, event, or alert should seek to the relevant timestamp. Show what was detected and why an alert fired; include empty, loading, and error states. Offer the annotated export where useful.
- [ ] **7.3 Add questions and summary [Enhancement]:** Include a Q&A view and a short summary with evidence links; clearly indicate when model-backed features are unavailable.
- [ ] **7.4 Deploy early:** Choose a host that can serve the API, frontend, permitted video, and a precomputed SQLite database. Keep pipeline dependencies out of the server image where practical. Confirm persistent storage, browser-compatible video, public accessibility, API limits, and hosting cost.
- [ ] **7.5 Test the deployed workflow:** Open the link in a fresh browser session on desktop and mobile. Verify video playback/seeking, results and alert navigation, search, optional Q&A fallback, and loading/error states. Ensure the link stays available throughout review.

Acceptance: A person with the link can try the deployed app without access to the repository or local files. The demonstration is explicitly an offline replay unless a genuine live pipeline is built and validated.

## Phase 8: Report and Walkthrough [Required]

- [ ] **Phase 8 complete:** Three submission links are accessible to anyone with the link and are ready for the assignment portal.

- [ ] **8.1 Write the feature spec and architecture:** Explain the property-owner value, 2-3 key requirements, the pipeline, storage, alerting, simulated telemetry, and retrieval. Include a simple diagram and describe the difference between observation, inference, and alert.
- [ ] **8.2 Document experiments and results:** Present actual baseline/alternative results, dataset permissions, annotations, hardware, runtime and API-cost measurements where available, false positives, missed detections, and tradeoffs. Describe limitations and avoid presenting speculative findings as measured facts.
- [ ] **8.3 Explain the process:** Record how AI tools were used, which decisions and changes the candidate made, what was tested, and what was learned. Include the caption prompt's uncertainty and identity safeguards. Describe a realistic scale path, including ingest queues, partitioning, storage and retention, while distinguishing it from the prototype.
- [ ] **8.4 Record the walkthrough:** Make a 5-8 minute screen recording in the candidate's own voice, roughly 80% demonstrating the running app and 20% showing the development process, prompts, and reasoning. Demonstrate evidence, alerts, search, limitations, and any implemented Q&A or summary.
- [ ] **8.5 Verify and submit links:** Check the deployed app, report sharing permissions, and video sharing permissions in a fresh browser session. Submit all three links through the assignment portal; a repository link is not a substitute for the deployed app.

Acceptance: The report, app, and walkthrough agree about what was actually implemented and tested; the report and recording do not claim simulated telemetry, uncertain identity, or offline playback as real-world ground truth or live monitoring.

## Beyond the Assignment [Future]

- [ ] Evaluate drone and camera calibration, moving-view compensation, and ground-coordinate localization on appropriate data.
- [ ] Evaluate privacy, access controls, retention policies, audit trails, and human review before operational deployment.
- [ ] Explore asynchronous ingest, per-dock queues, durable storage, monitoring, recovery, and scalability tests using measured workloads.
- [ ] Investigate cross-camera/long-gap re-identification and semantic search only with suitable data, consent, labeled evaluation, and explicit uncertainty.

## Progress Notes

Add an entry after completing each subphase:

```text
Date / subphase:
Input / run ID / configuration:
Changes and decision:
Tests and measured results:
Artifacts:
Limitations / next action:
```

### 2026-12-10: Verified VisDrone Runs and Accuracy Suite (In Progress)

- **Inputs / configuration:** All seven VisDrone2019 MOT validation sequences at their original resolution, sampled every sixth frame (about 5 per second at an assumed 30 fps). The split was fixed before any results were seen: 086, 137, 182, 305 for development and 117, 268, 339 held out. Scoring is class-aware greedy matching at IoU 0.5; people merge pedestrian and people; car, truck and bus are scored; vans, motorbikes and ignored regions are not. This is not the official VisDrone metric.
- **Changes and decision:** `backend/visdrone_suite.py` caches raw detections and camera motion once, tunes per-class thresholds on development data, and evaluates all configurations with ablations. The original pipeline (YOLO11m, 0.25, confirmed ByteTrack tracks) dropped first sightings and missed most small aerial objects. The final configuration combines:
  - The VisDrone-trained detector for vehicles and people.
  - YOLO11m for people and side-on cars.
  - Cross-class duplicate suppression.
  - Native-resolution tiled cars on frames at least 2560 px wide.
  - Tracking used only for identity. Detections are never filtered by track. Tracks are shifted by the drone motion estimated between samples, and association uses IoU only.

  `backend/visdrone_runs.py` turns each sequence into a dashboard run with a browser video, per-frame ground truth, verdicts and miss causes, captions, motion-compensated activities, camera-motion telemetry, and an optional crowd rule (25 or more people).
- **Post-hoc revisions:** The first locked configuration regressed on held-out 4K sequence 268. Inspection showed distant, side-on cars from a forward-looking camera rather than a pure resolution problem. Tiling alone moved its car recall only from 0.13 to 0.16. Car sources were then revised on development data. A built run showed 1,113 IDs for about 50 people; development data then chose motion compensation and IoU-only association, and turned off the per-track class vote. Held-out numbers after these revisions are post-hoc.
- **Measured results:** [Suite report](data/outputs/benchmarks/visdrone-mot-val-suite_s6.json).

| Configuration | Development F1 | Held-out F1 (P / R) | Held-out IDF1 |
| --- | --- | --- | --- |
| Original pipeline | 0.502 | 0.356 (0.867 / 0.224) | 0.218 |
| First locked configuration | 0.735 | 0.561 (0.718 / 0.460) | 0.202 |
| Final | 0.744 | 0.587 (0.697 / 0.507) | 0.402 |
| Final without large-frame tiling | 0.743 | 0.590 | — |
| Final without motion compensation | 0.744 | 0.587 | 0.265 |

- **Per held-out sequence (original pipeline to final):**
  - 117 (night intersection): 0.357 to 0.651.
  - 268 (4K highway): 0.228 to 0.288. Its people are about 21 px wide and nearly all missed.
  - 339 (sunset road): 0.490 to 0.728.
- **Limitations / next action:** Precision fell from 0.87 to 0.70 because recall more than doubled; the remaining false positives are mostly loose boxes on crowded people. Buses appear only in development sequence 305, so bus accuracy is untested on held-out data. ID switches rose with coverage (231 to 730 held-out). Battery, altitude and clock are simulated; only camera motion is measured. Next: a detector fine-tuned for oblique views and small people, evaluated on a fresh split. No roadmap boxes were changed.

### 2026-12-10: Text Scenario Suite, Curation and Playback Fixes (In Progress)

- **Inputs / configuration:** Four simulated text scenarios in `data/inputs/scenarios/`, processed with `backend/rules/text_scenario.yaml` (night 22:00-06:00, 120 s dwell, 150 s continuity gap, restricted warehouse/server room/pool, after-hours vehicle alert escalating at three night visits, 20% battery). Each file declares its expected alerts.
- **Changes and decision:** Added restricted-zone, after-hours vehicle and repeated-visit rules (off unless configured, so video profiles are unchanged), activity extraction from descriptions, evidence-based visit counting (a new visit needs observed absence or a stated arrival), and a shared analysis module that produces each run's report, summary and answers. The dashboard gained an Analysis report view. Hid non-essential runs through `data/outputs/featured_runs.json` instead of deleting them, because these notes link to their artifacts.
- **Measured results:** All four scenarios met their declared expectations with no unexpected alerts.

| Scenario | Frames | Objects remembered | Alerts (time) |
| --- | --- | --- | --- |
| Property day | 18 | 4; Blue Ford F150 counted as 2 visits | possible loitering at main gate (00:01, evidence 23:59-00:01); low battery 19% (00:25) |
| Night perimeter breach | 11 | 2; person activities climbing, carrying box | after-hours vehicle (22:11); possible loitering at back fence (22:15); restricted-zone entry at warehouse (22:16) |
| Repeat night vehicle | 12 | 2; Dark grey sedan counted as 3 visits | after-hours vehicle (00:55); repeated after-hours visits (01:31, evidence 00:55-01:31); low battery 19% (01:33) |
| Daytime deliveries (control) | 15 | 6; White courier van counted as 3 visits | none |

- **Export fix:** Every stored annotated export and the VisDrone review source were MPEG-4 Part 2 (`FMP4`), which Chrome and Edge do not decode. New exports use H.264 through Windows Media Foundation, and frame-for-frame H.264 copies were made for the three featured video runs; originals are kept. In headless Edge, all three featured video runs played both source and export (1280x804 export, no player errors).
- **Checks:** 91 backend tests passed, including every scenario file's expectations. An automated Edge pass over all seven curated runs exercised the run selector, overview, filters, alert and timeline seeking, entity history, suggested questions, event log, frame index, search presets, analysis report and evidence links, with no console errors and no horizontal overflow at 390 px.
- **Limitations / next action:** Scenario text, telemetry and labels are synthetic; repeat visits match identical wording, not visual identity. The H.264 copies are 2-3 times larger than the originals. Real-video runs still raise no alerts because they have no property zones. Next, derive descriptions and activity from the video model so these rules apply to real footage. No roadmap boxes were changed.

### 2026-12-10: Object History Increment (In Progress)

- **Input / run:** Existing `47902-452168399-medium_yolo11m_1280_c025` run, 200 ms sampling, 1280-pixel YOLO11m and simulated scenario time; no new model inference.
- **Changes and decision:** Added run-scoped provisional entity summaries and paginated observation history, with event and frame links and a selected-entity overlay. Kept the existing dashboard design and treated IDs as uncertain associations rather than verified identity.
- **Checks:** Four API tests passed, including run isolation and pagination; all 77 backend tests passed. Frontend production build passed. Browser checks on the selected run verified 63 car observations for E1, paging, timestamp seeking, and mobile canvas alignment.
- **Artifacts:** API and tests in `backend/api/main.py` and `tests/test_api.py`; dashboard in `frontend/src/App.jsx` and `frontend/src/styles.css`.
- **Limitations / next action:** Observation history is not proof of continuous presence; only the first 100 associated events are shown. Existing source overlays can lag and the player still loads all detections. Add bounded time-windowed retrieval and validate security rules with suitable permitted footage or explicitly labeled simulation before claiming risk-assessment readiness. No roadmap boxes were changed.

### 2026-12-09: Initial Video Trials (In Progress)

- **Inputs:** Inspected first and last frames of nine newly supplied clips. Most show roads and vehicles rather than a fixed property with people. Source/license and public-sharing permission are not yet documented. No frames were sent to an external API.
- **Moving-camera trial:** `47902-452168399_medium.mp4`, 1920x1080, 29.97 fps, approximately 14.28 seconds. SHA-256: `88dbb090c540296ab330fd8b7a0476ee2f6959402a4e0ab67afa0d2c976d8ff9`. Run `47902-452168399-medium_yolo11n_1280`: YOLO11n, 1280-pixel inference, 200 ms sampling, default 0.25 confidence, simulated daytime clock, no zones. Indexed 428 frames; analyzed 72; recorded 18 car observations and no alerts. The moving camera makes fixed image-space zones unreliable.
- **Stable overhead trial:** `139809-773444533_medium.mp4`, 1280x720, 23.976 fps, approximately 30.28 seconds. SHA-256: `fa22f0588e0b2f5fadfccbd952348396a7a21373404b838fbaf0490a6fdb85db`. Run `139809-773444533-medium_yolo11n_1280`, with the same model, image size and sampling: indexed 726 frames, analyzed 146, and recorded no detections or alerts, despite visible vehicles.
- **Model probe:** On the overhead clip's first five seconds, YOLO11n recorded zero tracked observations and YOLOv8n recorded one at the existing threshold. This was an exploratory, unannotated comparison with unequal warmup conditions, not an accuracy or speed ranking. The saved report is in `data/outputs/benchmarks/139809-773444533-medium_1280_20261209-222019.json`.
- **Visual investigation:** The moving-camera export showed a car without a box in sampled frames 0 and 210. Unfiltered YOLO11n raw output on those frames included `cell phone` and `boat` predictions, respectively; the box-level attribution to the car was not confirmed. Raw YOLO11n predictions on three checked overhead frames had no in-scope objects at 0.25 confidence. These observations do not establish full-video accuracy.
- **Evaluation tooling:** Added a class/IoU evaluator for reviewed, source-hash-matched frames and a three-frame AI-assisted provisional car annotation. The provisional run produced one match and two misses at IoU 0.5. The labels require independent human review; three frames are not representative and are not a validated accuracy measurement. The report is `data/outputs/runs/47902-452168399-medium_yolo11n_1280/evaluation-provisional-with-provenance.json`.
- **Artifacts and next action:** Both run folders contain an indexed database, annotated video, and JSON report. Obtain permitted property-security footage with people and an appropriate viewpoint, confirm license and duration, review and expand the labels, and assess tracking and alert rules before marking these subphases complete.

### 2026-12-09: Parameter Trials (In Progress)

**Method:** Two previously supplied clips were run through the full offline pipeline using YOLO11n/YOLO11m, image sizes 640/1280, confidence thresholds 0.10/0.25/0.50, and a 200 ms sampling interval. Each row is a separate fresh-process run with a simulated daytime start and no zones. Every run indexed the full clip and produced a separate database, silent annotated video, JSON report, and evaluation. Stored counts are detector-plus-tracker observations, not unique objects. Changing detector confidence can also change tracking associations.

**Environment:** Windows 11, Python 3.15.2, PyTorch 2.15.0+cpu, Ultralytics 8.4.230, OpenCV 4.14.0.94, and `lap` 0.5.14; CUDA unavailable. SHA-256 values for the roundabout and moving-camera source files are recorded in the previous entry. Weight SHA-256: YOLO11n `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`; YOLO11m `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95`. Sources and weights matched these hashes after testing.

**Roundabout:** Each run indexed 519 frames and analyzed 87. The last column compares the same five AI-reviewed frames with provisional truck-negative labels, not the entire video; no true truck examples were labeled, so truck recall cannot be measured.

| Model / image size / confidence | Full-run car / truck observations | Provisional truck false positives on 5 frames | Artifacts |
| --- | --- | --- | --- |
| YOLO11n / 640 / 0.25 | 59 / 0 | 0 | [video](data/outputs/runs/168811-839864556_yolo11n_640_c025/annotated.mp4), [evaluation](data/outputs/runs/168811-839864556_yolo11n_640_c025/evaluation-168811-839864556-truck-negative-provisio.json) |
| YOLO11n / 1280 / 0.10 | 373 / 53 | 5 | [video](data/outputs/runs/168811-839864556_yolo11n_1280_c010/annotated.mp4), [evaluation](data/outputs/runs/168811-839864556_yolo11n_1280_c010/evaluation-168811-839864556-truck-negative-provisio.json) |
| YOLO11n / 1280 / 0.25 | 338 / 32 | 4 | [video](data/outputs/runs/168811-839864556_yolo11n_1280_c025/annotated.mp4), [evaluation](data/outputs/runs/168811-839864556_yolo11n_1280_c025/evaluation-168811-839864556-truck-negative-provisio.json) |
| YOLO11n / 1280 / 0.50 | 189 / 0 | 0 | [video](data/outputs/runs/168811-839864556_yolo11n_1280_c050/annotated.mp4), [evaluation](data/outputs/runs/168811-839864556_yolo11n_1280_c050/evaluation-168811-839864556-truck-negative-provisio.json) |
| YOLO11m / 1280 / 0.25 | 858 / 0 | 0 | [video](data/outputs/runs/168811-839864556_yolo11m_1280_c025/annotated.mp4), [evaluation](data/outputs/runs/168811-839864556_yolo11m_1280_c025/evaluation-168811-839864556-truck-negative-provisio.json) |

The 0.10 nano run also recorded two bus observations and the medium run recorded one. The medium-model first-frame preview appears to label a bicycle road marking as a car: eliminating the observed truck false positive did not eliminate all apparent false positives. Car accuracy was not measured on this clip.

**Moving-camera clip:** Each run indexed 428 frames and analyzed 72. The last column compares the same three AI-assisted approximate car labels at IoU 0.5. They represent a tiny sample of one apparent vehicle, not three distinct vehicles; independent human review is required.

| Model / image size / confidence | Full-run car / truck observations | Provisional car matches / misses on 3 frames | Artifacts |
| --- | --- | --- | --- |
| YOLO11n / 640 / 0.25 | 19 / 0 | 1 / 2 | [video](data/outputs/runs/47902-452168399-medium_yolo11n_640_c025/annotated.mp4), [evaluation](data/outputs/runs/47902-452168399-medium_yolo11n_640_c025/evaluation-47902-452168399-medium-provisional.json) |
| YOLO11n / 1280 / 0.10 | 22 / 6 | 1 / 2 | [video](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c010/annotated.mp4), [evaluation](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c010/evaluation-47902-452168399-medium-provisional.json) |
| YOLO11n / 1280 / 0.25 | 18 / 0 | 1 / 2 | [video](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c025/annotated.mp4), [evaluation](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c025/evaluation-47902-452168399-medium-provisional.json) |
| YOLO11n / 1280 / 0.50 | 6 / 0 | 1 / 2 | [video](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c050/annotated.mp4), [evaluation](data/outputs/runs/47902-452168399-medium_yolo11n_1280_c050/evaluation-47902-452168399-medium-provisional.json) |
| YOLO11m / 1280 / 0.25 | 63 / 2 | 3 / 0 | [video](data/outputs/runs/47902-452168399-medium_yolo11m_1280_c025/annotated.mp4), [evaluation](data/outputs/runs/47902-452168399-medium_yolo11m_1280_c025/evaluation-47902-452168399-medium-provisional.json) |

The 640-pixel run also recorded one bus observation; the low-confidence run recorded two person observations. Those extra-class detections have not been independently reviewed. A larger count is not evidence of greater precision or recall.

**Exploratory runtime:** Separate single fresh-process tests on the first five seconds, using 1280 pixels, 0.25 confidence, and 25 sampled frames per clip, took 10.25 s (nano) versus 27.70 s (medium) for the roundabout and 8.07 s versus 24.99 s for the moving clip. Times include decoding and the first tracking call but exclude initial model construction; they are single runs with uncontrolled system load/cache effects, not a production or deployment benchmark. Reports: [roundabout nano](data/outputs/benchmarks/168811-839864556_yolo11n_1280_c025_5s_20261209.json), [roundabout medium](data/outputs/benchmarks/168811-839864556_yolo11m_1280_c025_5s_20261209.json), [moving nano](data/outputs/benchmarks/47902-452168399-medium_yolo11n_1280_c025_5s_20261209.json), and [moving medium](data/outputs/benchmarks/47902-452168399-medium_yolo11m_1280_c025_5s_20261209.json).

**Decision / limitations:** YOLO11m is a promising candidate for the visible moving-clip car and did not output the observed roundabout truck label, but it is slower in these CPU samples and produced another apparent false positive. A 0.50 threshold suppressed that truck label for YOLO11n while reducing recorded car observations. Do not select automatic profiles or claim improved accuracy from these limited, non-independent annotations. Next, independently review/expand labels with true trucks and cars, evaluate person footage, and compare misses, false positives and tracking continuity before choosing settings.

### 2026-12-10: VisDrone Baselines (In Progress)

**Inputs and method:** Used the supplied VisDrone2019 DET training images and MOT validation sequences locally, without training or uploading images. Twelve DET images were selected with seed `20261210`; image and annotation hashes were verified identical across all DET reports. All models used 1280-pixel inference and 0.25 confidence. Matching uses IoU 0.5 and a simplified ignore policy, not the official VisDrone AP evaluator: categories 1 and 2 are merged as person, car/truck/bus are mapped directly, motor is mapped to motorcycle for DET, and van/other unsupported classes and ignored regions are unscored. Predictions overlapping ignored regions by at least 50% of their own area are suppressed only when they have no valid target match. Sampled process RSS is not a guaranteed peak.

**DET results:** The 12 training images contain 356 scored car boxes and 164 scored person boxes. These are exploratory frame-level counts, not unique objects or independent test-set results. The aerial model's training set may overlap these images.

| Detector | Car TP / FP / FN | Person TP / FP / FN | Wall seconds | Sampled RSS MiB | Report |
| --- | --- | --- | --- | --- | --- |
| YOLO11n whole frame | 92 / 18 / 264 | 42 / 15 / 122 | 7.34 | 480.9 | [report](data/outputs/benchmarks/visdrone-det-train_yolo11n_1280_c025_seed20261210_n12.json) |
| YOLO11m whole frame | 112 / 11 / 244 | 62 / 11 / 102 | 15.41 | 803.7 | [report](data/outputs/benchmarks/visdrone-det-train_yolo11m_1280_c025_seed20261210_n12.json) |
| VisDrone-labeled YOLOv8n whole frame | 288 / 39 / 68 | 61 / 22 / 103 | 8.31 | 475.4 | [report](data/outputs/benchmarks/visdrone-det-train_yolov8n-aerial_1280_c025_seed20261210_n12.json) |
| YOLO11n, 640-pixel tiles, 20% overlap | 166 / 62 / 190 | 67 / 35 / 97 | 23.59 | 521.5 | [report](data/outputs/benchmarks/visdrone-det-train_yolo11n_tiled640_1280_c025_seed20261210_n12.json) |

Tile results use SAHI class-aware IoU-0.5 NMS and do not include an additional whole-frame pass. At 1280-pixel whole-frame scaling, the median labeled person and car widths in this sample were approximately 13.7 and 24.7 pixels. Timing is one CPU run per configuration, includes decoding, hashing and first inference warmup, and excludes model construction; it is not a production speed benchmark. Timing and sampled RSS may vary with system load and do not establish peak memory.

**MOT validation diagnostic:** Compared the first 60 original frames of `uav0000268_05773_v` against its annotations. One raw detection set per frame was supplied to both ByteTrack and BoT-SORT; default BoT-SORT used sparse optical-flow camera compensation with ReID disabled. With YOLO11m, the raw detector matched 143/447 labeled car observations and 4/60 labeled person observations under the diagnostic mapping. ByteTrack recorded 144 matches, 363 misses, 0 ID switches, 9 fragmentations, and IDF1 0.442; BoT-SORT recorded 141 matches, 366 misses, 0 switches, 6 fragmentations, and IDF1 0.435. These numbers include correlated frames of the same objects and are not official VisDrone MOT results. Zero switches in a short, low-recall sample does not establish stable identity tracking. [Tracker report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolo11m-1280-c025-n60.json); [raw detection report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolo11m-raw-rescore-n60-v2.json).

The aerial model on the identical 60 frames produced 91/447 raw car matches and 2/60 person matches; ByteTrack recorded 86 matches, 421 misses, 109 false positives, 15 fragmentations, and IDF1 0.245 under the same custom mapping. Independence of this MOT segment from the checkpoint's training data is not verified. [Tracker report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolov8n-aerial-1280-c025-n60.json); [raw detection report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolov8n-aerial-raw-rescore-n60-v2.json).

**Tiled MOT diagnostic:** On the same first 12 original MOT frames and annotations, whole-frame YOLO11n matched 12/72 car observations with 7 car false positives; tiled YOLO11n matched 48/72 with 31 car false positives. One-process wall time including decoding, hashing, both trackers and first-call warmup was 8.39 s whole-frame versus 99.18 s tiled; model construction is excluded. This short CPU test indicates a substantial cost/false-positive tradeoff, not a general speed ranking. [Whole-frame report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolo11n-whole-1280-c025-n12.json); [tiled report](data/outputs/benchmarks/visdrone-mot-uav0000268-yolo11n-tiled640-1280-c025-n12.json).

**Review clip and existing pipeline:** Converted the first 60 images into a silent lossy MP4V clip with an explicitly assumed 30 fps; original frame 1 maps to video frame 0. The existing YOLO11m/ByteTrack pipeline indexed and analyzed all 60 frames. [Review video](data/inputs/videos/VisDrone-uav0000268-frames1-60-assumed30fps.mp4), [frame mapping](data/outputs/benchmarks/visdrone-mot-uav0000268-frames1-60-video-mapping.json), [annotated export](data/outputs/runs/VisDrone-uav0000268-frames1-60_yolo11m_1280_c025/annotated.mp4), and [pipeline evaluation](data/outputs/benchmarks/visdrone-mot-uav0000268-video-yolo11m-bytetrack-n60.json). The pipeline evaluation scored tracker IDs against original annotations, but the encoded video differs from the original images, and the original source hash was not stored in the pipeline database at ingestion.

**Model provenance and next action:** The candidate [mshamrai/yolov8n-visdrone](https://huggingface.co/mshamrai/yolov8n-visdrone) model card lists ten aerial classes, OpenRAIL, and Ultralytics 8.0.43. The downloaded checkpoint was pinned to SHA-256 `e5f2685462a10a24e05bd6e5db33e11eb46e0113c96b3440db61483d70831a60` and loaded using PyTorch restricted loading with a narrow allowlist. The card does not establish the exact train/validation provenance needed for a leakage-free comparison. The official VisDrone toolkit describes its code as research-only; dataset, checkpoint, Ultralytics, and deployment rights must each be checked separately. Do not deploy the candidate yet. Next obtain a genuinely held-out DET set and representative permitted property footage, validate labels and tracking on multiple sequences, and review false positives before selecting any model or fine-tuning.