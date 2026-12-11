# Drone Security Analyst (FIELDWATCH)

An offline AI analyst for drone security footage. It turns recorded drone video, or simulated text frames with telemetry, into a searchable record of who and what was seen, where and when. It raises explained alerts with a recommended response, and lets an operator check the detector against ground truth in a web dashboard.

The dashboard replays precomputed analyses; it is not a live drone feed. Battery, altitude and scenario clocks are simulated unless stated otherwise.

**More detail:** [Project report (PDF)](docs/Drone_Security_Analyst_Report.pdf) · [backend/README.md](backend/README.md) · [frontend/README.md](frontend/README.md) · [scopes_readme.md](scopes_readme.md) (work plan and full experiment log)

## Problem statement

A property owner with a docked patrol drone collects far more footage and telemetry than anyone can watch. The FlytBase assignment asked for a **Drone Security Analyst** agent that can:

| Capability | What it means here |
| --- | --- |
| Understand observations | Tie each frame to its time and telemetry (location, altitude, battery), from real video or simulated text. |
| Recognize objects and activity | Detect people and vehicles and describe what they do (parked, climbing, moving left). |
| Keep context and memory | Remember objects across a patrol, such as the same truck returning at night. |
| Assess risk and alert | Apply explicit rules (night loitering, restricted zones, repeat visits, low battery) with severity, reason and evidence. |
| Index and retrieve frames | Make every frame searchable by time and object, and link every answer back to frames. |

Deliverables were a deployed app, a written report and a short walkthrough.

## What the system does

- **Video pipeline:** indexes every decoded frame and detects and tracks people and vehicles on sampled frames (about 5 per second). It assigns provisional object IDs and image zones, runs the rules, and stores everything in one SQLite database per run.
- **Text-scenario mode:** parses brief-style lines such as `Time 22:15, location: back fence, battery: 91, altitude: 35 | Frame 6: person in black jacket climbing back fence` and feeds the same index and rules.
- **Verified real-video runs:** seven VisDrone2019 drone sequences. Every analyzed frame is checked box by box against the dataset's annotations, and drone motion is estimated from the video.
- **Dashboard:** video with detection overlays, an alert queue with recommended actions, event log, frame index, evidence search and object history. It also answers questions, shows an analysis report, and compares the model with ground truth as an overlay or side by side.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        V[Drone video]
        T[Text scenario<br/>frames + telemetry]
        D[VisDrone images<br/>+ annotations]
    end
    subgraph Offline["Offline analysis (Python CLI)"]
        P[Frame index + sampler<br/>YOLO + ByteTrack<br/>entities + zones]
        X[Description parser<br/>labels, zones, activities]
        S[Validation suite<br/>cached detections, tuning,<br/>camera motion, GT matching]
        R[Rule engine<br/>alerts + recommendations]
    end
    DB[(SQLite per run<br/>+ report.json)]
    API[FastAPI<br/>read-only JSON<br/>+ video byte ranges]
    UI[React dashboard]
    V --> P --> R
    T --> X --> R
    D --> S --> R
    R --> DB --> API --> UI
```

- **Observation, interpretation and decision are stored separately.** Detections record what the model saw. Events record first sightings, zone entries and activity changes. Alerts record the rule, severity, recommendation and evidence frames.
- **One SQLite file and one `report.json` per run.** The API opens databases read-only and needs no ML libraries, so the server image stays small.
- **Deterministic, grounded answers.** Summaries and questions are answered from stored records, not by an LLM, so every answer can cite frames.
- **Uncertainty stays visible.** IDs are provisional associations and simulated data is labelled. "No alert" is never presented as "nothing happened".

## How the project evolved

1. **Baseline pipeline.** Built the OpenCV frame index with YOLO11n and ByteTrack every 200 ms. Added polygon zones, YAML rules, SQLite storage and an annotated video export.
2. **Footage gap.** The supplied clips showed roads and traffic, not a property with people at a gate, so property rules could never fire. Added the brief's text-simulation mode: four scripted patrols, each declaring the alerts it should (or should not) raise, checked by tests.
3. **Model and parameter trials.** Compared YOLO11n and YOLO11m at 640 and 1280 px and three confidence thresholds on two clips. YOLO11n at 640 px missed almost everything seen from altitude, and low thresholds invented trucks. Chose YOLO11m at 1280 px for the generic video runs.
4. **Measuring accuracy.** Counts cannot show accuracy, and hand labels were too few. Moved to VisDrone2019 (annotated drone video) and fixed a split of 4 development and 3 held-out sequences before tuning. Built a cached suite so each setting change is scored in seconds.
5. **Accuracy and tracking fixes** (table below), each chosen on development data.
6. **Delivery.** Added the FastAPI and React dashboard, analysis report, H.264 video, curated run list, Docker image and ground-truth comparison views. Checked the dashboard with automated browser runs in Microsoft Edge.

### Difficulties and how they were handled

| Difficulty | Cause | Fix | Effect |
| --- | --- | --- | --- |
| No property scenario in the footage | Supplied clips were traffic scenes | Text-scenario mode with expected-alert tests | 4/4 scenarios meet expectations, including a no-alert control |
| Small people and cars missed | COCO-trained model on downscaled aerial frames, where people are about 10-20 px | VisDrone-trained detector for vehicles and people, YOLO11m for people, per-class thresholds | Held-out recall 0.22 to 0.51 |
| First sightings dropped | ByteTrack reports only confirmed tracks | Tracking used for identity only; every detection is kept | Filtering by track had cut development recall from 0.67 to 0.47 |
| False truck and bus labels, double boxes | One vehicle labelled both car and truck; low thresholds | Cross-class duplicate suppression; bus threshold 0.75 | No false buses on held-out sequences |
| Held-out 4K highway got worse | Forward-looking camera shows distant cars side-on; the overhead-trained model misses them even at full resolution | YOLO11m cars added; full-resolution tiles on frames at least 2560 px wide | Sequence 268 F1 0.19 to 0.29 |
| IDs fragmented (1,113 IDs for about 50 people) | Drone moves between samples; ByteTrack's score fusion starves low-confidence boxes | Tracks shifted by estimated camera motion (ORB + RANSAC); association on box overlap only | Held-out IDF1 0.20 to 0.40; ID switches 1,428 to 730 |
| Videos would not play in Chrome or Edge | OpenCV's default MPEG-4 Part 2 codec | H.264 through Windows Media Foundation | All runs play in Edge |
| Risk of tuning on the test set | Repeated iteration | Fixed split; post-hoc revisions labelled in the report | Held-out numbers carry an explicit caveat |

## Results

### Text scenarios (simulated frames and telemetry)

| Scenario | What it tests | Alerts raised (all as declared) |
| --- | --- | --- |
| `demo-property-day` | Repeat truck visit, daytime staff, midnight loiterer, draining battery | possible loitering at main gate (00:01); low battery (00:25) |
| `night-perimeter-breach` | Escalation from an unknown parked car to fence loitering, climbing and warehouse entry | after-hours vehicle (22:11); possible loitering (22:15); restricted-zone entry at warehouse (22:16) |
| `night-vehicle-recon` | The same sedan returns three times at night while the battery drains | after-hours vehicle (00:55); repeated after-hours visits (01:31); low battery (01:33) |
| `daytime-deliveries` | Negative control: courier van three times, staff and contractors on site | none |

### VisDrone real drone video against ground truth

Diagnostic scores on every sixth frame, class-aware matching at IoU 0.5. "Original" is the first pipeline: YOLO11m, 0.25 confidence, confirmed tracks only.

| Score | Original | Final |
| --- | --- | --- |
| Development F1 (precision / recall) | 0.502 (0.899 / 0.348) | 0.744 (0.751 / 0.738) |
| Held-out F1 (precision / recall) | 0.356 (0.867 / 0.224) | 0.587 (0.697 / 0.507) |
| Held-out IDF1 (mostly tracked / mostly lost) | 0.218 (10 / 161) | 0.402 (78 / 66) |

| Sequence | Scene | Split | F1 original to final |
| --- | --- | --- | --- |
| 086 | Crowd at basketball courts | development | 0.53 to 0.73 |
| 137 | Busy crossroads | development | 0.56 to 0.82 |
| 182 | Shopping street | development | 0.49 to 0.62 |
| 305 | Top-down junction with buses | development | 0.04 to 0.75 |
| 117 | Night intersection | held-out | 0.36 to 0.65 |
| 268 | 4K forward-looking highway | held-out | 0.23 to 0.29 |
| 339 | Road at sunset | held-out | 0.49 to 0.73 |

Precision fell because recall more than doubled. ID switches rose (231 to 730 held-out) because many more objects are tracked. Some settings were revised after inspecting held-out sequence 268 and a built run. Each revision was chosen on development data, but those held-out numbers are post-hoc. These are not official VisDrone scores, and the VisDrone-trained checkpoint's independence from these sequences is unverified.

## Tech stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.15 locally (3.12 in the server image); JavaScript (ES modules) |
| Video and vision | OpenCV 4.14 (decoding, ORB features, RANSAC, H.264 writing), Ultralytics 8.4 (YOLO inference, ByteTrack), SAHI (tiling experiments) |
| Evaluation | Custom IoU matcher with error causes; motmetrics (IDF1, MOTA) |
| Storage | SQLite, one database per run, plus JSON reports |
| Rules | Python rule engine with YAML profiles (PyYAML) |
| API | FastAPI, Uvicorn |
| Frontend | React 19, Vite 6, lucide-react icons, HTML5 video and Canvas 2D overlays |
| Optional | OpenAI Python SDK for opt-in frame captions |
| Testing | Python unittest (99 tests); scripted Playwright checks in Microsoft Edge |
| Deployment | Multi-stage Dockerfile (Node 22 build, then `python:3.12-slim`) |

## Models

| Model | Trained on | Used for | Notes |
| --- | --- | --- | --- |
| `yolo11n.pt` | COCO | Default video pipeline and quick trials | Fastest; misses small aerial objects |
| `yolo11m.pt` | COCO | Generic video runs at 1280 px; people and side-on cars in the VisDrone runs | About 0.5-0.9 s per frame on CPU at 1280 px |
| `yolov8n-visdrone-mshamrai-28ca510.pt` | VisDrone | Aerial people, cars, trucks and buses; full-resolution tiles on large frames | About 0.1 s per frame at 1280 px. SHA-256 pinned and loaded with restricted unpickling. OpenRAIL licence per its model card |
| ByteTrack (Ultralytics) | - | Identity across samples | Camera-motion compensation added for the VisDrone runs |
| `yolov8n.pt`, `yolov8m.pt` | COCO | Runtime benchmark only | Not used in the dashboard runs |

Weights live in `models/` and are not committed. Ultralytics downloads COCO weights there on first use. The VisDrone checkpoint must be downloaded from the [mshamrai/yolov8n-visdrone](https://huggingface.co/mshamrai/yolov8n-visdrone) model card and saved under the name above; its SHA-256 is checked before loading. Timings are from one CPU-only Windows machine (Intel Core Ultra 7) and are indicative only.

## Getting started

Tested on Windows 11 with PowerShell, Python 3.15 and Node.js 22, on CPU only. Footage, datasets and model weights are not included.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend; npm.cmd install; cd ..
```

`requirements.txt` installs both `requirements-server.txt` (API only) and `requirements-pipeline.txt` (video and ML stack).

**Run the dashboard** (single port, serves the built frontend and the API):

```powershell
cd frontend; npm.cmd run build; cd ..
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. For hot reload during development, keep the API running and start `npm.cmd run dev` in `frontend/`; Vite proxies `/api` to port 8000. The runs shown, their order and titles come from `data/outputs/featured_runs.json`.

**Run the tests:**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Analyze your own data:**

```powershell
# Real video: index every frame, detect and track every 200 ms, apply rules (zones are optional)
.\.venv\Scripts\python.exe -m backend.run_pipeline data/inputs/videos/clip.mp4 --start "2026-01-01T23:55:00+00:00" --weights yolo11m.pt --imgsz 1280 --zones data/inputs/zones/example.json

# Query the frame index and export an annotated video for that run
.\.venv\Scripts\python.exe -m backend.query --video-id clip_yolo11m_1280 --object person
.\.venv\Scripts\python.exe -m backend.export_video --video-id clip_yolo11m_1280

# Simulated text patrol
.\.venv\Scripts\python.exe -m backend.text_scenario data/inputs/scenarios/night-perimeter-breach.txt
```

Run IDs default to `<video-filename>_<model>_<imgsz>`; existing runs are never overwritten.

**Reproduce the VisDrone runs** (needs `data/inputs/VisDrone2019-MOT-val/`):

```powershell
$dataset = "data/inputs/VisDrone2019-MOT-val/VisDrone2019-MOT-val"
.\.venv\Scripts\python.exe -m backend.visdrone_suite $dataset --sources aerial-1280 aerial-1280-tiled yolo11m-1280   # cache detections and camera motion
.\.venv\Scripts\python.exe -m backend.visdrone_suite $dataset --step tune       # per-class thresholds, development sequences only
.\.venv\Scripts\python.exe -m backend.visdrone_suite $dataset --step evaluate   # data/outputs/benchmarks/visdrone-mot-val-suite_s6.json
.\.venv\Scripts\python.exe -m backend.visdrone_runs $dataset                    # videos, databases and reports for the dashboard
```

**Publish to GitHub and deploy:**

The repository includes the 13 curated demo runs and their videos (about 360 MB; the largest file is 63 MB), so a host that builds the `Dockerfile` from GitHub works with no extra upload step. Datasets, model weights, caches, build output and other experiments are git-ignored.

```powershell
git init
git add .
git commit -m "Drone Security Analyst"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

Then create a Docker web service from the repository on any host that builds Dockerfiles (for example Render, Railway or Fly.io). The image builds the dashboard and serves it with the API on `$PORT` (default 8000); use `/api/health` as the health check. The server needs only `requirements-server.txt`, not the ML stack. To test the image locally:

```powershell
docker build -t drone-security-analyst .
docker run --rm -p 8000:8000 drone-security-analyst
```

Notes before publishing:

- GitHub warns about files over 50 MB (three demo videos) but accepts them; the hard limit is 100 MB.
- There is no authentication, so deploy demo data only.
- Before making the repository public, confirm you may redistribute the demo clips and VisDrone-derived videos and annotations; otherwise keep it private.

## Repository layout

```text
backend/                  analysis pipeline, rules, SQLite store, API   (see backend/README.md)
frontend/                 React + Vite dashboard                        (see frontend/README.md)
tests/                    unittest suite
models/                   YOLO weights (not committed)
data/inputs/              demo videos, text scenarios, zones, annotations (datasets not committed)
data/outputs/runs/        one folder per run: analysis.db, report.json, optional annotated video
data/outputs/benchmarks/  evaluation reports (detection caches not committed)
Dockerfile                single-port deployment image
scopes_readme.md          work plan and detailed experiment log
```

## Limitations

- Offline replay only: no live drone link, upload flow or authentication.
- Battery, altitude and scenario clocks are simulated. Only camera motion on the VisDrone runs is measured from video.
- Object IDs are tracker associations, not verified identities. In text mode, repeat visits match identical wording.
- Real-video runs have no calibrated property zones, so zone and dwell rules fire only in text scenarios. The VisDrone runs use a crowd rule instead.
- Detection is still weak for very small people and distant, oblique vehicles (VisDrone 268 F1 0.29). Buses appear in only one development sequence.
- Questions are answered by deterministic retrieval for known question types, not by free-form reasoning.
- Timestamps come from the reported FPS, so variable-frame-rate footage would need presentation timestamps.
- The player loads all detections for a run; long videos would need time-windowed loading.
