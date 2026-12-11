# Frontend

A single-page React dashboard that replays stored analysis runs. All data comes from the backend API; nothing is computed or sent elsewhere in the browser. Setup is in the [main README](../README.md).

## Tech stack

| Purpose | Technology |
| --- | --- |
| UI | React 19 (function components and hooks; no state library or router) |
| Build and dev server | Vite 6 with `@vitejs/plugin-react` |
| Icons | lucide-react |
| Video and overlays | HTML5 `<video>`, Canvas 2D, `requestVideoFrameCallback` |
| Styling | One plain CSS file, responsive down to 390 px wide |
| Data | `fetch` against `/api` |

## Files

```text
index.html         page shell
vite.config.js     React plugin; dev proxy for /api (API_TARGET, default http://127.0.0.1:8000)
src/main.jsx       mounts <App />
src/App.jsx        all components and views
src/styles.css     layout, theme and responsive rules
dist/              production build, served by the FastAPI app
```

## Commands

Run these from `frontend/`:

```powershell
npm.cmd install        # install dependencies
npm.cmd run dev        # dev server with hot reload; start the API on port 8000 first
npm.cmd run build      # production build into dist/
npm.cmd run preview    # serve the production build locally
```

To point the dev server at another API, set `$env:API_TARGET = "http://127.0.0.1:8002"` before `npm.cmd run dev`.

## Views

| View | What it shows |
| --- | --- |
| **Overview** | Summary metrics, a one-sentence run summary, and the video with overlays and an event timeline. Alongside it are object history, run intelligence, the alert queue and questions. Below are recent evidence and object filters. Text runs show the simulated patrol feed instead of a video. |
| **Event log** | Every stored event with time, frame, class, zone and entity; clicking seeks the video |
| **Frame index** | Paged frames with captions, location, camera motion, battery, altitude, ground-truth counts and objects; filter by class |
| **Evidence search** | Search by object class or event text, optionally limited to a time range |
| **Analysis report** | Coverage, alerts with recommended actions and evidence frames, remembered objects, zones and telemetry. Also the rules applied, the scenario check, the ground-truth check and limitations. It can be downloaded as JSON. |

## Main components (`App.jsx`)

| Component | Role |
| --- | --- |
| `App` | Run selection, data loading, video and overlay drawing, views |
| `EntityHistory` | Paged provisional objects and each object's observations and events; selecting one highlights it on the video |
| `FrameIndexView` | Paged frame table (also the patrol feed for text runs) |
| `ReportView` | Fetches and renders `/report` |
| `GroundTruthCheck` | Per-class precision, recall and F1 against the original pipeline, plus miss and false-positive causes |
| `EvidenceRow`, `Metric` | Small display components |

## How the video overlay works

- **Loading:** when a run is selected, the app loads its summary, all detections (paged 300 at a time), up to 500 events and up to 500 alerts.
- **Which boxes to draw:** on each video time update, the overlay takes the detections from the latest analyzed sample at or before the current time. It holds them for at most 500 ms, so boxes never come from a later frame.
- **Scaling:** boxes are stored in source-image pixels. They are scaled by the run's source `width` and `height` to the rendered video, which may be a downscaled copy (VisDrone runs are 960 px wide, but boxes come from frames up to 3840 px wide). The canvas matches device pixel ratio and is redrawn on resize.
- **Highlighting and filtering:** a selected object is highlighted and the others are dimmed. The class filter hides other classes.
- **Ground-truth comparison** (runs with ground truth only):
  - **Check vs truth** colours model boxes by verdict: correct, false positive with its cause, or not scored. Dataset boxes are drawn dashed, with missed objects in amber. A legend counts each kind for the current sample.
  - **Side by side** shows the model on the left. On the right, a second canvas copies the current video frame and draws only the ground truth, updated with `requestVideoFrameCallback` during playback. The video column takes the full width in this mode.
  - Ground-truth rows load on first use (paged 500 at a time).
- **Video source:** the video URL is built from the loaded run, so a text run never requests a video. The **Export** button switches to the annotated video when one exists.

## Questions

Question chips depend on the run, for example "How accurate was detection?" and "What was the camera doing?" for verified runs. Free text goes to `POST /api/runs/{id}/ask`. Answers are deterministic retrievals with evidence buttons that seek the video; the panel labels them as such. If the request fails, the panel shows a default message labelled "Default message" instead of an error, and the rest of the dashboard keeps working.

## Verification and limitations

There are no frontend unit tests. The dashboard was checked with scripted Playwright runs in Microsoft Edge across all curated runs. The checks covered video loading, overlays and the side-by-side view, questions, the frame index and report, with no console errors, no failed requests, and no horizontal overflow at 390 px.

- Each run's detections are all loaded up front, which suits short clips; long videos would need time-windowed loading.
- Views are component state, not URLs, so a view cannot be bookmarked.
- There is no authentication.
