import json
import logging
import re
import sqlite3
from pathlib import Path, PureWindowsPath
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from backend.analysis import answer_question, build_report, fallback_answer, summarize
from backend.paths import BROWSER_VIDEOS_DIR, FEATURED_RUNS, ROOT, RUNS_DIR, SCENARIOS_DIR, VIDEOS_DIR, run_dir
from backend.rules.engine import RECOMMENDATIONS

app = FastAPI(title="Drone Security Analyst API", version="0.2.0")
FRONTEND_DIST = ROOT / "frontend" / "dist"
logger = logging.getLogger(__name__)


def _database(run_id: str) -> Path:
    try:
        path = run_dir(run_id) / "analysis.db"
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Run not found") from error
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Run not found")
    return path.resolve()


def _connect(run_id: str):
    connection = sqlite3.connect(_database(run_id).as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _has_column(connection, table, column):
    return any(row["name"] == column for row in connection.execute(f"PRAGMA table_info({table})"))


def _label_sql(connection):
    return "(SELECT label FROM entities e WHERE e.video_id=f.video_id AND e.entity_id=d.entity_id)" if _has_column(connection, "entities", "label") else "NULL"


def _confined(path: Path, root: Path):
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(root.resolve()) and resolved.is_file() else None


def _approved_asset(run_id: str, source_path: str, asset: str) -> Path:
    if asset == "annotated":
        folder = run_dir(run_id)
        found = _confined(folder / "annotated-h264.mp4", RUNS_DIR) or _confined(folder / "annotated.mp4", RUNS_DIR)
    elif asset in ("source", "scenario"):
        root = VIDEOS_DIR if asset == "source" else SCENARIOS_DIR
        # Databases store the absolute path from the processing machine; fall back to the same filename under the approved folder.
        name = PureWindowsPath(source_path).name
        browser_copy = _confined(BROWSER_VIDEOS_DIR / name, BROWSER_VIDEOS_DIR) if asset == "source" else None
        found = browser_copy or _confined(Path(source_path), root) or _confined(root / name, root)
    else:
        raise HTTPException(status_code=422, detail="asset must be 'source' or 'annotated'")
    if found is None:
        raise HTTPException(status_code=404, detail="Video asset not found")
    return found


def _featured():
    if not FEATURED_RUNS.is_file():
        return None
    return {item["id"]: item for item in json.loads(FEATURED_RUNS.read_text(encoding="utf-8"))}


def _report_file(run_id: str) -> dict:
    path = run_dir(run_id) / "report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _run_summary(run_id: str, featured: dict | None = None) -> dict:
    connection = _connect(run_id)
    try:
        video = connection.execute("SELECT id, source_path, fps, scenario_start FROM videos WHERE id=?", (run_id,)).fetchone()
        if video is None:
            raise HTTPException(status_code=404, detail="Run metadata not found")
        frame = connection.execute("SELECT COUNT(*) AS indexed, SUM(analyzed) AS analyzed, MAX(timestamp_ms) AS duration_ms FROM frames WHERE video_id=?", (run_id,)).fetchone()
        detections = connection.execute(
            "SELECT d.object_type, COUNT(*) AS observations, COUNT(DISTINCT d.entity_id) AS provisional_entities "
            "FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? GROUP BY d.object_type ORDER BY d.object_type", (run_id,)
        ).fetchall()
        event_count = connection.execute("SELECT COUNT(*) FROM events e JOIN frames f ON f.id=e.frame_id WHERE f.video_id=?", (run_id,)).fetchone()[0]
        alert_count = connection.execute("SELECT COUNT(*) FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=?", (run_id,)).fetchone()[0]
        kind = "text" if video["fps"] == 0 else "video"
        report = _report_file(run_id)
        featured = featured if featured is not None else (_featured() or {}).get(run_id, {})
        try:
            _approved_asset(run_id, video["source_path"], "scenario" if kind == "text" else "source")
            has_source = True
        except HTTPException:
            has_source = False
        try:
            has_annotated = kind == "video" and bool(_approved_asset(run_id, video["source_path"], "annotated"))
        except HTTPException:
            has_annotated = False
        info = connection.execute("SELECT width, height FROM video_info WHERE video_id=?", (run_id,)).fetchone() if _has_column(connection, "video_info", "width") else None
        has_ground_truth = _has_column(connection, "ground_truth", "matched") and connection.execute(
            "SELECT EXISTS(SELECT 1 FROM ground_truth g JOIN frames f ON f.id=g.frame_id WHERE f.video_id=?)", (run_id,)).fetchone()[0] == 1
        return {
            "id": run_id, "kind": kind, "title": featured.get("title") or report.get("scenario", {}).get("title") or run_id,
            "description": featured.get("description") or report.get("scenario", {}).get("purpose"),
            "source_name": PureWindowsPath(video["source_path"]).name, "has_source": has_source, "fps": video["fps"],
            "scenario_start": video["scenario_start"], "duration_ms": frame["duration_ms"] or 0,
            "indexed_frames": frame["indexed"] or 0, "analyzed_frames": frame["analyzed"] or 0,
            "detections": [dict(row) for row in detections], "event_count": event_count,
            "alert_count": alert_count, "notes": report.get("note", "Stored model outputs; review provenance."),
            "has_annotated_video": has_annotated, "summary": summarize(connection, run_id),
            "width": info["width"] if info else None, "height": info["height"] if info else None, "has_ground_truth": has_ground_truth,
        }
    finally:
        connection.close()


def _validate_query(limit: int, offset: int = 0):
    if not 1 <= limit <= 500 or offset < 0:
        raise HTTPException(status_code=422, detail="limit must be 1..500 and offset must be nonnegative")


def _validate_time(start_ms: int | None, end_ms: int | None):
    if (start_ms is not None and start_ms < 0) or (end_ms is not None and end_ms < 0):
        raise HTTPException(status_code=422, detail="timestamps must be nonnegative")
    if start_ms is not None and end_ms is not None and start_ms > end_ms:
        raise HTTPException(status_code=422, detail="start_ms must not exceed end_ms")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/runs")
def list_runs():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    featured = _featured()
    if featured is None:
        candidates = [(folder.name, None) for folder in sorted(RUNS_DIR.iterdir(), key=lambda item: item.name, reverse=True) if folder.is_dir()]
    else:
        candidates = list(featured.items())
    results = []
    for run_id, entry in candidates:
        try:
            if not (run_dir(run_id) / "analysis.db").is_file():
                continue
            results.append(_run_summary(run_id, entry))
        except (ValueError, sqlite3.Error) as error:
            raise HTTPException(status_code=500, detail=f"Unable to read run {run_id}") from error
    return {"runs": results, "curated": featured is not None}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    try:
        return _run_summary(run_id)
    except sqlite3.Error as error:
        raise HTTPException(status_code=500, detail="Unable to read run database") from error


@app.get("/api/runs/{run_id}/report")
def get_report(run_id: str):
    connection = _connect(run_id)
    try:
        stored = _report_file(run_id)
        scenario = stored.get("scenario", {})
        entry = (_featured() or {}).get(run_id, {})
        if entry.get("title"):
            scenario = {**scenario, "title": entry["title"], "purpose": scenario.get("purpose") or entry.get("description")}
        return build_report(connection, run_id, scenario)
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Run metadata not found") from error
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/detections")
def list_detections(run_id: str, object_type: str | None = None, start_ms: int | None = None,
                    end_ms: int | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                    offset: Annotated[int, Query(ge=0)] = 0):
    _validate_query(limit, offset)
    _validate_time(start_ms, end_ms)
    clauses, params = ["f.video_id=?"], [run_id]
    if object_type:
        clauses.append("d.object_type=? COLLATE NOCASE")
        params.append(object_type)
    if start_ms is not None:
        clauses.append("f.timestamp_ms>=?")
        params.append(start_ms)
    if end_ms is not None:
        clauses.append("f.timestamp_ms<=?")
        params.append(end_ms)
    where = " AND ".join(clauses)
    connection = _connect(run_id)
    try:
        total = connection.execute(f"SELECT COUNT(*) FROM detections d JOIN frames f ON f.id=d.frame_id WHERE {where}", params).fetchone()[0]
        extra = "".join(f",d.{column}" if _has_column(connection, "detections", column) else f",NULL AS {column}" for column in ("activity", "verdict"))
        rows = connection.execute(
            f"SELECT d.id,d.object_type,d.track_id,d.entity_id,d.confidence,d.x1,d.y1,d.x2,d.y2,d.zone{extra},"
            "f.frame_number,f.timestamp_ms,f.scenario_time FROM detections d JOIN frames f ON f.id=d.frame_id "
            f"WHERE {where} ORDER BY f.frame_number,d.id LIMIT ? OFFSET ?", [*params, limit, offset]
        ).fetchall()
        return {"total": total, "limit": limit, "offset": offset, "detections": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/frames")
def list_frames(run_id: str, object_type: str | None = None, start_ms: int | None = None,
                end_ms: int | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                offset: Annotated[int, Query(ge=0)] = 0):
    _validate_time(start_ms, end_ms)
    clauses, params = ["f.video_id=?"], [run_id]
    if object_type:
        clauses.append("EXISTS (SELECT 1 FROM detections d WHERE d.frame_id=f.id AND d.object_type=? COLLATE NOCASE)")
        params.append(object_type)
    if start_ms is not None:
        clauses.append("f.timestamp_ms>=?")
        params.append(start_ms)
    if end_ms is not None:
        clauses.append("f.timestamp_ms<=?")
        params.append(end_ms)
    where = " AND ".join(clauses)
    connection = _connect(run_id)
    try:
        total = connection.execute(f"SELECT COUNT(*) FROM frames f WHERE {where}", params).fetchone()[0]
        location = "t.location" if _has_column(connection, "telemetry", "location") else "NULL"
        motion = "t.motion" if _has_column(connection, "telemetry", "motion") else "NULL"
        truth = ("(SELECT COUNT(*) FROM ground_truth g WHERE g.frame_id=f.id) AS truth_total,"
                 "(SELECT SUM(1 - g.matched) FROM ground_truth g WHERE g.frame_id=f.id) AS truth_missed,"
                 "(SELECT SUM(d.verdict LIKE 'fp:%') FROM detections d WHERE d.frame_id=f.id) AS false_positives,"
                 if _has_column(connection, "ground_truth", "matched") else "NULL AS truth_total,NULL AS truth_missed,NULL AS false_positives,")
        label = "COALESCE(e.label, d.object_type)" if _has_column(connection, "entities", "label") else "d.object_type"
        rows = connection.execute(
            f"SELECT f.id,f.frame_number,f.timestamp_ms,f.scenario_time,f.analyzed,f.caption,{location} AS location,{motion} AS motion,{truth}"
            "t.battery_percent,t.altitude_m,t.source AS telemetry_source,"
            f"(SELECT GROUP_CONCAT({label}, ', ') FROM detections d LEFT JOIN entities e ON e.video_id=f.video_id AND e.entity_id=d.entity_id WHERE d.frame_id=f.id) AS objects,"
            "(SELECT COUNT(*) FROM alerts a WHERE a.frame_id=f.id) AS alert_count "
            f"FROM frames f LEFT JOIN telemetry t ON t.frame_id=f.id WHERE {where} ORDER BY f.frame_number LIMIT ? OFFSET ?",
            [*params, limit, offset]
        ).fetchall()
        frames = [{key: row[key] for key in row.keys() if key != "id"} for row in rows]
        return {"total": total, "limit": limit, "offset": offset, "frames": frames}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/ground_truth")
def list_ground_truth(run_id: str, start_ms: int | None = None, end_ms: int | None = None,
                      limit: Annotated[int, Query(ge=1, le=500)] = 100, offset: Annotated[int, Query(ge=0)] = 0):
    _validate_time(start_ms, end_ms)
    clauses, params = ["f.video_id=?"], [run_id]
    if start_ms is not None:
        clauses.append("f.timestamp_ms>=?")
        params.append(start_ms)
    if end_ms is not None:
        clauses.append("f.timestamp_ms<=?")
        params.append(end_ms)
    where = " AND ".join(clauses)
    connection = _connect(run_id)
    try:
        if not _has_column(connection, "ground_truth", "matched"):
            return {"total": 0, "limit": limit, "offset": offset, "ground_truth": []}
        total = connection.execute(f"SELECT COUNT(*) FROM ground_truth g JOIN frames f ON f.id=g.frame_id WHERE {where}", params).fetchone()[0]
        rows = connection.execute(
            "SELECT g.id,g.object_type,g.track_id,g.x1,g.y1,g.x2,g.y2,g.matched,g.cause,f.frame_number,f.timestamp_ms "
            f"FROM ground_truth g JOIN frames f ON f.id=g.frame_id WHERE {where} ORDER BY f.frame_number,g.id LIMIT ? OFFSET ?",
            [*params, limit, offset]).fetchall()
        return {"total": total, "limit": limit, "offset": offset, "ground_truth": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/entities")
def list_entities(run_id: str, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                  offset: Annotated[int, Query(ge=0)] = 0):
    connection = _connect(run_id)
    try:
        total = connection.execute(
            "SELECT COUNT(DISTINCT d.entity_id) FROM detections d JOIN frames f ON f.id=d.frame_id "
            "WHERE f.video_id=? AND d.entity_id IS NOT NULL", (run_id,)
        ).fetchone()[0]
        rows = connection.execute(
            "SELECT d.entity_id, MIN(d.object_type) AS object_type, COUNT(*) AS observations, "
            "MIN(f.timestamp_ms) AS first_seen_ms, MAX(f.timestamp_ms) AS last_seen_ms, "
            f"{_label_sql(connection)} AS label "
            "FROM detections d JOIN frames f ON f.id=d.frame_id "
            "WHERE f.video_id=? AND d.entity_id IS NOT NULL GROUP BY d.entity_id "
            "ORDER BY first_seen_ms, d.entity_id LIMIT ? OFFSET ?", (run_id, limit, offset)
        ).fetchall()
        return {"total": total, "limit": limit, "offset": offset, "entities": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/entities/{entity_id}")
def get_entity(run_id: str, entity_id: int, limit: Annotated[int, Query(ge=1, le=100)] = 30,
               offset: Annotated[int, Query(ge=0)] = 0):
    connection = _connect(run_id)
    try:
        summary = connection.execute(
            "SELECT d.entity_id, MIN(d.object_type) AS object_type, COUNT(*) AS observations, "
            "MIN(f.timestamp_ms) AS first_seen_ms, MAX(f.timestamp_ms) AS last_seen_ms, "
            f"{_label_sql(connection)} AS label "
            "FROM detections d JOIN frames f ON f.id=d.frame_id "
            "WHERE f.video_id=? AND d.entity_id=? GROUP BY d.entity_id", (run_id, entity_id)
        ).fetchone()
        if summary is None:
            raise HTTPException(status_code=404, detail="Entity not found")
        observations = connection.execute(
            "SELECT d.id,d.object_type,d.track_id,d.confidence,d.zone,f.frame_number,f.timestamp_ms "
            "FROM detections d JOIN frames f ON f.id=d.frame_id "
            "WHERE f.video_id=? AND d.entity_id=? ORDER BY f.frame_number,d.id LIMIT ? OFFSET ?",
            (run_id, entity_id, limit, offset)
        ).fetchall()
        event_total = connection.execute(
            "SELECT COUNT(*) FROM events e JOIN frames f ON f.id=e.frame_id "
            "WHERE f.video_id=? AND e.entity_id=?", (run_id, entity_id)
        ).fetchone()[0]
        events = connection.execute(
            "SELECT e.id,e.event_type,e.zone,e.message,f.frame_number,f.timestamp_ms "
            "FROM events e JOIN frames f ON f.id=e.frame_id WHERE f.video_id=? AND e.entity_id=? "
            "ORDER BY f.frame_number,e.id LIMIT 100", (run_id, entity_id)
        ).fetchall()
        return {"entity": dict(summary), "observations": [dict(row) for row in observations],
                "limit": limit, "offset": offset, "event_total": event_total,
                "events": [dict(row) for row in events]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/events")
def list_events(run_id: str, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                offset: Annotated[int, Query(ge=0)] = 0):
    _validate_query(limit, offset)
    connection = _connect(run_id)
    try:
        total = connection.execute("SELECT COUNT(*) FROM events e JOIN frames f ON f.id=e.frame_id WHERE f.video_id=?", (run_id,)).fetchone()[0]
        rows = connection.execute(
            "SELECT e.id,e.event_type,e.object_type,e.track_id,e.entity_id,e.zone,e.message,f.frame_number,f.timestamp_ms,f.scenario_time "
            "FROM events e JOIN frames f ON f.id=e.frame_id WHERE f.video_id=? ORDER BY f.frame_number,e.id LIMIT ? OFFSET ?", (run_id, limit, offset)
        ).fetchall()
        return {"total": total, "limit": limit, "offset": offset, "events": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/alerts")
def list_alerts(run_id: str, limit: Annotated[int, Query(ge=1, le=500)] = 100,
                offset: Annotated[int, Query(ge=0)] = 0):
    _validate_query(limit, offset)
    connection = _connect(run_id)
    try:
        total = connection.execute("SELECT COUNT(*) FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=?", (run_id,)).fetchone()[0]
        rows = connection.execute(
            "SELECT a.id,a.type,a.severity,a.zone,a.track_id,a.entity_id,a.first_seen_ms,a.message,f.frame_number,f.timestamp_ms,f.scenario_time "
            "FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=? ORDER BY f.frame_number,a.id LIMIT ? OFFSET ?", (run_id, limit, offset)
        ).fetchall()
        return {"total": total, "limit": limit, "offset": offset,
                "alerts": [{**dict(row), "recommendation": RECOMMENDATIONS.get(row["type"], "Review the linked evidence frames.")} for row in rows]}
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/search")
def search_run(run_id: str, q: Annotated[str, Query(min_length=1, max_length=120)],
               start_ms: int | None = None, end_ms: int | None = None,
               limit: Annotated[int, Query(ge=1, le=100)] = 30):
    _validate_time(start_ms, end_ms)
    term = q.strip()
    if not term:
        raise HTTPException(status_code=422, detail="Search query must not be blank")
    connection = _connect(run_id)
    try:
        classes = {row[0].lower() for row in connection.execute("SELECT DISTINCT object_type FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=?", (run_id,))}
        words = {word.rstrip("s") for word in re.findall(r"[a-z]+", term.lower())}
        matched = term.lower() if term.lower() in classes else next((name for name in sorted(classes) if name in words), None)
        if matched:
            clauses, params = ["f.video_id=?", "d.object_type=? COLLATE NOCASE"], [run_id, matched]
            if start_ms is not None:
                clauses.append("f.timestamp_ms>=?")
                params.append(start_ms)
            if end_ms is not None:
                clauses.append("f.timestamp_ms<=?")
                params.append(end_ms)
            rows = connection.execute(
                "SELECT f.frame_number,f.timestamp_ms,f.scenario_time,d.object_type,d.entity_id,d.track_id,d.confidence,d.zone,"
                f"{_label_sql(connection)} AS label "
                "FROM detections d JOIN frames f ON f.id=d.frame_id WHERE " + " AND ".join(clauses) + " ORDER BY f.frame_number LIMIT ?",
                [*params, limit]
            ).fetchall()
            return {"query": term, "kind": "object", "results": [{**dict(row), "message": f"{row['label'] or row['object_type'].capitalize()} observed" + (f" at {row['zone']}" if row["zone"] else "")} for row in rows]}
        rows = connection.execute(
            "SELECT e.event_type,e.object_type,e.entity_id,e.zone,e.message,f.frame_number,f.timestamp_ms,f.scenario_time "
            "FROM events e JOIN frames f ON f.id=e.frame_id WHERE f.video_id=? AND e.message LIKE ? "
            "AND (? IS NULL OR f.timestamp_ms>=?) AND (? IS NULL OR f.timestamp_ms<=?) ORDER BY f.frame_number LIMIT ?",
            (run_id, f"%{term}%", start_ms, start_ms, end_ms, end_ms, limit)
        ).fetchall()
        return {"query": term, "kind": "event", "results": [dict(row) for row in rows]}
    finally:
        connection.close()


@app.post("/api/runs/{run_id}/ask")
async def ask_run(run_id: str, request: Request):
    payload = await request.json()
    question = payload.get("question") if isinstance(payload, dict) else None
    if not isinstance(question, str) or not question.strip() or len(question) > 500:
        raise HTTPException(status_code=422, detail="question must be a nonempty string up to 500 characters")
    connection = _connect(run_id)
    try:
        return answer_question(connection, run_id, question.strip())
    except ValueError as error:
        raise HTTPException(status_code=404, detail="Run metadata not found") from error
    except Exception:
        logger.exception("Answering failed for run %s; returning the default message", run_id)
        return fallback_answer(question.strip())
    finally:
        connection.close()


@app.get("/api/runs/{run_id}/video")
def stream_video(run_id: str, request: Request, asset: str = "source"):
    if asset not in ("source", "annotated"):
        raise HTTPException(status_code=422, detail="asset must be 'source' or 'annotated'")
    connection = _connect(run_id)
    try:
        video = connection.execute("SELECT source_path FROM videos WHERE id=?", (run_id,)).fetchone()
        if video is None:
            raise HTTPException(status_code=404, detail="Run video not found")
        path = _approved_asset(run_id, video["source_path"], asset)
    finally:
        connection.close()
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type="video/mp4", headers=headers)
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match or (not match.group(1) and not match.group(2)):
        return StreamingResponse(iter(()), status_code=416, headers={"Content-Range": f"bytes */{size}"})
    start = int(match.group(1)) if match.group(1) else max(0, size - int(match.group(2)))
    end = int(match.group(2)) + (start if not match.group(1) else 0) if match.group(2) else size - 1
    if start >= size or end < start:
        return StreamingResponse(iter(()), status_code=416, headers={"Content-Range": f"bytes */{size}"})
    end = min(end, size - 1)
    def chunks():
        with path.open("rb") as video_file:
            video_file.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = video_file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)})
    return StreamingResponse(chunks(), status_code=206, media_type="video/mp4", headers=headers)


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    if path.startswith("api/") or not FRONTEND_DIST.is_dir():
        raise HTTPException(status_code=404, detail="Not found")
    asset = (FRONTEND_DIST / path).resolve()
    if path and asset.is_relative_to(FRONTEND_DIST.resolve()) and asset.is_file():
        return FileResponse(asset)
    return FileResponse(FRONTEND_DIST / "index.html")
