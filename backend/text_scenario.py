import argparse
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from backend.analysis import OBJECT_WORDS, build_report
from backend.paths import run_database, safe_stem
from backend.rules.engine import RuleEngine
from backend.store.index import FrameIndex

LINE = re.compile(
    r"Time\s+(?P<time>\d{1,2}:\d{2}(?::\d{2})?)\s*,\s*(?P<telemetry>[^|]+)\|\s*"
    r"Frame\s+(?P<frame>\d+)\s*:\s*(?P<description>.+)",
    re.IGNORECASE,
)
PERSON_EXTRA = ("courier", "driver", "worker", "gardener", "resident", "contractor", "child")
EMPTY = {"no activity", "empty", "nothing", "clear", "none"}
LEADING = {"a", "an", "the", "same"}
STATES = {"parked", "stopped", "seen", "spotted", "observed", "again", "is", "are"}
NOUN_ING = {"building", "clothing", "ceiling", "awning", "railing"}
PASSIVE = {"parked", "standing", "idling", "waiting", "stopped", "seen", "spotted", "observed", "again"}
ARRIVALS = {"entering", "arriving", "returning"}
PREPOSITIONS = r"(?:at|near|by|in|inside|outside|towards|to|from|on|into|over|along|beside)"
TRAILING = {"at", "near", "by", "in", "inside", "outside", "towards", "to", "from", "on", "into", "over", "along", "beside", "and", "with"}


def parse_scenario(text):
    start = None
    frames = []
    previous = None
    metadata = {}
    for line_number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, separator, value = line[1:].partition(":")
            key, value = key.strip().lower(), value.strip()
            if not separator:
                continue
            if key == "start":
                start = datetime.fromisoformat(value)
                if start.tzinfo is None:
                    raise ValueError("Scenario start must include a timezone")
            elif key in ("title", "purpose"):
                metadata[key] = value
            elif key == "expect-alerts" and value.lower() == "none":
                metadata["expect_alerts"] = []
            elif key == "expect-alert":
                kind, _, zone = value.partition("@")
                metadata.setdefault("expect_alerts", []).append({"type": kind.strip(), "zone": zone.strip().lower() or None})
            continue
        if start is None:
            raise ValueError("Scenario needs a '# start: <ISO-8601 with timezone>' header before frames")
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError(f"Line {line_number}: expected 'Time HH:MM[:SS], location: ... | Frame N: description'")
        parts = [int(part) for part in match["time"].split(":")] + [0]
        clock = start.replace(hour=parts[0], minute=parts[1], second=parts[2], microsecond=0)
        floor = previous["time"] if previous else start
        while clock < floor:
            clock += timedelta(days=1)
        telemetry = {}
        for item in match["telemetry"].split(","):
            key, separator, value = item.partition(":")
            if separator:
                telemetry[key.strip().lower()] = value.strip()
        if not telemetry.get("location"):
            raise ValueError(f"Line {line_number}: telemetry needs a location")
        battery = float(telemetry.get("battery", previous["battery"] if previous else 100))
        altitude = float(telemetry.get("altitude", previous["altitude"] if previous else 0))
        if not 0 <= battery <= 100 or altitude < 0:
            raise ValueError(f"Line {line_number}: battery must be 0-100 and altitude nonnegative")
        number = int(match["frame"])
        if previous and number <= previous["frame_number"]:
            raise ValueError(f"Line {line_number}: frame numbers must increase")
        previous = {"frame_number": number, "time": clock, "timestamp_ms": int((clock - start).total_seconds() * 1000),
                    "location": telemetry["location"].lower(), "battery": battery, "altitude": altitude,
                    "description": match["description"].strip()}
        frames.append(previous)
    if not frames:
        raise ValueError("Scenario contains no frames")
    return start, frames, metadata


def _object_type(word):
    word = word.lower().strip(",.")
    return next((kind for kind, names in OBJECT_WORDS.items() if word in names), None)


def describe_objects(description, zones, fallback_zone):
    if description.strip(" .").lower() in EMPTY:
        return []
    objects = []
    for clause in re.split(r"\s*(?:;|\band\b)\s*", description, flags=re.IGNORECASE):
        clause = clause.strip(" .")
        zone = next((name for name in sorted(zones, key=len, reverse=True) if re.search(rf"\b{re.escape(name)}\b", clause, re.IGNORECASE)), None)
        if zone:
            clause = re.sub(rf"\s*\b{PREPOSITIONS}?\s*(?:the\s+)?{re.escape(zone)}\b", "", clause, flags=re.IGNORECASE)
        tokens = clause.split()
        while tokens and tokens[0].lower() in LEADING:
            tokens.pop(0)
        # Core class words win over role words, so "courier van" is a vehicle and a lone "courier" is a person.
        noun = next((index for index, token in enumerate(tokens) if _object_type(token)), None)
        object_type = _object_type(tokens[noun]) if noun is not None else None
        if noun is None:
            noun = next((index for index, token in enumerate(tokens) if token.lower().strip(",.") in PERSON_EXTRA), None)
            object_type = "person" if noun is not None else None
        if noun is None:
            continue
        cut = next((index for index in range(noun + 1, len(tokens))
                    if tokens[index].lower() in STATES or (tokens[index].lower().endswith("ing") and len(tokens[index]) > 4
                                                            and tokens[index].lower() not in NOUN_ING)), len(tokens))
        label, activity = tokens[:cut], tokens[cut:]
        while label and label[-1].lower() in TRAILING:
            label.pop()
        while activity and activity[-1].lower() in TRAILING:
            activity.pop()
        objects.append({"label": " ".join(label), "object_type": object_type, "zone": zone or fallback_zone,
                        "activity": " ".join(activity).lower() or None})
    return objects


def _night(config, moment):
    return moment.hour >= config["night_start_hour"] or moment.hour < config["night_end_hour"]


def process_scenario(index, run_id, source_path, start, frames, config):
    engine = RuleEngine(config)
    max_gap = config["max_observation_gap_seconds"] * 1000
    zones = {frame["location"] for frame in frames}
    entities = {}
    connection = index.connection
    with connection:
        connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", (run_id, str(source_path), 0, start.isoformat()))
        for frame in frames:
            timestamp_ms, clock, night = frame["timestamp_ms"], frame["time"].strftime("%H:%M"), _night(config, frame["time"])
            frame_id = index.add_frame(run_id, frame["frame_number"], timestamp_ms, frame["time"].isoformat(), commit=False)
            connection.execute("UPDATE frames SET caption = ?, analyzed = 1 WHERE id = ?", (frame["description"], frame_id))
            connection.execute("INSERT INTO telemetry (frame_id, battery_percent, altitude_m, source, location) VALUES (?, ?, ?, ?, ?)",
                               (frame_id, frame["battery"], frame["altitude"], "simulated text", frame["location"]))
            detections, repeats, seen = [], {}, set()
            for item in describe_objects(frame["description"], zones, frame["location"]):
                key = " ".join(item["label"].lower().split())
                repeats[key] = repeats.get(key, 0) + 1
                key = key if repeats[key] == 1 else f"{key} #{repeats[key]}"
                seen.add(key)
                label, zone, activity = item["label"][0].upper() + item["label"][1:], item["zone"], item["activity"]
                notable = activity if activity and activity not in PASSIVE else None
                state = entities.get(key)
                event_type = None
                if state is None:
                    state = entities[key] = {"entity_id": len(entities) + 1, "zone": zone, "last_ms": timestamp_ms, "visits": 1,
                                             "night_visits": int(night), "absent": False, "activity": None}
                    connection.execute("INSERT INTO entities (video_id, entity_id, object_type, first_seen_ms, last_seen_ms, visit_count, label) VALUES (?, ?, ?, ?, ?, 1, ?)",
                                       (run_id, state["entity_id"], item["object_type"], timestamp_ms, timestamp_ms, label))
                    event_type, message = "first_sighting", f"{label} spotted{' ' + notable if notable else ''} at {zone}, {clock}."
                elif timestamp_ms - state["last_ms"] > max_gap and (state["absent"] or activity in ARRIVALS):
                    # A new visit needs confirmed absence (the drone saw the zone empty) or an explicit arrival, not just a coverage gap.
                    state["visits"] += 1
                    state["night_visits"] += int(night)
                    event_type, message = "zone_entry", f"{label} entered {zone} again (visit {state['visits']}), {clock}."
                elif zone != state["zone"]:
                    event_type, message = "zone_entry", f"{label} moved to {zone}{' ' + notable if notable else ''}, {clock}."
                elif timestamp_ms - state["last_ms"] > max_gap:
                    event_type, message = "seen_again", (f"{label} seen again at {zone} after {round((timestamp_ms - state['last_ms']) / 60000)} min unobserved"
                                                           f"{f' ({notable})' if notable else ''}, {clock}.")
                elif notable and notable != state["activity"]:
                    event_type, message = "activity", f"{label} {notable} at {zone}, {clock}."
                if event_type:
                    connection.execute("INSERT INTO events (frame_id, object_type, track_id, zone, message, entity_id, event_type) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                       (frame_id, item["object_type"], state["entity_id"], zone, message, state["entity_id"], event_type))
                connection.execute("UPDATE entities SET last_seen_ms = ?, visit_count = ? WHERE video_id = ? AND entity_id = ?",
                                   (timestamp_ms, state["visits"], run_id, state["entity_id"]))
                state.update(last_ms=timestamp_ms, zone=zone, absent=False, activity=notable)
                detections.append({"object_type": item["object_type"], "track_id": state["entity_id"], "entity_id": state["entity_id"],
                                   "zone": zone, "label": label, "activity": activity, "visit_count": state["night_visits"]})
            for key, state in entities.items():
                if key not in seen and state["zone"] == frame["location"]:
                    state["absent"] = True
            connection.executemany(
                "INSERT INTO detections (frame_id, object_type, track_id, confidence, x1, y1, x2, y2, zone, entity_id, activity) VALUES (?, ?, ?, 1.0, 0, 0, 0, 0, ?, ?, ?)",
                [(frame_id, item["object_type"], item["track_id"], item["zone"], item["entity_id"], item["activity"]) for item in detections])
            labels = {item["entity_id"]: item["label"] for item in detections}
            for alert in engine.evaluate(timestamp_ms, frame["time"], detections, {"battery_percent": frame["battery"]}):
                name, zone = labels.get(alert["entity_id"]), alert["zone"]
                if alert["type"] == "possible_loitering":
                    seconds = (timestamp_ms - alert["first_seen_ms"]) // 1000
                    alert["message"] = (f"{name} loitering near {zone}, {clock}: observed for {seconds} s "
                                        "during restricted hours; continuity between sparse frames is not confirmed.")
                elif alert["type"] == "restricted_zone_entry":
                    alert["message"] = f"{name} entered restricted zone {zone}, {clock}."
                elif alert["type"] == "after_hours_vehicle":
                    alert["message"] = f"{name} at {zone} during restricted hours, {clock}."
                elif alert["type"] == "repeated_after_hours_visits":
                    visits = next(item["visit_count"] for item in detections if item["entity_id"] == alert["entity_id"])
                    alert["message"] = (f"{name} returned {visits} times during restricted hours (latest at {zone}, {clock}); "
                                        "matched by description, not verified identity.")
                elif alert["type"] == "low_battery":
                    alert["message"] = f"Simulated battery low ({frame['battery']:.0f}%) at {frame['location']}, {clock}."
                connection.execute("INSERT INTO alerts (frame_id, type, severity, zone, track_id, first_seen_ms, message, entity_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                   (frame_id, alert["type"], alert["severity"], zone, alert["track_id"], alert["first_seen_ms"], alert["message"], alert["entity_id"]))
    return len(frames)


def main():
    parser = argparse.ArgumentParser(description="Index a simulated text scenario of drone frames and telemetry, then write its analysis report.")
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--run-id", help="Default: <scenario-filename>_text")
    parser.add_argument("--rules", type=Path, default=Path("backend/rules/text_scenario.yaml"))
    args = parser.parse_args()
    run_id = args.run_id or f"{safe_stem(args.scenario)}_text"
    try:
        database = run_database(run_id)
        start, frames, metadata = parse_scenario(args.scenario.read_text(encoding="utf-8"))
    except ValueError as error:
        parser.error(str(error))
    config = yaml.safe_load(args.rules.read_text(encoding="utf-8"))
    report_path = database.parent / "report.json"
    if database.exists() or report_path.exists():
        parser.error(f"Run '{run_id}' already exists in {database.parent}; pass a different --run-id")
    database.parent.mkdir(parents=True, exist_ok=True)
    index = FrameIndex(database)
    try:
        count = process_scenario(index, run_id, args.scenario.resolve(), start, frames, config)
        scenario = {**metadata, "source": args.scenario.name, "rules": config}
        report = build_report(index.connection, run_id, scenario)
    finally:
        index.close()
    report_path.write_text(json.dumps({"scenario": scenario, "note": "Simulated text frames and telemetry.", "analysis": report}, indent=2) + "\n", encoding="utf-8")
    status = "" if report["validation"] is None else f"; expectations {'met' if report['validation']['passed'] else 'NOT met'}"
    print(f"Indexed {count} text frames for run '{run_id}' with {len(report['alerts'])} alert(s){status}. Report: {report_path}")


if __name__ == "__main__":
    main()
