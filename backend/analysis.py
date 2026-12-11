import re
from collections import Counter
from datetime import datetime, timedelta

from backend.rules.engine import RECOMMENDATIONS

OBJECT_WORDS = {
    "person": ("person", "people", "man", "woman", "intruder", "visitor", "guard", "individual"),
    "truck": ("truck", "pickup", "f150", "f-150", "lorry"),
    "bus": ("bus",),
    "motorcycle": ("motorcycle", "motorbike", "scooter"),
    "car": ("car", "sedan", "suv", "hatchback", "van"),
}
CLASS_WORDS = {name for names in OBJECT_WORDS.values() for name in names} | set(OBJECT_WORDS)
STOP_WORDS = {"the", "a", "an", "in", "on", "at", "of", "with", "and", "to", "is", "was", "were", "what", "when", "where",
              "who", "did", "does", "do", "how", "many", "any", "there", "this", "that", "video", "run", "for", "near",
              "by", "show", "all", "me", "seen", "see", "observed", "event", "events", "time", "times", "arrive", "leave"}
ALERT_WORDS = ("alert", "suspicious", "loiter", "incident", "intru", "threat", "risk", "danger", "emergenc", "breach")
TELEMETRY_WORDS = ("battery", "telemetry", "altitude", "route", "patrol path", "camera", "hover")
ACCURACY_WORDS = ("accura", "ground truth", "ground-truth", "precision", "recall", "missed", "false positive", "false detection", "verif")
FALLBACK_ANSWER = ("I couldn't answer that right now. The alerts, event log, frame index and analysis report for this run "
                   "are still available; please try again or pick a suggested question.")
SUMMARY_WORDS = ("summary", "summarize", "summarise", "what happened", "overview")


def has_column(connection, table, column):
    return any(row[1] == column for row in connection.execute(f"PRAGMA table_info({table})"))


def _words(text):
    return set(re.findall(r"[a-z0-9-]+", text.lower()))


def _video(connection, run_id):
    video = connection.execute("SELECT source_path, fps, scenario_start FROM videos WHERE id=?", (run_id,)).fetchone()
    if video is None:
        raise ValueError("Run not found")
    return video


def run_clock(connection, run_id):
    video = _video(connection, run_id)
    kind = "text" if video["fps"] == 0 else "video"
    start = datetime.fromisoformat(video["scenario_start"])

    def clock(milliseconds):
        if kind == "text":
            return (start + timedelta(milliseconds=milliseconds or 0)).strftime("%H:%M")
        seconds = (milliseconds or 0) // 1000
        return f"{seconds // 60:02d}:{seconds % 60:02d}"
    return kind, clock


def summarize(connection, run_id):
    kind, _ = run_clock(connection, run_id)
    duration = connection.execute("SELECT COALESCE(MAX(timestamp_ms), 0) FROM frames WHERE video_id=?", (run_id,)).fetchone()[0]
    labels = [row[0] for row in connection.execute(
        "SELECT label FROM entities WHERE video_id=? AND label IS NOT NULL ORDER BY first_seen_ms LIMIT 4", (run_id,))] if has_column(connection, "entities", "label") else []
    counts = connection.execute(
        "SELECT d.object_type, COUNT(*) FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? GROUP BY d.object_type ORDER BY d.object_type", (run_id,)).fetchall()
    seen = ", ".join(labels) if labels else ", ".join(f"{count} {name} observation{'s' if count != 1 else ''}" for name, count in counts)
    if kind == "video" and counts:
        # Tracker IDs on real video are provisional, so describe the scene by how many objects were visible at once.
        peaks = connection.execute(
            "SELECT object_type, MAX(n) FROM (SELECT d.frame_id, d.object_type, COUNT(*) AS n FROM detections d JOIN frames f ON f.id=d.frame_id "
            "WHERE f.video_id=? GROUP BY d.frame_id, d.object_type) GROUP BY object_type ORDER BY MAX(n) DESC", (run_id,)).fetchall()
        parts = [f"{count} {'people' if name == 'person' and count != 1 else name if count == 1 else name + 's'}" for name, count in peaks]
        seen = "up to " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + " in a single frame"
    alerts = connection.execute(
        "SELECT a.type, a.zone FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=? "
        "ORDER BY CASE a.severity WHEN 'high' THEN 0 ELSE 1 END, f.frame_number", (run_id,)).fetchall()
    seconds = round(duration / 1000)
    span = f"{seconds / 3600:.1f} hours" if seconds >= 7200 else f"{round(seconds / 60)} minutes" if seconds >= 120 else f"{seconds} seconds"
    source = "simulated text patrol" if kind == "text" else "recorded drone video"
    kinds = [row[0].replace("possible_", "possible ").replace("_", " ") + (f" at {row[1]}" if row[1] else "") for row in alerts[:3]]
    outcome = f"raised {len(alerts)} alert{'s' if len(alerts) != 1 else ''} ({'; '.join(kinds)}{'; ...' if len(alerts) > 3 else ''})" if alerts else "raised no rule-based alerts"
    return f"Across {span} of {source}, the agent recorded {seen or 'no objects'} and {outcome}."


def describe_rules(config):
    window = f"{config['night_start_hour']:02d}:00-{config['night_end_hour']:02d}:00"
    rules = [
        {"type": "possible_loitering", "severity": "high",
         "condition": f"Person observed in one zone for at least {config['loiter_seconds']} s during {window}, with no sighting gap above {config['max_observation_gap_seconds']} s."},
        {"type": "low_battery", "severity": "high", "condition": f"Simulated battery at or below {config['low_battery_percent']}%."},
    ]
    if config.get("restricted_zones"):
        rules.append({"type": "restricted_zone_entry", "severity": "high",
                      "condition": f"Person or vehicle observed in a restricted zone ({', '.join(config['restricted_zones'])}) at any time."})
    if config.get("after_hours_vehicles"):
        rules.append({"type": "after_hours_vehicle", "severity": "medium", "condition": f"Vehicle observed during {window}; raised once per vehicle."})
    if config.get("repeat_visit_threshold"):
        rules.append({"type": "repeated_after_hours_visits", "severity": "high",
                      "condition": f"Vehicle counted on {config['repeat_visit_threshold']} or more separate visits during {window}."})
    if config.get("crowd_threshold"):
        rules.append({"type": "crowd_gathering", "severity": "medium",
                      "condition": f"{config['crowd_threshold']} or more people detected in one frame; re-arms after the count falls below 80% of that."})
    return [{**rule, "recommendation": RECOMMENDATIONS[rule["type"]]} for rule in rules]


def _matches(alert, expected):
    return alert["type"] == expected["type"] and (not expected.get("zone") or alert["zone"] == expected["zone"])


def build_report(connection, run_id, scenario=None):
    scenario = scenario or {}
    video = _video(connection, run_id)
    kind, clock = run_clock(connection, run_id)
    label_sql = "e.label" if has_column(connection, "entities", "label") else "NULL"
    activity_sql = "GROUP_CONCAT(DISTINCT d.activity)" if has_column(connection, "detections", "activity") else "NULL"
    location_sql = "t.location" if has_column(connection, "telemetry", "location") else "NULL"
    motion_sql = "t.motion" if has_column(connection, "telemetry", "motion") else "NULL"
    coverage = connection.execute(
        "SELECT COUNT(*) AS indexed, COALESCE(SUM(analyzed), 0) AS analyzed, COALESCE(MAX(timestamp_ms), 0) AS duration_ms FROM frames WHERE video_id=?",
        (run_id,)).fetchone()
    with_objects = connection.execute("SELECT COUNT(DISTINCT d.frame_id) FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=?", (run_id,)).fetchone()[0]

    telemetry_rows = connection.execute(
        f"SELECT t.battery_percent, t.altitude_m, t.source, {location_sql} AS location, {motion_sql} AS motion FROM telemetry t JOIN frames f ON f.id=t.frame_id "
        "WHERE f.video_id=? ORDER BY f.frame_number", (run_id,)).fetchall()
    telemetry = None
    if telemetry_rows:
        route = []
        for row in telemetry_rows:
            if row["location"] and (not route or route[-1] != row["location"]):
                route.append(row["location"])
        batteries = [row["battery_percent"] for row in telemetry_rows]
        telemetry = {"source": telemetry_rows[0]["source"], "samples": len(telemetry_rows), "battery_start": batteries[0],
                     "battery_min": min(batteries), "battery_end": batteries[-1],
                     "altitude_max": max(row["altitude_m"] for row in telemetry_rows), "route": route[:40]}
        motions = [row["motion"] for row in telemetry_rows if row["motion"]]
        if motions:
            telemetry["camera_motion"] = Counter("hovering" if text == "hovering" else "unknown" if text.startswith(("unknown", "start"))
                                                 else "moving" for text in motions)
            telemetry["camera_motion_changes"] = [text for index, text in enumerate(motions) if index == 0 or text != motions[index - 1]][:12]

    entity_total = connection.execute(
        "SELECT COUNT(DISTINCT d.entity_id) FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? AND d.entity_id IS NOT NULL", (run_id,)).fetchone()[0]
    entities = []
    for row in connection.execute(
            f"SELECT d.entity_id, MIN(d.object_type) AS object_type, {label_sql} AS label, COUNT(*) AS observations, "
            f"MIN(f.timestamp_ms) AS first_ms, MAX(f.timestamp_ms) AS last_ms, GROUP_CONCAT(DISTINCT d.zone) AS zones, "
            f"{activity_sql} AS activities, e.visit_count AS visits FROM detections d JOIN frames f ON f.id=d.frame_id "
            "LEFT JOIN entities e ON e.video_id=f.video_id AND e.entity_id=d.entity_id "
            "WHERE f.video_id=? AND d.entity_id IS NOT NULL GROUP BY d.entity_id ORDER BY first_ms, d.entity_id LIMIT 100", (run_id,)):
        entities.append({"entity_id": row["entity_id"], "label": row["label"] or f"{row['object_type'].capitalize()} E{row['entity_id']}",
                         "object_type": row["object_type"], "observations": row["observations"], "visits": row["visits"],
                         "first_seen_ms": row["first_ms"], "last_seen_ms": row["last_ms"], "first_seen": clock(row["first_ms"]),
                         "last_seen": clock(row["last_ms"]), "zones": (row["zones"] or "").split(",") if row["zones"] else [],
                         "activities": (row["activities"] or "").split(",") if row["activities"] else []})

    event_rows = connection.execute(
        "SELECT e.event_type, e.message, e.zone, e.entity_id, f.frame_number, f.timestamp_ms FROM events e JOIN frames f ON f.id=e.frame_id "
        "WHERE f.video_id=? ORDER BY f.frame_number, e.id", (run_id,)).fetchall()
    battery_at = dict(connection.execute(
        "SELECT f.frame_number, t.battery_percent FROM telemetry t JOIN frames f ON f.id=t.frame_id WHERE f.video_id=?", (run_id,)).fetchall())
    alerts = []
    for row in connection.execute(
            "SELECT a.type, a.severity, a.zone, a.entity_id, a.first_seen_ms, a.message, f.frame_number, f.timestamp_ms "
            "FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=? ORDER BY f.frame_number, a.id", (run_id,)):
        if row["entity_id"] is None:
            evidence = [(row["frame_number"], row["timestamp_ms"])]
        else:
            since = 0 if row["type"] == "repeated_after_hours_visits" else row["first_seen_ms"]
            evidence = connection.execute(
                "SELECT DISTINCT f.frame_number, f.timestamp_ms FROM detections d JOIN frames f ON f.id=d.frame_id "
                "WHERE f.video_id=? AND d.entity_id=? AND f.timestamp_ms BETWEEN ? AND ? ORDER BY f.frame_number LIMIT 12",
                (run_id, row["entity_id"], since, row["timestamp_ms"])).fetchall()
        alerts.append({"type": row["type"], "severity": row["severity"], "zone": row["zone"], "entity_id": row["entity_id"],
                       "message": row["message"], "frame_number": row["frame_number"], "timestamp_ms": row["timestamp_ms"],
                       "time": clock(row["timestamp_ms"]), "battery_percent": battery_at.get(row["frame_number"]),
                       "recommendation": RECOMMENDATIONS.get(row["type"], "Review the linked evidence frames."),
                       "evidence": [{"frame_number": number, "timestamp_ms": ms, "time": clock(ms)} for number, ms in evidence]})

    zone_alerts = Counter(alert["zone"] for alert in alerts if alert["zone"])
    zones = [{"zone": row[0], "observations": row[1], "entities": row[2], "alerts": zone_alerts.get(row[0], 0)} for row in connection.execute(
        "SELECT d.zone, COUNT(*), COUNT(DISTINCT d.entity_id) FROM detections d JOIN frames f ON f.id=d.frame_id "
        "WHERE f.video_id=? AND d.zone IS NOT NULL GROUP BY d.zone ORDER BY COUNT(*) DESC", (run_id,))]

    validation = None
    if "expect_alerts" in scenario:
        expected = scenario["expect_alerts"]
        checks = [{**item, "met": any(_matches(alert, item) for alert in alerts)} for item in expected]
        unexpected = [alert["message"] for alert in alerts if not any(_matches(alert, item) for item in expected)]
        validation = {"checks": checks, "unexpected": unexpected, "passed": all(check["met"] for check in checks) and not unexpected}

    ground_truth = scenario.get("ground_truth_check")
    if kind == "text":
        limitations = ["Frames and telemetry are simulated text, not camera or flight-controller data.",
                       "Object labels and activities are parsed from description wording; repeat visits match identical wording, not visual re-identification.",
                       "Frames are minutes apart, so dwell and absence are inferred only where the drone actually observed the zone."]
    elif ground_truth:
        limitations = ["Every analyzed frame was checked box by box against the dataset's annotations; the accuracy shown is for this sequence only.",
                       "Entity IDs come from a tracker run at about 5 samples per second and can switch on crowded or fast scenes; counts are observations, not unique objects.",
                       "Camera motion is estimated from the video; battery, altitude and clock time are simulated."]
    else:
        limitations = ["Detections are model outputs on sampled frames, not verified ground truth; counts are observations, not unique objects.",
                       "Entity IDs are provisional tracker associations, and telemetry and scenario time are simulated."]
        if not zones:
            limitations.append("No zones were configured for this footage, so zone, dwell and restricted-area rules could not fire.")
    return {
        "run_id": run_id, "kind": kind, "title": scenario.get("title") or run_id, "purpose": scenario.get("purpose"),
        "ground_truth": ground_truth,
        "scenario_start": video["scenario_start"], "summary": summarize(connection, run_id),
        "coverage": {"indexed_frames": coverage["indexed"], "analyzed_frames": coverage["analyzed"],
                     "frames_with_objects": with_objects, "duration_ms": coverage["duration_ms"],
                     "start": clock(0), "end": clock(coverage["duration_ms"])},
        "telemetry": telemetry, "rules": describe_rules(scenario["rules"]) if scenario.get("rules") else None,
        "entity_total": entity_total, "entities": entities, "zones": zones,
        "events_by_type": dict(Counter(row["event_type"] for row in event_rows)),
        "logs": [{**dict(row), "time": clock(row["timestamp_ms"])} for row in event_rows[:200]], "log_total": len(event_rows),
        "alerts": alerts, "alerts_by_severity": dict(Counter(alert["severity"] for alert in alerts)),
        "validation": validation, "limitations": limitations,
    }


def answer_question(connection, run_id, question):
    normalized = question.lower()
    words = _words(question)
    _, clock = run_clock(connection, run_id)
    zones = [row[0] for row in connection.execute(
        "SELECT DISTINCT d.zone FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? AND d.zone IS NOT NULL", (run_id,))]
    zone = next((name for name in sorted(zones, key=len, reverse=True) if name.lower() in normalized), None)
    zone_clause, zone_params = (" AND a.zone=?", (zone,)) if zone else ("", ())

    if any(word in normalized for word in ALERT_WORDS):
        rows = connection.execute(
            "SELECT a.type,a.severity,a.zone,a.message,f.frame_number,f.timestamp_ms FROM alerts a JOIN frames f ON f.id=a.frame_id "
            f"WHERE f.video_id=?{zone_clause} ORDER BY f.frame_number LIMIT 30", (run_id, *zone_params)).fetchall()
        evidence = [{**dict(row), "recommendation": RECOMMENDATIONS.get(row["type"], "Review the linked evidence frames.")} for row in rows]
        place = f" at {zone}" if zone else ""
        if evidence:
            answer = f"{len(evidence)} stored alert(s){place}: " + " ".join(f"[{clock(item['timestamp_ms'])}] {item['message']}" for item in evidence[:4]) \
                     + f" Recommended first action: {evidence[0]['recommendation']}"
        else:
            answer = f"No alerts are stored for this run{place}. This does not establish that no security incident occurred."
        return _answer(question, answer, evidence)

    if any(word in normalized for word in ACCURACY_WORDS) and has_column(connection, "ground_truth", "matched"):
        truth = connection.execute("SELECT COUNT(*) AS total, COALESCE(SUM(g.matched), 0) AS found FROM ground_truth g JOIN frames f ON f.id=g.frame_id WHERE f.video_id=?", (run_id,)).fetchone()
        if truth["total"]:
            verdicts = Counter(row[0] for row in connection.execute(
                "SELECT d.verdict FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? AND d.verdict IS NOT NULL", (run_id,)))
            correct, wrong = verdicts["tp"], sum(count for verdict, count in verdicts.items() if verdict.startswith("fp:"))
            misses = Counter(row[0] for row in connection.execute(
                "SELECT g.cause FROM ground_truth g JOIN frames f ON f.id=g.frame_id WHERE f.video_id=? AND g.matched=0", (run_id,)))
            false = Counter(verdict[3:] for verdict in verdicts.elements() if verdict.startswith("fp:"))
            worst = [dict(row) for row in connection.execute(
                "SELECT f.frame_number, f.timestamp_ms, SUM(1 - g.matched) AS missed, COUNT(*) AS annotated FROM ground_truth g JOIN frames f ON f.id=g.frame_id "
                "WHERE f.video_id=? GROUP BY f.id ORDER BY missed DESC, f.frame_number LIMIT 5", (run_id,))]
            answer = (f"Checked against the dataset's ground truth on every analyzed frame: {truth['found']} of {truth['total']} annotated people/cars/trucks/buses "
                      f"were found (recall {truth['found'] / truth['total']:.0%}), and {correct} of {correct + wrong} scored detections were correct "
                      f"(precision {correct / (correct + wrong) if correct + wrong else 0:.0%}). "
                      f"Misses by cause: {', '.join(f'{name.replace(chr(95), chr(32))} {count}' for name, count in misses.most_common()) or 'none'}. "
                      f"False positives by cause: {', '.join(f'{name.replace(chr(95), chr(32))} {count}' for name, count in false.most_common()) or 'none'}. "
                      f"Most misses at {', '.join(clock(item['timestamp_ms']) for item in worst[:3])}.")
            return _answer(question, answer, worst)

    if any(word in normalized for word in TELEMETRY_WORDS):
        report = build_report(connection, run_id)
        telemetry = report["telemetry"]
        if not telemetry:
            return _answer(question, "No telemetry is stored for this run.", [])
        lows = [alert for alert in report["alerts"] if alert["type"] == "low_battery"]
        motion = telemetry.get("camera_motion")
        route = f" {'Scene' if motion else 'Patrol route'}: {' -> '.join(telemetry['route'])}." if telemetry["route"] else ""
        if motion:
            route += (" Camera (estimated from video): " + ", ".join(f"{name} in {count} sample{'s' if count != 1 else ''}" for name, count in motion.most_common())
                      + "; sequence: " + " -> ".join(telemetry["camera_motion_changes"][:5]) + ".")
        answer = (f"Telemetry ({telemetry['source']}): battery {telemetry['battery_start']:g}% at start, minimum {telemetry['battery_min']:g}%, "
                  f"{telemetry['battery_end']:g}% at the end; maximum altitude {telemetry['altitude_max']:g} m.{route} "
                  + (f"Low-battery alert at {lows[0]['time']}: {lows[0]['recommendation']}" if lows else "No low-battery alert was raised."))
        return _answer(question, answer, [{"frame_number": item["frame_number"], "timestamp_ms": item["timestamp_ms"], "message": item["message"]} for item in lows])

    if has_column(connection, "entities", "label"):
        best, score = [], 0
        for row in connection.execute("SELECT entity_id, label, object_type, visit_count, first_seen_ms, last_seen_ms FROM entities WHERE video_id=? AND label IS NOT NULL ORDER BY first_seen_ms", (run_id,)):
            overlap = len((_words(row["label"]) - STOP_WORDS - CLASS_WORDS) & words)
            if overlap > score:
                best, score = [row], overlap
            elif overlap and overlap == score:
                best.append(row)
        if best:
            parts, evidence = [], []
            for row in best[:3]:
                events = [dict(item) for item in connection.execute(
                    "SELECT e.message, e.event_type, f.frame_number, f.timestamp_ms FROM events e JOIN frames f ON f.id=e.frame_id "
                    "WHERE f.video_id=? AND e.entity_id=? ORDER BY f.frame_number LIMIT 10", (run_id, row["entity_id"]))]
                parts.append(f"{row['label']} ({row['object_type']}) was first seen at {clock(row['first_seen_ms'])} and last at {clock(row['last_seen_ms'])}, "
                             f"with {row['visit_count']} recorded visit{'s' if row['visit_count'] != 1 else ''}." + (" Log: " + " ".join(item["message"] for item in events) if events else ""))
                evidence += events
            return _answer(question, " ".join(parts) + " Matched by description wording, not verified identity.", evidence)

    if zone:
        rows = [dict(row) for row in connection.execute(
            "SELECT e.message, e.event_type, e.zone, f.frame_number, f.timestamp_ms FROM events e JOIN frames f ON f.id=e.frame_id "
            "WHERE f.video_id=? AND e.zone=? ORDER BY f.frame_number LIMIT 30", (run_id, zone))]
        alert_count = connection.execute("SELECT COUNT(*) FROM alerts a JOIN frames f ON f.id=a.frame_id WHERE f.video_id=? AND a.zone=?", (run_id, zone)).fetchone()[0]
        answer = (f"{len(rows)} logged event(s) at {zone}: " + " ".join(row["message"] for row in rows[:6]) if rows else f"No events were logged at {zone}.") \
                 + f" Alerts at {zone}: {alert_count}."
        return _answer(question, answer, rows)

    if any(word in normalized for word in SUMMARY_WORDS):
        return _answer(question, summarize(connection, run_id), [])

    classes = [row[0] for row in connection.execute("SELECT DISTINCT object_type FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? ORDER BY object_type", (run_id,))]
    selected = next((name for name in classes if name in words or f"{name}s" in words or any(alias in words for alias in OBJECT_WORDS.get(name, ()))), None)
    labelled = has_column(connection, "entities", "label")
    if selected:
        rows = connection.execute("SELECT f.frame_number,f.timestamp_ms,d.object_type,d.entity_id,d.track_id,d.confidence FROM detections d JOIN frames f ON f.id=d.frame_id WHERE f.video_id=? AND d.object_type=? COLLATE NOCASE ORDER BY f.frame_number LIMIT 30", (run_id, selected)).fetchall()
        names = [f"{row[0]} ({row[1]} visit{'s' if row[1] != 1 else ''})" for row in connection.execute(
            "SELECT label, visit_count FROM entities WHERE video_id=? AND object_type=? AND label IS NOT NULL ORDER BY first_seen_ms", (run_id, selected))] if labelled else []
        answer = f"Found {len(rows)} stored {selected} observation(s) in the returned evidence." + (f" Labelled {selected}s: {', '.join(names[:12])}{f' and {len(names) - 12} more' if len(names) > 12 else ''}." if names else "") \
                 + " Observations do not necessarily represent distinct real-world objects."
        return _answer(question, answer, [dict(row) for row in rows])

    labels = [dict(row) for row in connection.execute(
        "SELECT label, object_type, visit_count, first_seen_ms AS timestamp_ms FROM entities WHERE video_id=? AND label IS NOT NULL ORDER BY first_seen_ms LIMIT 30", (run_id,))] if labelled else []
    if labels:
        answer = "Objects recorded: " + "; ".join(f"{item['label']} ({item['object_type']}, {item['visit_count']} visit{'s' if item['visit_count'] != 1 else ''})" for item in labels) + "."
        return _answer(question, answer, labels)
    answer = "Stored detected classes: " + (", ".join(classes) if classes else "none") + ". These are recorded model outputs, not verified ground truth."
    return _answer(question, answer, [{"object_type": name} for name in classes])


def _answer(question, answer, evidence):
    return {"question": question, "answer": answer, "evidence": evidence, "mode": "deterministic database retrieval"}


def fallback_answer(question):
    return {"question": question, "answer": FALLBACK_ANSWER, "evidence": [], "mode": "fallback"}
