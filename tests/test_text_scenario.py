import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from fastapi.testclient import TestClient

from backend.analysis import answer_question, build_report
from backend.api import main
from backend.api.main import app
from backend.paths import ROOT, RUNS_DIR, SCENARIOS_DIR
from backend.store.index import FrameIndex
from backend.text_scenario import describe_objects, parse_scenario, process_scenario

CONFIG = {"night_start_hour": 22, "night_end_hour": 6, "loiter_seconds": 120,
          "max_observation_gap_seconds": 90, "low_battery_percent": 20}
SCENARIO = """# title: Unit scenario
# expect-alert: possible_loitering @ main gate
# expect-alert: low_battery
# start: 2026-01-01T11:59:00+05:30
Time 12:00, location: garage, battery: 98, altitude: 30 | Frame 1: blue Ford F150 parked at garage
Time 18:30, location: main gate, battery: 97, altitude: 30 | Frame 2: blue Ford F150 entering at main gate
Time 23:59, location: main gate, battery: 96, altitude: 30 | Frame 3: person in dark hoodie near main gate
Time 00:00, location: main gate, battery: 95, altitude: 30 | Frame 4: person in dark hoodie near main gate
Time 00:01, location: main gate, battery: 19, altitude: 30 | Frame 5: person in dark hoodie loitering near main gate
"""


def run_text(text, config=CONFIG):
    folder = tempfile.TemporaryDirectory()
    index = FrameIndex(Path(folder.name) / "analysis.db")
    start, frames, metadata = parse_scenario(text)
    process_scenario(index, "demo", Path("demo.txt"), start, frames, config)
    return folder, index, metadata


class TextScenarioTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.index, self.metadata = run_text(SCENARIO)

    def tearDown(self):
        self.index.close()
        self.temp.cleanup()

    def rows(self, query):
        return [tuple(row) for row in self.index.connection.execute(query)]

    def test_truck_logged_correctly_and_repeat_visit_counted(self):
        messages = self.rows("SELECT message FROM events ORDER BY id")
        self.assertEqual(messages[0], ("Blue Ford F150 spotted at garage, 12:00.",))
        self.assertEqual(messages[1], ("Blue Ford F150 entered main gate again (visit 2), 18:30.",))
        self.assertEqual(self.rows("SELECT label, object_type, visit_count FROM entities WHERE entity_id = 1"), [("Blue Ford F150", "truck", 2)])

    def test_alert_raised_at_midnight_for_loitering(self):
        alerts = self.rows("SELECT f.scenario_time, a.type, a.zone, a.message FROM alerts a JOIN frames f ON f.id = a.frame_id WHERE a.type = 'possible_loitering'")
        self.assertEqual(len(alerts), 1)
        self.assertTrue(alerts[0][0].startswith("2026-01-02T00:01"))
        self.assertEqual(alerts[0][2], "main gate")
        self.assertTrue(alerts[0][3].startswith("Person in dark hoodie loitering near main gate, 00:01"))

    def test_simulated_low_battery_raises_safety_alert(self):
        self.assertEqual(self.rows("SELECT message FROM alerts WHERE type = 'low_battery'"), [("Simulated battery low (19%) at main gate, 00:01.",)])

    def test_frames_are_queryable_by_object_and_time(self):
        self.assertEqual([row["frame_number"] for row in self.index.search_frames("demo", object_type="truck")], [1, 2])
        midnight = 12 * 3600 * 1000 + 60 * 1000
        self.assertEqual([row["frame_number"] for row in self.index.search_frames("demo", start_ms=midnight)], [4, 5])
        self.assertEqual(self.rows("SELECT location, source FROM telemetry ORDER BY frame_id LIMIT 1"), [("garage", "simulated text")])

    def test_descriptions_and_invalid_inputs(self):
        objects = describe_objects("white sedan at main gate and person near garage", {"main gate", "garage"}, "driveway")
        self.assertEqual([(item["label"], item["object_type"], item["zone"]) for item in objects],
                         [("white sedan", "car", "main gate"), ("person", "person", "garage")])
        self.assertEqual(describe_objects("no activity", set(), "gate"), [])
        with self.assertRaises(ValueError):
            parse_scenario("Time 12:00, location: gate | Frame 1: truck")
        with self.assertRaises(ValueError):
            parse_scenario("# start: 2026-01-01T12:00:00+00:00\nTime 12:00, location: gate | Frame 2: truck\nTime 12:01, location: gate | Frame 1: car")
        climbing = describe_objects("person in black jacket climbing back fence", {"back fence"}, "gate")[0]
        self.assertEqual((climbing["label"], climbing["activity"], climbing["zone"]), ("person in black jacket", "climbing", "back fence"))
        van, courier = describe_objects("white courier van parked at driveway and courier carrying parcel", {"driveway"}, "front door")
        self.assertEqual((van["label"], van["object_type"]), ("white courier van", "car"))
        self.assertEqual((courier["label"], courier["object_type"], courier["activity"]), ("courier", "person", "carrying parcel"))

    def test_metadata_report_and_grounded_answers(self):
        self.assertEqual(self.metadata["expect_alerts"], [{"type": "possible_loitering", "zone": "main gate"}, {"type": "low_battery", "zone": None}])
        report = build_report(self.index.connection, "demo", {**self.metadata, "rules": CONFIG})
        self.assertTrue(report["validation"]["passed"])
        loiter = next(alert for alert in report["alerts"] if alert["type"] == "possible_loitering")
        self.assertEqual([item["time"] for item in loiter["evidence"]], ["23:59", "00:00", "00:01"])
        self.assertIn("guard", loiter["recommendation"])
        self.assertEqual(report["telemetry"]["battery_min"], 19)
        self.assertEqual(report["telemetry"]["route"], ["garage", "main gate"])
        answer = answer_question(self.index.connection, "demo", "When did the blue Ford arrive?")["answer"]
        self.assertIn("Blue Ford F150 (truck) was first seen at 12:00", answer)
        self.assertIn("2 recorded visits", answer)
        self.assertIn("Low-battery alert at 00:01", answer_question(self.index.connection, "demo", "How is the battery?")["answer"])
        self.assertIn("Alerts at main gate: 1", answer_question(self.index.connection, "demo", "What happened at the main gate?")["answer"])

    def test_new_visit_needs_absence_or_arrival(self):
        gap_only = """# start: 2026-01-01T09:00:00+00:00
Time 09:00, location: gate | Frame 1: red van at gate
Time 09:10, location: gate | Frame 2: red van at gate
Time 09:12, location: gate | Frame 3: no activity
Time 09:20, location: gate | Frame 4: red van at gate
"""
        folder, index, _ = run_text(gap_only)
        try:
            events = [tuple(row) for row in index.connection.execute("SELECT event_type, message FROM events ORDER BY id")]
            self.assertEqual(events[1], ("seen_again", "Red van seen again at gate after 10 min unobserved, 09:10."))
            self.assertEqual(events[2], ("zone_entry", "Red van entered gate again (visit 2), 09:20."))
        finally:
            index.close()
            folder.cleanup()


class ScenarioFileTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "backend" / "rules" / "text_scenario.yaml").read_text(encoding="utf-8"))

    def test_every_scenario_file_meets_its_declared_expectations(self):
        files = sorted(SCENARIOS_DIR.glob("*.txt"))
        self.assertGreaterEqual(len(files), 4)
        for path in files:
            with self.subTest(scenario=path.name):
                folder, index, metadata = run_text(path.read_text(encoding="utf-8"), self.config)
                try:
                    self.assertIn("expect_alerts", metadata)
                    report = build_report(index.connection, "demo", {**metadata, "rules": self.config})
                    self.assertTrue(report["validation"]["passed"], report["validation"])
                    self.assertTrue(all(alert["recommendation"] and alert["evidence"] for alert in report["alerts"]))
                finally:
                    index.close()
                    folder.cleanup()

    def test_daytime_control_remembers_three_courier_visits(self):
        folder, index, _ = run_text((SCENARIOS_DIR / "daytime-deliveries.txt").read_text(encoding="utf-8"), self.config)
        try:
            self.assertEqual(index.connection.execute("SELECT visit_count FROM entities WHERE label = 'White courier van'").fetchone()[0], 3)
            self.assertEqual(index.connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0], 0)
        finally:
            index.close()
            folder.cleanup()


class TextScenarioApiTests(unittest.TestCase):
    def setUp(self):
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        SCENARIOS_DIR.mkdir(parents=True, exist_ok=True)
        self.run_temp = tempfile.TemporaryDirectory(prefix="text-test-", dir=RUNS_DIR)
        self.source_temp = tempfile.TemporaryDirectory(prefix="text-test-", dir=SCENARIOS_DIR)
        source = Path(self.source_temp.name) / "demo.txt"
        source.write_text(SCENARIO, encoding="utf-8")
        self.run_id = Path(self.run_temp.name).name
        index = FrameIndex(Path(self.run_temp.name) / "analysis.db")
        start, frames, metadata = parse_scenario(SCENARIO)
        process_scenario(index, self.run_id, source, start, frames, CONFIG)
        index.close()
        (Path(self.run_temp.name) / "report.json").write_text(json.dumps({"scenario": {**metadata, "rules": CONFIG}}), encoding="utf-8")
        self.client = TestClient(app)

    def tearDown(self):
        self.run_temp.cleanup()
        self.source_temp.cleanup()

    def test_summary_frames_recommendations_and_questions(self):
        run = self.client.get(f"/api/runs/{self.run_id}").json()
        self.assertEqual(run["kind"], "text")
        self.assertFalse(run["has_annotated_video"])
        self.assertIn("Blue Ford F150", run["summary"])
        self.assertIn("possible loitering at main gate", run["summary"])
        frames = self.client.get(f"/api/runs/{self.run_id}/frames", params={"object_type": "truck"}).json()
        self.assertEqual([frame["frame_number"] for frame in frames["frames"]], [1, 2])
        self.assertEqual(frames["frames"][0]["objects"], "Blue Ford F150")
        self.assertEqual(frames["frames"][0]["location"], "garage")
        alerts = self.client.get(f"/api/runs/{self.run_id}/alerts").json()["alerts"]
        self.assertTrue(all(alert["recommendation"] for alert in alerts))
        search = self.client.get(f"/api/runs/{self.run_id}/search", params={"q": "show all truck events"}).json()
        self.assertEqual((search["kind"], len(search["results"])), ("object", 2))
        answer = self.client.post(f"/api/runs/{self.run_id}/ask", json={"question": "What objects were in the video?"}).json()["answer"]
        self.assertIn("Blue Ford F150 (truck, 2 visits)", answer)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/video").status_code, 404)
        self.assertEqual(self.client.get(f"/api/runs/{self.run_id}/video", params={"asset": "scenario"}).status_code, 422)
        report = self.client.get(f"/api/runs/{self.run_id}/report").json()
        self.assertEqual(report["title"], "Unit scenario")
        self.assertTrue(report["validation"]["passed"])
        self.assertEqual({rule["type"] for rule in report["rules"]}, {"possible_loitering", "low_battery"})

    def test_curated_list_and_portable_source_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            featured = Path(folder) / "featured.json"
            featured.write_text(json.dumps([{"id": self.run_id, "title": "Curated title"}, {"id": "missing-run"}]), encoding="utf-8")
            with mock.patch.object(main, "FEATURED_RUNS", featured):
                runs = self.client.get("/api/runs").json()
            self.assertTrue(runs["curated"])
            self.assertEqual([(run["id"], run["title"]) for run in runs["runs"]], [(self.run_id, "Curated title")])
        moved = SCENARIOS_DIR / f"{self.run_id}.txt"
        moved.write_text(SCENARIO, encoding="utf-8")
        try:
            connection = sqlite3.connect(Path(self.run_temp.name) / "analysis.db")
            connection.execute("UPDATE videos SET source_path = ?", (f"D:/another-machine/scenarios/{moved.name}",))
            connection.commit()
            connection.close()
            self.assertTrue(self.client.get(f"/api/runs/{self.run_id}").json()["has_source"])
        finally:
            moved.unlink()


if __name__ == "__main__":
    unittest.main()
