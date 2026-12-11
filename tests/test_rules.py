import unittest
from datetime import datetime

from backend.pipeline.telemetry import scenario_time, simulated_telemetry
from backend.rules.engine import RuleEngine


class RulesTests(unittest.TestCase):
    def setUp(self):
        self.config = {"night_start_hour": 22, "night_end_hour": 6, "loiter_seconds": 10,
                       "max_observation_gap_seconds": 6, "low_battery_percent": 20}
        self.engine = RuleEngine(self.config)
        self.start = datetime.fromisoformat("2026-01-01T23:59:55+00:00")
        self.person = {"object_type": "person", "track_id": 1, "entity_id": 1, "zone": "Main Gate"}

    def evaluate(self, time_ms, detections, battery=100):
        return self.engine.evaluate(time_ms, scenario_time(self.start, time_ms), detections, {"battery_percent": battery})

    def test_midnight_and_loitering_alert_once(self):
        self.assertEqual(self.evaluate(0, [self.person]), [])
        self.assertEqual(self.evaluate(5000, [self.person]), [])
        alerts = self.evaluate(10000, [self.person])
        self.assertEqual(scenario_time(self.start, 10000).isoformat(), "2026-01-02T00:00:05+00:00")
        self.assertEqual(alerts[0]["type"], "possible_loitering")
        self.assertEqual(alerts[0]["first_seen_ms"], 0)
        self.assertEqual(self.evaluate(15000, [self.person]), [])

    def test_short_missing_detection_preserves_presence(self):
        self.evaluate(0, [self.person])
        self.evaluate(4000, [])
        self.evaluate(5000, [self.person])
        alerts = self.evaluate(10000, [self.person])
        self.assertEqual(alerts[0]["first_seen_ms"], 0)
        self.assertEqual(self.evaluate(11000, []), [])
        self.assertEqual(self.evaluate(12000, [self.person]), [])

    def test_large_gap_resets_presence(self):
        self.evaluate(0, [self.person])
        self.evaluate(5000, [])
        self.assertEqual(self.evaluate(10000, [self.person]), [])
        self.assertEqual(self.evaluate(20000, [self.person]), [])

    def test_seen_in_another_zone_resets_previous_zone(self):
        self.evaluate(0, [self.person])
        self.evaluate(5000, [{**self.person, "zone": "Garage"}])
        self.assertEqual(self.evaluate(10000, [self.person]), [])

    def test_loitering_uses_entity_not_track_id(self):
        self.evaluate(0, [self.person])
        self.evaluate(5000, [{**self.person, "track_id": 2}])
        alert = self.evaluate(10000, [{**self.person, "track_id": 2}])[0]
        self.assertEqual((alert["entity_id"], alert["track_id"], alert["first_seen_ms"]), (1, 2, 0))

    def test_seen_outside_zones_resets_previous_zone(self):
        self.evaluate(0, [self.person])
        self.evaluate(5000, [{**self.person, "zone": None}])
        self.assertEqual(self.evaluate(10000, [self.person]), [])

    def test_low_battery_rearms_after_recovery(self):
        self.assertEqual(self.evaluate(0, [], 20)[0]["type"], "low_battery")
        self.assertEqual(self.evaluate(1000, [], 10), [])
        self.assertEqual(self.evaluate(2000, [], 30), [])
        self.assertEqual(self.evaluate(3000, [], 10)[0]["type"], "low_battery")

    def test_naive_scenario_time_is_rejected(self):
        with self.assertRaises(ValueError):
            scenario_time(datetime(2026, 1, 1), 0)
        self.assertEqual(simulated_telemetry(50, 100)["battery_percent"], 65)

    def test_daytime_person_does_not_trigger_night_loitering(self):
        self.start = datetime.fromisoformat("2026-01-01T12:00:00+00:00")
        self.evaluate(0, [self.person])
        self.evaluate(5000, [self.person])
        self.assertEqual(self.evaluate(10000, [self.person]), [])

    def test_restricted_zone_alerts_once_per_visit_at_any_hour(self):
        self.engine = RuleEngine({**self.config, "restricted_zones": ["Warehouse"]})
        self.start = datetime.fromisoformat("2026-01-01T12:00:00+00:00")
        inside = {**self.person, "zone": "Warehouse"}
        self.assertEqual(self.evaluate(0, [inside])[0]["type"], "restricted_zone_entry")
        self.assertEqual(self.evaluate(5000, [inside]), [])
        self.assertEqual(self.evaluate(20000, [inside])[0]["severity"], "high")
        self.assertEqual(self.evaluate(21000, [self.person]), [])

    def test_after_hours_vehicle_escalates_on_repeat_visits(self):
        self.engine = RuleEngine({**self.config, "after_hours_vehicles": True, "repeat_visit_threshold": 3})
        car = {"object_type": "car", "track_id": 5, "entity_id": 5, "zone": "Main Gate", "visit_count": 1}
        self.assertEqual([alert["type"] for alert in self.evaluate(0, [car])], ["after_hours_vehicle"])
        self.assertEqual(self.evaluate(1000, [{**car, "visit_count": 2}]), [])
        self.assertEqual([alert["type"] for alert in self.evaluate(2000, [{**car, "visit_count": 3}])], ["repeated_after_hours_visits"])
        self.assertEqual(self.evaluate(3000, [{**car, "visit_count": 4}]), [])

    def test_new_rules_are_off_unless_configured(self):
        car = {"object_type": "car", "track_id": 5, "entity_id": 5, "zone": "Warehouse", "visit_count": 9}
        self.assertEqual(self.evaluate(0, [car]), [])
        self.start = datetime.fromisoformat("2026-01-01T12:00:00+00:00")
        self.engine = RuleEngine({**self.config, "after_hours_vehicles": True, "repeat_visit_threshold": 3})
        self.assertEqual(self.evaluate(0, [car]), [])


if __name__ == "__main__":
    unittest.main()