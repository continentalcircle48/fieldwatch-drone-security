import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from backend.analysis import answer_question, build_report
from backend.pipeline import camera_motion
from backend.pipeline.postprocess import (add_frame, apply_thresholds, empty_counts, finish, label_frame, refine_tracks, track_sequence,
                                          vehicle_nms)
from backend.pipeline.tiling import tile_windows, tiled_detect
from backend.rules.engine import RuleEngine
from backend.store.index import FrameIndex


def record(name, box, score=1, occlusion=0):
    return {"object_type": name, "box": box, "score": score, "occlusion": occlusion, "track_id": 1}


def prediction(name, box, confidence=0.9):
    return {"object_type": name, "box": box, "confidence": confidence}


class GroundTruthMatchingTests(unittest.TestCase):
    def test_label_frame_assigns_verdicts_and_causes(self):
        records = [record("car", [0, 0, 40, 40]), record("person", [100, 100, 120, 140]), record("car", [200, 0, 210, 8]),
                   record("bus", [300, 300, 400, 400]), record("van", [500, 500, 560, 560])]
        predictions = [prediction("car", [1, 1, 40, 40], 0.9), prediction("car", [0, 0, 39, 41], 0.8),
                       prediction("car", [300, 300, 400, 400], 0.7), prediction("car", [505, 505, 560, 560], 0.6),
                       prediction("truck", [700, 700, 760, 760], 0.5), prediction("motorcycle", [0, 0, 5, 5], 0.4)]
        outcomes, misses, relevant = label_frame(records, predictions)
        verdicts = [outcome for _, outcome, _ in outcomes]
        self.assertEqual(verdicts, ["tp", "fp:duplicate", "fp:wrong_class", "ignored", "fp:background", "unscored"])
        self.assertEqual(len(relevant), 4)
        self.assertEqual({item["object_type"]: cause for item, cause in misses},
                         {"person": "missed", "car": "tiny_under_16px", "bus": "detected_as_other_class"})
        counts = empty_counts()
        add_frame(counts, outcomes, misses)
        result = finish(counts)
        self.assertEqual(result["car"]["true_positive"], 1)
        self.assertEqual(result["all"]["false_positive"], 3)
        self.assertEqual(result["all"]["false_negative"], 3)

    def test_thresholds_van_mapping_and_vehicle_suppression(self):
        kept = apply_thresholds([prediction("van", [0, 0, 10, 10], 0.6), prediction("car", [0, 0, 10, 10], 0.2)], {"car": 0.5}, van_as_car=True)
        self.assertEqual([item["object_type"] for item in kept], ["car"])
        merged = vehicle_nms([prediction("car", [0, 0, 100, 100], 0.9), prediction("truck", [2, 2, 100, 100], 0.6)], 0.7)
        self.assertEqual([item["object_type"] for item in merged], ["car"])

    def test_track_refinement_votes_one_class_per_track(self):
        tracked = [[{**prediction("car", [0, 0, 10, 10], 0.9), "track_id": 3}], [{**prediction("truck", [0, 0, 10, 10], 0.4), "track_id": 3}],
                   [{**prediction("person", [0, 0, 5, 5], 0.5), "track_id": None}]]
        refined = refine_tracks(tracked, min_length=1, vote=True)
        self.assertEqual([frame[0]["object_type"] for frame in refined], ["car", "car", "person"])
        self.assertEqual(refine_tracks(tracked, min_length=2)[2][0]["track_id"], None)

    def test_camera_motion_compensation_keeps_identity_through_a_pan(self):
        frames = [{"width": 1000, "height": 500, "detections": [prediction("person", [100 + shift, 100, 120 + shift, 140], 0.3)]}
                  for shift in (0, -60, -120)]
        warps = [None, [[1, 0, -60], [0, 1, 0]], [[1, 0, -60], [0, 1, 0]]]
        ids = lambda tracked: [frame[0]["track_id"] for frame in tracked]
        compensated = ids(track_sequence(frames, {"person": 0}, warps=warps, fuse_score=False, match_thresh=0.8, track_buffer=15))
        self.assertEqual(len(set(compensated)), 1)
        self.assertGreater(len(set(ids(track_sequence(frames, {"person": 0}, fuse_score=False, match_thresh=0.8)))), 1)


class TilingTests(unittest.TestCase):
    def test_windows_cover_image_and_results_map_back(self):
        windows = tile_windows(3000, 1600, 1280, 0.2)
        self.assertEqual(max(x2 for _, _, x2, _ in windows), 3000)
        self.assertEqual(max(y2 for _, _, _, y2 in windows), 1600)
        calls = []

        def detect(crop):
            calls.append(crop.shape)
            return [{"object_type": "car", "confidence": 0.8, "box": [10, 10, 50, 40]}]

        detections = tiled_detect(detect, np.zeros((1600, 3000, 3), dtype=np.uint8), tile=1280)
        self.assertEqual(len(calls), len(windows) + 1)
        offsets = {(x1, y1) for x1, y1, _, _ in windows}
        for item in detections:
            self.assertIn((item["box"][0] - 10, item["box"][1] - 10), offsets | {(0, 0)})


class CameraMotionTests(unittest.TestCase):
    def test_estimates_translation_and_describes_hover(self):
        generator = np.random.default_rng(4)
        scene = cv2.GaussianBlur((generator.random((720, 1400)) * 255).astype(np.uint8), (3, 3), 0)
        scene = cv2.cvtColor(scene, cv2.COLOR_GRAY2BGR)
        first, work_scale = camera_motion.prepare(scene[:, :1280])
        second, _ = camera_motion.prepare(scene[:, 40:1320])
        motion = camera_motion.estimate(first, second)
        self.assertIsNotNone(motion)
        self.assertAlmostEqual(motion["dx"], -40 * work_scale, delta=1.5)
        warp = camera_motion.full_resolution_warp(motion, work_scale)
        self.assertAlmostEqual(warp[0][2], -40, delta=3)
        expected = camera_motion.expected_position(warp, (640, 360))
        self.assertAlmostEqual(expected[0], 600, delta=3)
        self.assertIsNone(camera_motion.full_resolution_warp(None, work_scale))
        self.assertTrue(camera_motion.describe(motion, 0.2)[0].startswith("moving right"))
        self.assertEqual(camera_motion.describe(camera_motion.estimate(first, first), 0.2)[0], "hovering")
        self.assertTrue(camera_motion.describe(None, 0.2)[0].startswith("unknown"))


class CrowdRuleTests(unittest.TestCase):
    def test_crowd_alert_fires_once_and_rearms(self):
        engine = RuleEngine({"night_start_hour": 22, "night_end_hour": 6, "loiter_seconds": 600, "max_observation_gap_seconds": 2,
                             "low_battery_percent": 20, "crowd_threshold": 3})
        moment = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        telemetry = {"battery_percent": 80}
        people = [{"object_type": "person", "entity_id": index, "track_id": index} for index in range(3)]
        self.assertEqual([alert["type"] for alert in engine.evaluate(0, moment, people, telemetry)], ["crowd_gathering"])
        self.assertEqual(engine.evaluate(200, moment, people, telemetry), [])
        engine.evaluate(400, moment, people[:1], telemetry)
        self.assertEqual(len(engine.evaluate(600, moment, people, telemetry)), 1)
        self.assertEqual(RuleEngine({**engine.config, "crowd_threshold": None}).evaluate(0, moment, people, telemetry), [])


class VerifiedRunReportTests(unittest.TestCase):
    def test_report_and_answers_use_ground_truth_and_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            index = FrameIndex(Path(folder) / "analysis.db")
            connection = index.connection
            connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?)", ("run", "clip.mp4", 30, "2026-01-01T12:00:00+05:30"))
            frame_id = index.add_frame("run", 0, 0, "2026-01-01T12:00:00+05:30")
            connection.execute("INSERT INTO detections (frame_id, object_type, track_id, confidence, x1, y1, x2, y2, entity_id, verdict) VALUES (?, 'car', 1, 0.9, 0, 0, 10, 10, 1, 'tp')", (frame_id,))
            connection.execute("INSERT INTO detections (frame_id, object_type, track_id, confidence, x1, y1, x2, y2, entity_id, verdict) VALUES (?, 'car', 2, 0.5, 50, 50, 60, 60, 2, 'fp:background')", (frame_id,))
            connection.execute("INSERT INTO ground_truth (frame_id, object_type, track_id, x1, y1, x2, y2, matched, cause) VALUES (?, 'car', 7, 0, 0, 10, 10, 1, NULL)", (frame_id,))
            connection.execute("INSERT INTO ground_truth (frame_id, object_type, track_id, x1, y1, x2, y2, matched, cause) VALUES (?, 'person', 8, 90, 90, 95, 99, 0, 'tiny_under_16px')", (frame_id,))
            connection.execute("INSERT INTO telemetry (frame_id, battery_percent, altitude_m, source, location, motion) VALUES (?, 76, 25, 'simulated', 'junction', 'hovering')", (frame_id,))
            connection.commit()
            check = {"split": "held-out test", "analyzed_frames": 1}
            report = build_report(connection, "run", {"ground_truth_check": check})
            self.assertEqual(report["ground_truth"], check)
            self.assertEqual(report["telemetry"]["camera_motion"], {"hovering": 1})
            self.assertIn("checked box by box", report["limitations"][0])
            answer = answer_question(connection, "run", "How accurate was detection?")["answer"]
            self.assertIn("1 of 2 annotated", answer)
            self.assertIn("1 of 2 scored detections", answer)
            self.assertIn("tiny under 16px 1", answer)
            self.assertIn("hovering in 1 sample", answer_question(connection, "run", "What was the camera doing?")["answer"])
            index.close()


if __name__ == "__main__":
    unittest.main()
