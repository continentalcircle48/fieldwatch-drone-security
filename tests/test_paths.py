import unittest
from pathlib import Path

from backend.paths import MODELS_DIR, RUNS_DIR, default_run_id, model_path, run_database, run_dir, safe_stem


class PathTests(unittest.TestCase):
    def test_run_outputs_are_grouped_by_video_id(self):
        self.assertEqual(run_dir("patrol-1"), RUNS_DIR / "patrol-1")
        self.assertEqual(run_database("patrol-1"), RUNS_DIR / "patrol-1" / "analysis.db")

    def test_unsafe_video_ids_are_rejected(self):
        for video_id in ("", "../escape", "a/b", "a\\b", "..", ".hidden", "x" * 65, "a..b"):
            with self.assertRaises(ValueError):
                run_dir(video_id)

    def test_bare_weight_names_resolve_to_models_folder(self):
        self.assertEqual(model_path("yolo11n.pt"), str(MODELS_DIR / "yolo11n.pt"))
        explicit = str(Path("elsewhere") / "custom.pt")
        self.assertEqual(model_path(explicit), explicit)

    def test_default_run_id_is_based_on_input_filename(self):
        run_id = default_run_id(Path("data/inputs/videos/Gate Cam 01.mp4"), "yolo11n.pt", 1280)
        self.assertEqual(run_id, "Gate-Cam-01_yolo11n_1280")
        self.assertEqual(run_dir(run_id), RUNS_DIR / run_id)
        self.assertEqual(safe_stem("__.mp4"), "video")
        long_id = default_run_id("x" * 200 + ".mp4", "y" * 50 + ".pt", 1280)
        self.assertEqual(run_dir(long_id), RUNS_DIR / long_id)


if __name__ == "__main__":
    unittest.main()
