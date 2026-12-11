import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
VIDEOS_DIR = DATA_DIR / "inputs" / "videos"
SCENARIOS_DIR = DATA_DIR / "inputs" / "scenarios"
ZONES_DIR = DATA_DIR / "inputs" / "zones"
RUNS_DIR = DATA_DIR / "outputs" / "runs"
BROWSER_VIDEOS_DIR = DATA_DIR / "outputs" / "browser"
FEATURED_RUNS = DATA_DIR / "outputs" / "featured_runs.json"
BENCHMARKS_DIR = DATA_DIR / "outputs" / "benchmarks"

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def run_dir(video_id):
    if not _SAFE_ID.fullmatch(video_id) or ".." in video_id:
        raise ValueError("Video ID may only contain letters, digits, '.', '_' and '-' (max 64 characters)")
    return RUNS_DIR / video_id


def safe_stem(path, max_length=40):
    stem = re.sub(r"[^A-Za-z0-9-]+", "-", Path(path).stem).strip("-")[:max_length].strip("-")
    return stem or "video"


def default_run_id(video, weights, image_size):
    return f"{safe_stem(video)}_{safe_stem(weights, 16)}_{image_size}"


def run_database(video_id):
    return run_dir(video_id) / "analysis.db"


def model_path(weights):
    path = Path(weights)
    return str(MODELS_DIR / path) if path.parent == Path(".") else weights
