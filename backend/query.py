import argparse
import json
from pathlib import Path

from backend.paths import run_database
from backend.store.index import FrameIndex


def main():
    parser = argparse.ArgumentParser(description="Query indexed video frames.")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--database", type=Path, help="Default: data/outputs/runs/<video-id>/analysis.db")
    parser.add_argument("--object", dest="object_type")
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    args = parser.parse_args()
    try:
        database = args.database or run_database(args.video_id)
    except ValueError as error:
        parser.error(str(error))
    if not database.is_file():
        parser.error(f"Database does not exist: {database}")
    index = FrameIndex(database)
    try:
        frames = index.search_frames(args.video_id, args.start_ms, args.end_ms, args.object_type)
        print(json.dumps(frames, indent=2))
    finally:
        index.close()


if __name__ == "__main__":
    main()