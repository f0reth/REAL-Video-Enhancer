"""Internal one-video process used by directory batches."""
import argparse
import json
import sys
from .cli import HandleApplication
from .cancellation import RenderCancelled


def main():
    payload = json.load(sys.stdin)
    app = HandleApplication.__new__(HandleApplication)
    app.args = argparse.Namespace(**payload["args"])
    app.ffmpeg_path = payload["ffmpeg_path"]
    try:
        app.renderVideo()
        return 0
    except RenderCancelled:
        return 131  # Finalized partial output; parent publishes it and exits 130.
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
