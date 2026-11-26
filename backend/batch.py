"""Plan outputs before any processing and isolate each video's GPU resources."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".wmv", ".flv"}


def plan_jobs(source, destination, recursive=False, extension="mkv"):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Batch output directory must be outside the input directory")
    files = source.rglob("*") if recursive else source.iterdir()
    inputs = sorted(p for p in files if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not inputs:
        raise ValueError("No video files found in input directory")
    # Keep the input extension in the name so clip.mp4 and clip.mkv never collide.
    return [(p, destination / p.relative_to(source).parent / (p.name + f".enhanced.{extension}")) for p in inputs]


def run_jobs(args, ffmpeg_path, jobs):
    failures = []
    skipped = 0
    for index, (source, destination) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] {source}", file=sys.stderr)
        if destination.exists() and not args.overwrite:
            print(f"Skipping existing output: {destination}", file=sys.stderr)
            skipped += 1
            continue
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, prefix=".rve-", delete=False) as handle:
                temporary = Path(handle.name)
            values = vars(args).copy()
            values.update(input=str(source), output=str(temporary), overwrite=True)
            try:
                result = subprocess.run(
                    [sys.executable, "-m", "backend.worker"],
                    input=json.dumps({"args": values, "ffmpeg_path": ffmpeg_path}),
                    text=True, cwd=Path(__file__).resolve().parent.parent,
                )
                if result.returncode:
                    failures.append(str(source))
                else:
                    temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            failures.append(str(source))
    print(f"Completed: {len(jobs) - len(failures) - skipped}; skipped: {skipped}; failed: {len(failures)}", file=sys.stderr)
    for source in failures:
        print(f"Failed: {source}", file=sys.stderr)
    return 1 if failures else 0
