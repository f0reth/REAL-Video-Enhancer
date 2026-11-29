"""Plan outputs before any processing and isolate each video's GPU resources."""
from pathlib import Path
import json
import signal
import subprocess
import sys
import tempfile

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".mts", ".m2ts", ".wmv", ".flv"}


def processing_names(args):
    names = []
    if args.denoise_model:
        names.append("denoise")
    if args.extra_restoration_models:
        names.append("restoration")
    if args.interpolate_model:
        names.append("interpolation")
    if args.upscale_model:
        names.append("upscale")
    elif args.override_upscale_scale and args.override_upscale_scale != 1:
        names.append("resize")
    for enabled, name in ((args.border_detect, "crop"), (args.slomo_mode, "slomo"),
                          (args.hdr_mode, "hdr"),
                          (args.start_time is not None or args.end_time is not None, "trim")):
        if enabled:
            names.append(name)
    return names or ["encode"]


def output_name(source, extension, operations):
    return f"{Path(source).stem}_{'_'.join(operations)}.{extension.lstrip('.')}"


def plan_jobs(source, destination, recursive=False, extension="mkv", operations=("encode",)):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination != source and destination.is_relative_to(source):
        raise ValueError("Batch output directory must be outside the input directory")
    files = source.rglob("*") if recursive else source.iterdir()
    inputs = sorted(p for p in files if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
    if not inputs:
        raise ValueError("No video files found in input directory")
    jobs = [(p, destination / p.relative_to(source).parent / output_name(p, extension, operations)) for p in inputs]
    if len({str(output).casefold() for _, output in jobs}) != len(jobs):
        raise ValueError("Output names collide; rename input videos with identical stems")
    input_paths = {str(p.resolve()).casefold() for p in inputs}
    if any(str(output.resolve()).casefold() in input_paths for _, output in jobs):
        raise ValueError("An output would overwrite an input video; move existing processed videos or choose another output directory")
    return jobs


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
                # The worker shares the console and handles Ctrl+C itself.
                previous_handler = signal.signal(signal.SIGINT, lambda *_: None)
                try:
                    result = subprocess.run(
                        [sys.executable, "-m", "backend.worker"],
                        input=json.dumps({"args": values, "ffmpeg_path": ffmpeg_path}),
                        text=True, cwd=Path(__file__).resolve().parent.parent,
                    )
                finally:
                    signal.signal(signal.SIGINT, previous_handler)
                if result.returncode == 131:
                    partial = destination.with_name(destination.stem + ".partial" + destination.suffix)
                    # Do not replace an earlier interrupted output.
                    index = 1
                    while partial.exists():
                        partial = destination.with_name(f"{destination.stem}.partial.{index}{destination.suffix}")
                        index += 1
                    temporary.replace(partial)
                    print(f"Partial output saved: {partial}", file=sys.stderr)
                    raise KeyboardInterrupt
                if result.returncode == 130:
                    raise KeyboardInterrupt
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
