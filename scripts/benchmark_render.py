"""Repeat a CLI render, retaining logs and separating setup from render time."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('render_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    render_args = args.render_args
    if render_args[:1] == ['--']:
        render_args = render_args[1:]
    if not render_args:
        parser.error('Pass explicit render arguments after --')
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / 'REAL-Video-Enhancer.py'), *render_args]
    args.result.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in range(args.runs):
        log = args.result.with_suffix(f'.{run + 1}.log')
        start = time.perf_counter()
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
        output = log.read_text(encoding='utf-8')
        match = re.search(r'Time to complete render: ([\d.]+)', output)
        if result.returncode or not match:
            raise SystemExit(f'Render failed; see {log}')
        row = {'wall_seconds': elapsed, 'render_seconds': float(match[1]), 'log': str(log)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    report = {'command': command, 'runs': rows,
              'median_render_seconds': statistics.median(r['render_seconds'] for r in rows)}
    args.result.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
