#!/bin/sh
set -eu
# All settings and actions are read from the application rve.toml.
app_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$app_root"
exec "$app_root/.venv/bin/python" "$app_root/REAL-Video-Enhancer.py"
