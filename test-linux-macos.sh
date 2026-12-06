#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v ffmpeg >/dev/null; then
  echo "Install FFmpeg and run this script again."; exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])'; then
      "$candidate" -m venv .venv
      break
    fi
  done
fi
if [[ ! -x .venv/bin/python ]]; then
  echo "Install Python 3.11 or 3.12 and run this script again."; exit 1
fi
.venv/bin/python -m pip install -r requirements-serve.txt
.venv/bin/python -m demo.local_run
