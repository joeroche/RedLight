#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# ASSUMPTION: why: launchd supplies a system-only PATH, while the verified Mac
# media tools use Homebrew; drop when: a dedicated media-tool directory is configured.
for media_bin in /opt/homebrew/bin /usr/local/bin; do
  if [[ -x "$media_bin/ffmpeg" && -x "$media_bin/ffprobe" ]]; then
    export PATH="$media_bin:$PATH"
    break
  fi
done
PYTHON="${REDLIGHT_PYTHON:-$PWD/.venv/bin/python}"
if [[ ! -x "$PYTHON" && -x "/Users/joeroche/Developer/active/streetcraft/.venv/bin/python" ]]; then
  PYTHON="/Users/joeroche/Developer/active/streetcraft/.venv/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Python interpreter not found: $PYTHON" >&2
  echo 'Set REDLIGHT_PYTHON to an existing project environment, or install .venv first.' >&2
  exit 1
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec nice -n 10 "$PYTHON" scripts/live_runner_server.py --python "$PYTHON" "$@"
