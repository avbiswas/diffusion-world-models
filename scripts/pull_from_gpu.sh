#!/usr/bin/env bash
# Pull logs, kept checkpoints, preview videos and rollouts back from the GPU box. Safe to re-run
# (rsync only copies what's new). last.pt (with optimizer state) is skipped unless FULL=1.
#   scripts/pull_from_gpu.sh user@host [remote_dir] [run_name]
set -euo pipefail
HOST=${1:?usage: pull_from_gpu.sh user@host [remote_dir] [run_name]}
DIR=${2:-gta6}; RUN=${3:-dit_uncond}
cd "$(dirname "$0")/.."
mkdir -p runs/$RUN
EXCL=(--exclude last.pt); [ "${FULL:-0}" = 1 ] && EXCL=()
rsync -avP "${EXCL[@]}" "$HOST:$DIR/runs/$RUN/" runs/$RUN/
rsync -avP "$HOST:$DIR/runs/train_*.log" runs/ 2>/dev/null || true
uv run python dit/plot_log.py runs/$RUN
