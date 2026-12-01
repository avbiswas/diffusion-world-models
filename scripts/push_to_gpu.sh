#!/usr/bin/env bash
# Data is not in git: send it to the GPU box after cloning the repo there (~800 MB).
#   scripts/push_to_gpu.sh user@host [remote_repo_dir]
# Sends: dataset/latents.npy, dataset/actions.parquet, dataset/meta.json, runs/vae/vae.pt
set -euo pipefail
HOST=${1:?usage: push_to_gpu.sh user@host [remote_repo_dir]}
DIR=${2:-gta6}
cd "$(dirname "$0")/.."
ssh "$HOST" "mkdir -p $DIR/dataset $DIR/runs/vae"
rsync -avP dataset/latents.npy dataset/actions.parquet dataset/meta.json "$HOST:$DIR/dataset/"
rsync -avP runs/vae/vae.pt "$HOST:$DIR/runs/vae/"
echo "now: ssh $HOST 'cd $DIR && bash scripts/a100_setup.sh'"
