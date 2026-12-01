#!/bin/bash
# Run on a fresh cloud GPU box from the project dir (after scripts/push_to_gpu.sh).
# Based on cv_speedrun/setup_cloud.sh, plus a smoke test and the training launch.
#   bash scripts/a100_setup.sh                      # set up + unconditional run
#   RUN=action bash scripts/a100_setup.sh           # set up + action-conditioned run
#   NO_TRAIN=1 bash scripts/a100_setup.sh           # set up only
#   EXTRA="--steps 50000" bash scripts/a100_setup.sh
set -e
echo "🚀 Setting up GTA world-model training..."
cd "$(dirname "$0")/.."

if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi

# 1. System packages
echo "📦 Installing system packages..."
$SUDO apt-get update -y
$SUDO apt-get install -y tmux vim curl git ffmpeg rsync

# 2. uv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"

# 3. Ghostty terminfo fix
if [[ "$TERM" == "xterm-ghostty" ]]; then
    grep -q "TERM=xterm-256color" ~/.bashrc || echo "export TERM=xterm-256color" >> ~/.bashrc
    export TERM=xterm-256color
fi

# 4. GPU / driver (the locked torch wheel is CUDA 12.8 -> NVIDIA driver >= 570)
command -v nvidia-smi >/dev/null || { echo "❌ nvidia-smi not found: no NVIDIA driver."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# 5. Environment (torch 2.11+cu128 on Linux via uv.lock, Python 3.12 via .python-version)
echo "🐍 uv sync..."
uv sync
uv run python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not visible to torch (cu128 wheel needs driver >= 570).'
print('✅ torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0))
"

# 6. Data present?
for f in dataset/latents.npy dataset/actions.parquet runs/vae/vae.pt; do
    [ -f "$f" ] || { echo "❌ missing $f — run scripts/push_to_gpu.sh from the Mac first"; exit 1; }
done

# 7. Smoke test on the GPU (30 steps, tiny model): catches CUDA/bf16 problems before the real run
echo "🧪 smoke test..."
uv run python dit/train.py --smoke

[ "${NO_TRAIN:-0}" = 1 ] && { echo "🎉 Setup complete (not training)."; exit 0; }

# 8. Launch training in tmux
RUN=${RUN:-uncond}
if [ "$RUN" = action ]; then FLAGS="--actions --out runs/dit_action"; else FLAGS="--out runs/dit_uncond"; fi
tmux new-session -d -s dit "uv run python dit/train.py $FLAGS ${EXTRA:-} 2>&1 | tee runs/train_$RUN.log"
echo "🎉 Training in tmux session 'dit'  (attach: tmux attach -t dit | log: tail -f runs/train_$RUN.log)"
