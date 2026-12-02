# Diffusion world models on GTA 6 driving footage

Small latent video models (20–30M parameters) trained on ~47 minutes of my own GTA 6 driving, with
the controller inputs read off an on-screen overlay. Every panel not labelled "real" is generated.

[![Reel: unconditional, scheduled sampling, multi-anchor and action-controlled models](assets/preview.gif)](assets/reel.mp4)

**▶ [Watch the full reel (1.5 min)](assets/reel.mp4)**

- **Weights:** [huggingface.co/avbiswas/diffusion-world-models](https://huggingface.co/avbiswas/diffusion-world-models)
- **Data:** [huggingface.co/datasets/avbiswas/diffusion-world-models](https://huggingface.co/datasets/avbiswas/diffusion-world-models)

## Quickstart: generate videos

```sh
git clone https://github.com/avbiswas/diffusion-world-models && cd diffusion-world-models
uv sync      # macOS: PyPI torch (MPS); Linux: torch + CUDA 12.8 wheels (driver >= 570)

uv run python dit/rollout.py action --steer-demo      # steer left vs right, same start + same noise
uv run python dit/rollout.py action --pedal-demo      # full gas (R2) vs full brake (L2)
uv run python dit/rollout.py action                   # driven by the recorded controller inputs
uv run python dit/rollout.py multi --anchor-every 2   # real frames every 2 s as waypoints
uv run python dit/rollout.py uncond --seconds 30      # unconditional, 30 s
```

The first run downloads the model, the VAE and the test data it needs (latents + controller inputs,
~0.8 GB) from the Hub. Each run starts from real context frames of held-out test drives and writes,
per drive, one raw 256×144 mp4 per stream (`_real`, `_free`, `_anchored`, `_actions`,
`_steerLEFT`/`_steerRIGHT`, `_gas`/`_brake`) plus an `.npz` with the frames and the exact controller
inputs fed to the model, into `outputs/<model>/`. Options: `--clips`, `--seconds`, `--steps`
(denoising steps per block), `--seed`, `--ctx-t`, `--composite` (labelled side-by-side preview).
It runs on Apple Silicon (MPS), CUDA, or CPU (slowly).

## Models

| name | what it is | params |
|---|---|---|
| `uncond` | unconditional, 12-frame memory (1.6 s) | 20M |
| `long` | unconditional, 20-frame memory (3.2 s) | 30M |
| `long_ss` | `long` + scheduled-sampling fine-tune (trained on its own generated context) | 30M |
| `long_noss` | `long` + the same fine-tune without scheduled sampling (control) | 30M |
| `anchor` | one real future frame as a target | 30M |
| `multi` | up to 3 real frames as waypoints (+ scheduled sampling) | 30M |
| `action` | action-conditioned world model: throttle (R2), brake (L2/X), steer, camera | 30M |

- `vae/`: convolutional VAE (8.5M params, AutoencoderKL-style, LPIPS + L1 + small KL).
  256×144 frames ↔ 8×18×32 latents.
- `dit/`: diffusers' `SkyReelsV2Transformer3DModel` configured tiny, trained with flow matching +
  diffusion forcing (per-block noise, block-causal attention) at 5 fps in 4-frame blocks.
  Actions are added per frame to the timestep embedding (adaLN). Anchors are stacked onto every
  frame as extra input channels with a per-frame distance embedding, plus an x0 loss on anchor frames.

What we found: longer memory alone made late rollouts melt *more*; scheduled sampling helped only
a little; real anchor frames every 2 s keep the scene on track; and the action model responds to
the controller (steer left/right swings the scene the right way; full gas vs full brake: 3.2 vs
1.9 px/frame of forward motion, gas faster in 7 of 8 test drives).

## Data

```sh
hf download avbiswas/diffusion-world-models --repo-type dataset --local-dir dataset
```

84,681 frames (30 fps) from two sessions, split in time into train / val / test. `actions.parquet`
has the per-frame controller state, `latents.npy` the VAE latents the world models train on, plus
256×144 and full-resolution videos. See the
[dataset card](https://huggingface.co/datasets/avbiswas/diffusion-world-models) for every file.

## Train the VAE (local)

```sh
uv run python scripts/frames_from_video.py          # dataset/frames_256x144.npy from the 256x144 videos
uv run python vae/train.py
uv run python vae/calibrate.py runs/vae/ckpts/vae_024000.pt   # -> runs/vae/vae.pt
```

## Train the world model (cloud GPU)

```sh
# on the GPU box
git clone https://github.com/avbiswas/diffusion-world-models gta6
# from the Mac: send the data (latents, actions, VAE weights)
scripts/push_to_gpu.sh user@host gta6
# on the GPU box: system packages, uv, driver/CUDA checks, smoke test, training in tmux
bash scripts/a100_setup.sh                # unconditional
RUN=action bash scripts/a100_setup.sh     # action-conditioned
# from the Mac, any time: checkpoints, preview videos, loss curves
scripts/pull_from_gpu.sh user@host gta6 dit_uncond
```

Outputs per run (`runs/<run>/`): `log.jsonl` (train and val loss), `ckpts/dit_XXXXXX.pt` (EMA
weights), `last.pt` (resumable), `samples/` (real-vs-generated previews). Any local checkpoint works
in place of a Hub name: `uv run python dit/rollout.py runs/dit_action/ckpts/dit_015000.pt`.

## Evaluation

```sh
uv run python dit/gen_rollouts.py uncond --out results/eval/uncond.npz            # 64 test drives x 12 s
uv run python dit/gen_rollouts.py multi --anchor-every 2 --out results/eval/multi.npz
uv run python dit/eval_rollout.py results/eval/*.npz --fidelity --out results/eval
```

Drift (DINOv2 similarity to the last real context frame), sharpness ratio (Laplacian variance,
generated / real: above 1 means melting into high-frequency junk) and LPIPS against the real drive.

## License

Gameplay footage, and the models trained on it, are © Rockstar Games material, shared for
non-commercial research and education.
