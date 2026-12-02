# Diffusion world models on GTA 6 driving footage

Small latent video models (20–30M parameters) trained on ~47 minutes of my own GTA 6 driving, with
the controller inputs read off an on-screen overlay. Every panel not labelled "real" is generated.

[![Reel: unconditional, scheduled sampling, multi-anchor and action-controlled models](assets/preview.gif)](assets/reel.mp4)

The model renders at 256×144. Any off-the-shelf upscaler makes the output look much better: below,
the open-source [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) ×4, applied frame by frame.

[![Model output at 256×144 (left) vs Real-ESRGAN ×4 (right)](assets/upscale_preview.gif)](assets/upscale_compare.mp4)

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

Note that the first run downloads the model, the VAE and the test data it needs (latents + controller inputs,
~0.8 GB) from the Hub.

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

## Main experiment takeaways (AVB notes)

- longer memory alone made late rollouts melt *more*
- scheduled sampling helped only a little... longer training may fix that. early models were trained with teacher forcing, which melts faster as the video continues.
- real anchor frames every 2 s keep the scene on track - this lowers the model's degrees of freedom, so it stays consistent for longer
- and the action model responds to the controller (steer left/right swings the scene the right way!

## Data

```sh
hf download avbiswas/diffusion-world-models --repo-type dataset --local-dir dataset
```

84,681 frames (30 fps) from two sessions, split in time into train / val / test. `actions.parquet`
has the per-frame controller state, `latents.npy` the VAE latents the world models train on, plus
256×144 and full-resolution videos. See the
[dataset card](https://huggingface.co/datasets/avbiswas/diffusion-world-models) for every file.

## Train the VAE

Train the VAE first to learn the latents. VAE is kept frozen during world model training.

```sh
uv run python scripts/frames_from_video.py          # dataset/frames_256x144.npy from the 256x144 videos
uv run python vae/train.py
uv run python vae/calibrate.py runs/vae/ckpts/vae_024000.pt   # -> runs/vae/vae.pt
```

## Train the world model (preferably on cloud GPU)

Setup first:

```sh
git clone https://github.com/avbiswas/diffusion-world-models && cd diffusion-world-models
uv sync
# the world model trains on latents + controller inputs (~0.8 GB)
hf download avbiswas/diffusion-world-models --repo-type dataset --local-dir dataset \
  --include latents.npy --include actions.parquet --include meta.json
uv run python dit/train.py --smoke        # quick CPU/MPS sanity check
```

The VAE only decodes the preview videos during training. It downloads from the Hub automatically the first time it's needed.

The experiments (on the RTX 5090 these ran at about 2.3–7.75 it/s; --compile helps on CUDA):

### 1. Unconditional, 12-frame memory (1.6 s at 5 fps), 20M
```
uv run python dit/train.py --out runs/dit_uncond --frames 12 --stride 6 --bs 32 --steps 15000 --compile`
```

### 2. Longer memory: 20 frames (3.2 s), 12 layers ≈ 30M
```
uv run python dit/train.py --out runs/dit_long --frames 20 --stride 6 --layers 12 --heads 6 \
  --bs 16 --ctx-noise 0.3 --steps 15000 --compile
```

### 3. Scheduled sampling: fine-tune `long` on its own generated context
```

uv run python dit/train.py --out runs/dit_long_ss --init-from runs/dit_long/ckpts/dit_015000.pt \
  --frames 20 --stride 6 --layers 12 --heads 6 --bs 16 --lr 1.5e-4 --ctx-noise 0.3 \
  --ss-p 0.5 --ss-blocks 2 --steps 8000 --compile
#    control (same fine-tune, no scheduled sampling): same command with --ss-p 0 --out runs/dit_long_noss
```

### 4. Multi-anchor: up to 3 real frames as waypoints, x0 anchor loss, + scheduled sampling

```
uv run python dit/train.py --out runs/dit_multi --anchor --anchor-mode multi --anchor-slots 3 \
  --anchor-loss-weight 10 --anchor-inblock-p 0.5 --frames 20 --stride 6 --layers 12 --heads 6 \
  --bs 16 --ctx-noise 0.3 --ss-p 0.5 --steps 20000 --compile
```

### 5. Action-conditioned world model (throttle, brake, steer, camera), warm-started from long_ss
```
uv run python dit/train.py --out runs/dit_action --actions --init-from runs/dit_long_ss/ckpts/dit_008000.pt \
  --frames 20 --stride 6 --layers 12 --heads 6 --bs 16 --lr 2e-4 --ctx-noise 0.3 --steps 15000 --compile
```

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
