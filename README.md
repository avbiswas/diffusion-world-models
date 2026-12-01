# GTA driving world model

A small latent video world model trained on driving gameplay with controller inputs.

- `vae/`: convolutional VAE (8.5M params, AutoencoderKL-style, LPIPS + L1 + small KL).
  256×144 frames ↔ 8×18×32 latents. Trained on Apple MPS.
- `dit/`: world model. diffusers' `SkyReelsV2Transformer3DModel` configured to ~20M params,
  trained with flow matching + diffusion forcing (per-block noise, block-causal attention),
  10 fps, 20-frame context + 4-frame blocks. Optional per-frame action conditioning
  (throttle, brake, steer, camera) via adaLN.

Data (frames, latents, actions) is not in the repo.

## Environment

```sh
uv sync      # macOS: PyPI torch (MPS); Linux: torch + CUDA 12.8 wheels (driver >= 570)
```

## Train the VAE (local)

```sh
uv run python vae/train.py                          # needs dataset/frames_256x144.npy + actions.parquet
uv run python vae/calibrate.py runs/vae/ckpts/vae_024000.pt   # -> runs/vae/vae.pt
```

## Train the world model (cloud GPU)

```sh
# on the GPU box
git clone <this repo> gta6
# from the Mac: send the data (latents, actions, VAE weights)
scripts/push_to_gpu.sh user@host gta6
# on the GPU box: system packages, uv, driver/CUDA checks, smoke test, training in tmux
bash scripts/a100_setup.sh                # unconditional
RUN=action bash scripts/a100_setup.sh     # action-conditioned
# from the Mac, any time: checkpoints, preview videos, loss curves
scripts/pull_from_gpu.sh user@host gta6 dit_uncond
```

Outputs per run (`runs/<run>/`): `log.jsonl` (train loss every 100 steps, val loss every
1k), `ckpts/dit_XXXXXX.pt` (EMA weights every 5k), `last.pt` (resumable), `samples/` (12 s
real-vs-generated previews every 5k).

## Rollouts

```sh
uv run python dit/rollout.py runs/dit_uncond/ckpts/dit_100000.pt --seconds 12
uv run python dit/rollout.py runs/dit_action/ckpts/dit_100000.pt --steer-demo
```
