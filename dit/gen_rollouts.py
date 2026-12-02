"""Checkpoint -> rollouts in the model-agnostic eval format (see eval_rollout.py).

Every model is evaluated on the same test clips with the same "now" frame t0: it gets as much real
context before t0 as its window uses, then generates `--seconds` after t0. Output .npz:
  real          [N, T, H, W, 3] uint8   real frames after t0
  gen           [N, T, H, W, 3] uint8   generated frames after t0
  context_last  [N, H, W, 3]    uint8   last real frame before t0
  fps           float

  uv run python dit/gen_rollouts.py results/uncond/dit_015000.pt --out results/eval/uncond.npz
  uv run python dit/gen_rollouts.py ckpt.pt --anchor-every 4 --out results/eval/anchored.npz
"""
import argparse
from pathlib import Path
import numpy as np, torch
from model import WorldDiT
from data import Clips
from sampling import rollout, decode, load_vae

MAX_CTX = 16          # frames of history reserved before t0, so every model sees the same t0

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=64)
p.add_argument("--seconds", type=float, default=12)
p.add_argument("--steps", type=int, default=20)
p.add_argument("--ctx-t", type=float, default=0.02)
p.add_argument("--anchor-every", type=float, default=0, help="seconds; >0 uses real frames as anchors")
p.add_argument("--bs", type=int, default=16)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

ck = torch.load(args.ckpt, map_location=dev)
a = ck["args"]
model = WorldDiT(use_actions=a["actions"], use_anchor=a.get("anchor", False),
                 anchor_max_ahead=a.get("anchor_max", 64), anchor_mode=a.get("anchor_mode", "xattn"),
                 anchor_slots=a.get("anchor_slots", 3),
                 **ck["cfg"]).to(dev).eval()
model.load_state_dict(ck["ema"])
vae = load_vae(dev)
block, window, stride = a["block"], a["frames"], a["stride"]
fps = 30 / stride
keep = window - block
assert keep <= MAX_CTX, f"window needs {keep} context frames > MAX_CTX {MAX_CTX}"
nblk = int(np.ceil(args.seconds * fps / block))
T = nblk * block
clips = Clips("test", MAX_CTX + T, stride, in_memory=False, seed=1)
starts = clips.starts[np.linspace(0, len(clips) - 1, args.n).astype(int)]   # fixed for every model
print(f"{args.ckpt}: window={window} keep={keep} fps={fps:g} T={T} clips={len(starts)} "
      f"anchor_every={args.anchor_every}", flush=True)

real_all, gen_all, last_all = [], [], []
for i in range(0, len(starts), args.bs):
    x, act = clips.get(starts[i:i + args.bs])[:2]
    x, act = x.to(dev), act.to(dev)                                  # [B, C, MAX_CTX+T, H, W], [B, MAX_CTX+T, 5]
    acts = act[:, MAX_CTX - keep:] if a["actions"] else None         # recorded controller inputs, aligned with ctx
    ctx = x[:, :, MAX_CTX - keep:MAX_CTX]
    anchors = None
    if args.anchor_every > 0:
        every = max(1, int(round(args.anchor_every * fps)))
        tgt = x[:, :, MAX_CTX - keep:]                               # frame 0 = first context frame
        anchors = (tgt, list(range(keep - 1 + every, tgt.shape[2], every)))
    with torch.no_grad():
        g = rollout(model, ctx, nblk, args.steps, acts, block, window, ctx_t=args.ctx_t,
                    seed=args.seed + i, anchors=anchors)
    for k in range(x.shape[0]):
        real_all.append(decode(vae, x[k, :, MAX_CTX:]))
        gen_all.append(decode(vae, g[k]))
        last_all.append(decode(vae, x[k, :, MAX_CTX - 1:MAX_CTX])[0])
    print(f"  {len(gen_all)}/{len(starts)}", flush=True)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez(args.out, real=np.stack(real_all), gen=np.stack(gen_all), context_last=np.stack(last_all),
         fps=fps, ckpt=str(args.ckpt), anchor_every=args.anchor_every)
print("wrote", args.out, flush=True)
