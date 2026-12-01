"""Generate rollouts from a trained DiT checkpoint.

  # real vs generated, recorded actions (or none for the unconditional model)
  uv run python dit/rollout.py runs/dit_uncond/ckpts/dit_100000.pt --seconds 12
  # the split-screen demo: same start, same noise seed, steer left vs right (action model)
  uv run python dit/rollout.py runs/dit_action/ckpts/dit_100000.pt --steer-demo
"""
import argparse
from pathlib import Path
import numpy as np, torch
from model import WorldDiT
from data import Clips
from sampling import rollout, decode, load_vae, write_video

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--seconds", type=float, default=12)
p.add_argument("--clips", type=int, default=3)
p.add_argument("--split", default="test")
p.add_argument("--steps", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ctx-t", type=float, default=0.02, help="noise level kept on context while generating")
p.add_argument("--steer-demo", action="store_true")
p.add_argument("--out", default=None)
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
block, window = a["block"], a["frames"]
keep = window - block
FPS = 30 / a["stride"]
nblk = int(round(args.seconds * FPS / block))
clips = Clips(args.split, keep + nblk * block, a["stride"], in_memory=False, seed=1)
starts = clips.starts[np.linspace(0, len(clips) - 1, args.clips).astype(int)]
out = Path(args.out or Path(args.ckpt).parent.parent / "rollouts"); out.mkdir(exist_ok=True)
tag = f"{Path(args.ckpt).stem}_{args.split}_ctx{args.ctx_t}_s{args.steps}"

for k, s in enumerate(starts):
    x, act = clips.get(np.array([s]))
    x, act = x.to(dev), act.to(dev)
    ctx = x[:, :, :keep]
    if args.steer_demo:
        if not a["actions"]:
            raise SystemExit("--steer-demo needs an action-conditioned checkpoint")
        panels, labels = [], []
        for name, steer in (("steer LEFT", -1.0), ("steer RIGHT", 1.0)):
            aa = act.clone()
            aa[:, keep:, 2] = steer        # steering after the real context
            aa[:, keep:, 0] = 1.0          # throttle on
            aa[:, keep:, 1] = 0.0          # no brake
            g = rollout(model, ctx, nblk, args.steps, aa, block, window, ctx_t=args.ctx_t, seed=args.seed)  # same seed both sides
            panels.append(decode(vae, torch.cat([ctx[0], g[0]], 1))); labels.append(name)
        write_video(out / f"{tag}_steer_clip{k}.mp4", panels, labels, fps=FPS)
    else:
        g = rollout(model, ctx, nblk, args.steps, act if a["actions"] else None, block, window,
                    ctx_t=args.ctx_t, seed=args.seed)
        real = decode(vae, x[0])
        fake = decode(vae, torch.cat([ctx[0], g[0]], 1))
        write_video(out / f"{tag}_clip{k}.mp4", [real, fake], ["real", "generated"], fps=FPS)
    print("wrote clip", k, flush=True)
