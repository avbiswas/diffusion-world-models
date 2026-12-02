"""Generate rollouts from a trained DiT checkpoint.

Default output is RAW: one unlabeled video per stream at native latent-decode resolution (256x144),
near-lossless H.264, plus an .npz of the uint8 frames, so they can be composited freely later.
  <out>/<tag>_clipK_real.mp4         real footage (first `keep` frames = the shared context)
  <out>/<tag>_clipK_free.mp4         generated with no conditioning (context + rollout)
  <out>/<tag>_clipK_anchored.mp4     anchor models: real frames every --anchor-every s as targets
  <out>/<tag>_clipK_actions.mp4      action models: driven by the recorded controller inputs
  <out>/<tag>_clipK_gas.mp4 / _brake.mp4              --pedal-demo (R2 vs L2, same start, same noise)
  <out>/<tag>_clipK_steerLEFT.mp4 / _steerRIGHT.mp4   --steer-demo (same start, same noise seed)
  <out>/<tag>_clipK.npz              all of the above as arrays + fps, keep, anchor indices
--composite also writes the old labelled side-by-side preview.

Models come from the Hugging Face Hub by name (weights + the dataset files are downloaded on first
use), or from a local training checkpoint:
  uv run python dit/rollout.py uncond --seconds 30 --clips 6
  uv run python dit/rollout.py multi --anchor-every 2              # anchor models
  uv run python dit/rollout.py action --steer-demo                 # action models
  uv run python dit/rollout.py runs/dit_long_ss/ckpts/dit_008000.pt
"""
import argparse, subprocess
from pathlib import Path
import numpy as np, torch
from hub import load_world_model, ensure_data, MODELS
from data import Clips
from sampling import rollout, decode, load_vae, write_video

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("ckpt", help="Hub model name (" + ", ".join(MODELS) + ") or a local dit_XXXXXX.pt")
p.add_argument("--seconds", type=float, default=12)
p.add_argument("--clips", type=int, default=3)
p.add_argument("--split", default="test")
p.add_argument("--steps", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ctx-t", type=float, default=0.02, help="noise level kept on context while generating")
p.add_argument("--anchor-every", type=float, default=2.0, help="anchor models: seconds between real anchor frames")
p.add_argument("--steer-demo", action="store_true")
p.add_argument("--pedal-demo", action="store_true", help="action models: full R2 (gas) vs full L2 (brake), recorded steering")
p.add_argument("--composite", action="store_true", help="also write the labelled side-by-side preview")
p.add_argument("--out", default=None)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

model, a = load_world_model(args.ckpt, dev)     # Hub name (uncond, multi, action, ...) or a local .pt
ensure_data()
vae = load_vae(dev)
block, window = a["block"], a["frames"]
keep = window - block
FPS = 30 / a["stride"]
nblk = int(round(args.seconds * FPS / block))
clips = Clips(args.split, keep + nblk * block, a["stride"], in_memory=False, seed=1)
starts = clips.starts[np.linspace(0, len(clips) - 1, args.clips).astype(int)]
_ck = Path(args.ckpt)
if _ck.suffix == ".pt":
    run_name = _ck.parent.parent.name if _ck.parent.name == "ckpts" else _ck.parent.name
    tag = f"{run_name}_{_ck.stem}_{args.split}"
    default_out = _ck.parent.parent / "rollouts" if _ck.parent.name == "ckpts" else _ck.parent / "rollouts"
else:
    tag, default_out = f"{args.ckpt}_{args.split}", ROOT / "outputs" / args.ckpt
out = Path(args.out or default_out); out.mkdir(parents=True, exist_ok=True)


def write_raw(path, frames, fps):
    """frames [F, H, W, 3] uint8 RGB -> near-lossless H.264 (editor-friendly yuv420p)."""
    F, H, W, _ = frames.shape
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "8", "-preset", "slow",
                           "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    ff.stdin.write(np.ascontiguousarray(frames).tobytes()); ff.stdin.close(); ff.wait()


with torch.no_grad():
    for k, s in enumerate(starts):
        x, act = clips.get(np.array([s]))
        x, act = x.to(dev), act.to(dev)
        ctx = x[:, :, :keep]
        kw = dict(ctx_t=args.ctx_t, seed=args.seed)          # same noise seed for every stream of a clip
        streams = {"real": decode(vae, x[0])}
        gen = lambda acts=None, anchors=None: decode(vae, torch.cat(
            [ctx[0], rollout(model, ctx, nblk, args.steps, acts, block, window, anchors=anchors, **kw)[0]], 1))
        meta = {}
        inputs = {"real": act[0].cpu().numpy()}
        if args.pedal_demo:
            if not a["actions"]:
                raise SystemExit("--pedal-demo needs an action-conditioned checkpoint")
            for name, thr, brk in (("gas", 1.0, 0.0), ("brake", 0.0, 1.0)):
                aa = act.clone()
                aa[:, keep:, 0] = thr          # R2
                aa[:, keep:, 1] = brk          # L2 / X
                streams[name] = gen(aa); inputs[name] = aa[0].cpu().numpy()
        elif args.steer_demo:
            if not a["actions"]:
                raise SystemExit("--steer-demo needs an action-conditioned checkpoint")
            for name, steer in (("steerLEFT", -1.0), ("steerRIGHT", 1.0)):
                aa = act.clone()
                aa[:, keep:, 2] = steer        # steering after the real context
                aa[:, keep:, 0] = 1.0          # throttle on
                aa[:, keep:, 1] = 0.0          # no brake
                streams[name] = gen(aa); inputs[name] = aa[0].cpu().numpy()
        else:
            streams["free"] = gen()
            if a["actions"]:
                streams["actions"] = gen(act)
            if a.get("anchor"):
                every = max(1, int(round(args.anchor_every * FPS)))
                idx = list(range(keep - 1 + every, x.shape[2], every))
                streams["anchored"] = gen(act if a["actions"] else None, (x, idx))
                meta["anchor_frames"] = np.array(idx)
        for name, fr in streams.items():
            write_raw(out / f"{tag}_clip{k}_{name}.mp4", fr, FPS)
        np.savez_compressed(out / f"{tag}_clip{k}.npz", fps=FPS, keep=keep, **meta,
                            **{n: fr for n, fr in streams.items()},
                            **{f"actions_{n}": v for n, v in inputs.items()})
        if args.composite:
            write_video(out / f"{tag}_clip{k}_preview.mp4", list(streams.values()), list(streams.keys()), fps=FPS)
        print(f"wrote clip {k}: {', '.join(streams)}", flush=True)
