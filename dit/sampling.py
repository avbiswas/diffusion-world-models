"""Autoregressive rollout with diffusion forcing + helpers to decode and write videos.

Rollout: keep the last `ctx` frames as (almost) clean context, append a block of pure noise,
denoise only that block with Euler steps of the flow ODE, slide the window, repeat.
"""
import importlib.util, subprocess
from pathlib import Path
import numpy as np, torch, cv2

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("vae_model", ROOT / "vae" / "model.py")
_vae_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_vae_mod)
VAE = _vae_mod.VAE  # loaded by path: dit/model.py would shadow vae/model.py


def load_vae(dev):
    from hub import vae_path               # runs/vae/vae.pt, downloaded from the Hub if missing
    ck = torch.load(vae_path(), map_location=dev)
    v = VAE(z=ck["z"]).to(dev).eval()
    v.load_state_dict(ck["vae"])
    return v


@torch.no_grad()
def rollout(model, ctx, n_blocks, steps=8, actions=None, block=4, window=24, ctx_t=0.02, seed=0, anchors=None):
    """ctx: [B, C, Fc, H, W] real latents (Fc >= window - block).
    actions: [B, Fc + n_blocks*block, 5] or None.
    anchors: (frames [B, C, N, H, W], indices) for an anchor model: frames[:, :, i] is the target for
      absolute frame i (counted from the start of ctx). Each block aims at the next anchor at or after
      its last frame, if it is within the model's reach; otherwise the null anchor.
    Returns generated latents [B, C, n_blocks*block, H, W]."""
    g = torch.Generator(device=ctx.device).manual_seed(seed)
    B, C, _, H, W = ctx.shape
    hist = ctx
    keep = window - block
    out = []
    for b in range(n_blocks):
        c = hist[:, :, -keep:]
        c = (1 - ctx_t) * c + ctx_t * torch.randn(c.shape, generator=g, device=c.device)  # match training aug
        x = torch.randn((B, C, block, H, W), generator=g, device=ctx.device)
        a = None
        if actions is not None:
            end = hist.shape[2] + block
            a = actions[:, end - window:end]
        akw = {}
        if anchors is not None and getattr(model, "anchor_mode", None) == "multi":
            # next K anchors from the first frame of this block onward, within the model's reach
            last = hist.shape[2] + block - 1
            nxt = [i for i in sorted(anchors[1]) if i >= last - block + 1 and i - last <= model.anchor_max_ahead]
            K = model.anchor_slots
            nxt = nxt[:K]
            zs = torch.zeros(B, K, *anchors[0].shape[1:2], *anchors[0].shape[3:], device=ctx.device)
            ah = torch.zeros(B, K, dtype=torch.long, device=ctx.device)
            dr = torch.ones(B, K, dtype=torch.bool, device=ctx.device)
            for j, i in enumerate(nxt):
                zs[:, j], ah[:, j], dr[:, j] = anchors[0][:, :, i], i - last, False
            akw = dict(anchor=zs, ahead=ah, drop_anchor=dr)
        elif anchors is not None:
            last = hist.shape[2] + block - 1
            nxt = [i for i in sorted(anchors[1]) if i >= last and i - last <= model.anchor_max_ahead]
            if nxt:
                akw = dict(anchor=anchors[0][:, :, nxt[0]],
                           ahead=torch.full((B,), nxt[0] - last, dtype=torch.long, device=ctx.device))
        ts = torch.linspace(1, 0, steps + 1, device=ctx.device)
        for i in range(steps):
            t = torch.cat([torch.full((B, keep), ctx_t, device=ctx.device),
                           torch.full((B, block), float(ts[i]), device=ctx.device)], 1)
            v = model(torch.cat([c, x], 2), t, a, **akw)[:, :, -block:]
            x = x + (ts[i + 1] - ts[i]) * v
        out.append(x)
        hist = torch.cat([hist, x], 2)
    return torch.cat(out, 2)


@torch.no_grad()
def decode(vae, z):
    """z: [C, F, H, W] normalised latents -> uint8 frames [F, 144, 256, 3]."""
    frames = []
    for i in range(0, z.shape[1], 32):
        x = vae.from_latent(z[:, i:i + 32].permute(1, 0, 2, 3).float())
        frames.append(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(frames)


def write_video(path, panels, labels, fps=10, scale=2):
    """panels: list of [F, H, W, 3] uint8 arrays (same F) shown side by side."""
    F, H, W, _ = panels[0].shape
    bar = 20
    size = (len(panels) * W * scale, (H + bar) * scale)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(path)],
                          stdin=subprocess.PIPE)
    for f in range(F):
        top = np.zeros((bar, len(panels) * W, 3), np.uint8)
        for k, lab in enumerate(labels):
            cv2.putText(top, lab, (k * W + 5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        img = np.vstack([top, np.hstack([p[f] for p in panels])])
        ff.stdin.write(cv2.resize(img, size, interpolation=cv2.INTER_NEAREST).tobytes())
    ff.stdin.close(); ff.wait()
