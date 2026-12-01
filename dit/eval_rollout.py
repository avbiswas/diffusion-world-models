"""Model-agnostic rollout eval: scores any generator from its frames alone.

Input: one or more .npz files, each with
  real [N, T, H, W, 3] uint8, gen [N, T, H, W, 3] uint8, context_last [N, H, W, 3] uint8, fps
(real/gen = the T frames after the same "now" frame; any model can write this; gen_rollouts.py
does it for our checkpoints). All files should share the same real clips to be comparable.

Metrics, on DINOv2 (ViT-S/14) image embeddings, per time after "now":
  realism  KID x1000 between generated and real frames in each 2 s bin (lower = more real-looking).
           KID instead of FID: unbiased and stable with ~64 clips. Noise floor = KID between two
           halves of the real clips in the same bin.
  drift    mean cosine similarity of each frame to the last context frame, for generated AND real
           frames. Real footage drifts too (you drive somewhere); a good model tracks the real curve,
           a model that "teleports" drops below it.
  sharpness Laplacian variance of generated / real frames per frame (1.0 = as detailed as real).
           Our models "melt" by piling up high-frequency junk, so the ratio CLIMBS above 1 as a rollout
           degrades (blur would push it below 1). Tracks exposure-bias damage that DINO misses.
  fidelity (optional, --fidelity) LPIPS to the real frame at the same time. Only meaningful when the
           generator is told where to go (anchors / actions); otherwise a different plausible future
           is not an error.

  uv run python dit/eval_rollout.py results/eval/uncond.npz results/eval/long.npz --out results/eval
"""
import argparse, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import cv2

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--out", default="results/eval")
p.add_argument("--bin", type=float, default=2.0, help="seconds per realism bin")
p.add_argument("--fidelity", action="store_true")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]


@torch.no_grad()
def embed(frames):
    """frames [M, H, W, 3] uint8 -> [M, 384] L2-normalised DINOv2 CLS embeddings."""
    out = []
    for i in range(0, len(frames), 128):
        x = torch.from_numpy(frames[i:i + 128]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(224, 392), mode="bilinear", antialias=True, align_corners=False)
        out.append(F.normalize(dino((x - MEAN) / STD).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def kid(a, b):
    """Unbiased MMD^2 with the cubic polynomial kernel (KID), a/b: [n, d]."""
    d = a.shape[1]
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
    n, m = len(a), len(b)
    return ((kaa.sum() - np.trace(kaa)) / (n * (n - 1)) + (kbb.sum() - np.trace(kbb)) / (m * (m - 1))
            - 2 * kab.mean())


lp = None
if args.fidelity:
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

results, real_drift = {}, None
for f in args.files:
    z = np.load(f)
    real, gen, last, fps = z["real"], z["gen"], z["context_last"], float(z["fps"])
    N, T = real.shape[:2]
    er = embed(real.reshape(-1, *real.shape[2:])).reshape(N, T, -1)
    eg = embed(gen.reshape(-1, *gen.shape[2:])).reshape(N, T, -1)
    el = embed(last)
    drift_g = np.einsum("ntd,nd->nt", eg, el).mean(0)
    drift_r = np.einsum("ntd,nd->nt", er, el).mean(0)
    real_drift = drift_r if real_drift is None else real_drift
    per = int(round(args.bin * fps))
    bins = []
    for b0 in range(0, T, per):
        r, g = er[:, b0:b0 + per].reshape(-1, er.shape[-1]), eg[:, b0:b0 + per].reshape(-1, eg.shape[-1])
        half = N // 2
        floor = kid(er[:half, b0:b0 + per].reshape(-1, er.shape[-1]), er[half:, b0:b0 + per].reshape(-1, er.shape[-1]))
        bins.append(dict(t0=b0 / fps, t1=min(T, b0 + per) / fps, kid=float(1000 * kid(g, r)), kid_floor=float(1000 * floor)))
    lap = lambda fr: cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    sh_g = np.array([[lap(gen[n, t]) for t in range(T)] for n in range(N)]).mean(0)
    sh_r = np.array([[lap(real[n, t]) for t in range(T)] for n in range(N)]).mean(0)
    res = dict(file=f, n=int(N), fps=fps, drift_gen=drift_g.tolist(), drift_real=drift_r.tolist(), realism=bins,
               sharp_gen=sh_g.tolist(), sharp_real=sh_r.tolist(), sharp_ratio=(sh_g / sh_r).tolist())
    if lp is not None:
        with torch.no_grad():
            d = []
            for t in range(T):
                a_ = torch.from_numpy(real[:, t]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
                b_ = torch.from_numpy(gen[:, t]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
                d.append(float(lp(a_, b_).mean()))
        res["lpips"] = d
    name = Path(f).stem
    results[name] = res
    print(f"\n{name}  (N={N}, {T / fps:.0f} s at {fps:g} fps)")
    print("  realism KIDx1000 per bin: " + "  ".join(f"{b['t0']:.0f}-{b['t1']:.0f}s {b['kid']:.1f}" for b in bins)
          + f"   (real-vs-real floor ~{np.mean([b['kid_floor'] for b in bins]):.1f})")
    for s in (2, 4, 8, int(T / fps)):
        i = min(T - 1, int(s * fps) - 1)
        print(f"  drift @{s:>2}s: gen {drift_g[i]:.3f}  real {drift_r[i]:.3f}   sharpness ratio {sh_g[i] / sh_r[i]:.2f}")

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
(out / "metrics.json").write_text(json.dumps(results, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ncol = 3 if args.fidelity else 2   # drift | sharpness | fidelity (KID stays in metrics.json)
fig, ax = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4))
for name, r in results.items():
    t = (np.arange(len(r["drift_gen"])) + 1) / r["fps"]
    ax[0].plot(t, r["drift_gen"], label=name)
    ax[1].plot(t, np.convolve(r["sharp_ratio"], np.ones(5) / 5, mode="same"), label=name)
    if args.fidelity:
        ax[2].plot(t, r["lpips"], label=name)
first = next(iter(results.values()))
ax[0].plot((np.arange(len(real_drift)) + 1) / first["fps"], real_drift, "k--", label="real footage")
ax[1].axhline(1.0, color="k", ls="--", label="real footage")
ax[0].set(title="drift: similarity to last real frame", xlabel="seconds after context", ylabel="cosine (DINOv2)")
ax[1].set(title="melting: sharpness gen / real (1 = real)", xlabel="seconds after context", ylabel="Laplacian-variance ratio")
if args.fidelity:
    ax[2].set(title="fidelity: LPIPS to the real frame", xlabel="seconds after context", ylabel="LPIPS (lower = closer)")
for a_ in ax:
    a_.grid(alpha=0.3); a_.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out / "eval_curves.png", dpi=130)
print("\nwrote", out / "metrics.json", "and", out / "eval_curves.png")
