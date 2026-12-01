"""After training: measure latent mean/std on train frames, store shift/scale in the checkpoint,
and write runs/vae/vae.pt (weights only) for the DiT to load.

  uv run python vae/calibrate.py runs/vae/last.pt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from model import VAE

ROOT = Path(__file__).resolve().parents[1]
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
ck = torch.load(sys.argv[1], map_location=dev)
vae = VAE(z=ck["args"]["z"]).to(dev).eval()
vae.load_state_dict(ck["vae"])

acts = pd.read_parquet(ROOT / "dataset" / "actions.parquet")
frames = np.load(ROOT / "dataset" / "frames_256x144.npy", mmap_mode="r")
idx = np.sort(np.random.default_rng(0).choice(acts.index[(acts.split == "train") & acts.usable], 2048, replace=False))
zs = []
with torch.no_grad():
    for i in range(0, len(idx), 64):
        x = torch.from_numpy(np.stack([frames[j] for j in idx[i:i + 64]])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        zs.append(vae.encode(x, sample=False)[0].cpu())
z = torch.cat(zs)
vae.shift.fill_(z.mean().item()); vae.scale.fill_(1.0 / z.std().item())
print(f"latent mean {z.mean():.4f} std {z.std():.4f} -> shift {vae.shift.item():.4f} scale {vae.scale.item():.4f}")
torch.save(dict(vae=vae.state_dict(), z=vae.z), Path(sys.argv[1]).parent / "vae.pt")
