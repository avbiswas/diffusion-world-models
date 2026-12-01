"""Train the frame VAE with a perceptual loss (runs on Apple MPS, CUDA or CPU).

loss = lpips_w * LPIPS(vgg)          perceptual: the main term (DFC-VAE idea, modern LPIPS form)
     + l1_w    * |x - x̂|             small anchor: perceptual-only losses drift in colour/brightness
     + kl_w    * KL                  tiny, just keeps the latent space smooth for the DiT
     + gan_w   * PatchGAN hinge      optional, from --gan-start on (VQGAN / SD-VAE recipe)

Trains on random 128x128 crops (about 4x faster on MPS) and evaluates on full 256x144 frames.

  uv run python vae/train.py                      # defaults
  uv run python vae/train.py --resume runs/vae/last.pt
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import lpips
from torchvision.utils import save_image
from model import VAE, PatchDisc

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--out", default=str(ROOT / "runs" / "vae"))
p.add_argument("--steps", type=int, default=40_000)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--lpips-w", type=float, default=1.0)
p.add_argument("--l1-w", type=float, default=0.1)
p.add_argument("--kl-w", type=float, default=1e-6)
p.add_argument("--gan-w", type=float, default=0.1)
p.add_argument("--gan-start", type=int, default=25_000, help="-1 disables the GAN")
p.add_argument("--z", type=int, default=8)
p.add_argument("--crop", type=int, default=128, help="random square crops for training; 0 = full frame")
p.add_argument("--resume", default=None)
p.add_argument("--log-every", type=int, default=100)
p.add_argument("--sample-every", type=int, default=1000)
p.add_argument("--ckpt-every", type=int, default=2000)
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

# ---- data: usable frames, train split for training, val split for eval ----
acts = pd.read_parquet(ROOT / "dataset" / "actions.parquet")
frames = np.load(ROOT / "dataset" / "frames_256x144.npy", mmap_mode="r")
train_idx = acts.index[(acts.split == "train") & acts.usable].to_numpy()
val_idx = acts.index[(acts.split == "val") & acts.usable].to_numpy()
rng = np.random.default_rng(0)
val_fixed = np.sort(rng.choice(val_idx, 8, replace=False))


def batch(idx, train=True):
    x = torch.from_numpy(np.stack([frames[i] for i in np.sort(idx)])).to(dev)
    x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
    if train:
        m = torch.rand(len(x), device=dev) < 0.5  # mirror half the batch: fine for a frame autoencoder
        x[m] = x[m].flip(-1)
        if args.crop:  # convs don't care about frame size: train on crops, run on full frames
            c, H, W = args.crop, x.shape[2], x.shape[3]
            ys = rng.integers(0, H - c + 1, len(x)) // 8 * 8
            xs = rng.integers(0, W - c + 1, len(x)) // 8 * 8
            x = torch.stack([x[i, :, y:y + c, w:w + c] for i, (y, w) in enumerate(zip(ys, xs))])
    return x


# ---- models ----
vae = VAE(z=args.z).to(dev)
disc = PatchDisc().to(dev)
perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
opt = torch.optim.AdamW(vae.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=0.0)
opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.9))
step = 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    vae.load_state_dict(ck["vae"]); disc.load_state_dict(ck["disc"])
    opt.load_state_dict(ck["opt"]); opt_d.load_state_dict(ck["opt_d"]); step = ck["step"]
print(f"device={dev} vae={sum(p.numel() for p in vae.parameters())/1e6:.1f}M "
      f"train={len(train_idx)} val={len(val_idx)} start_step={step}")
(out / "args.json").write_text(json.dumps(vars(args), indent=2))


def save(name):
    torch.save(dict(vae=vae.state_dict(), disc=disc.state_dict(), opt=opt.state_dict(),
                    opt_d=opt_d.state_dict(), step=step, args=vars(args)), out / name)


@torch.no_grad()
def evaluate():
    vae.eval()
    xs = [batch(rng.choice(val_idx, args.bs, replace=False), train=False) for _ in range(8)]
    lp, psnr = [], []
    for x in xs:
        r = vae.decode(vae.encode(x, sample=False)[0]).clamp(-1, 1)
        lp.append(perc(r, x).mean().item())
        psnr.append((10 * torch.log10(4 / F.mse_loss(r, x, reduction="none").mean((1, 2, 3)))).mean().item())
    x = batch(val_fixed, train=False)
    r = vae.decode(vae.encode(x, sample=False)[0]).clamp(-1, 1)
    save_image(torch.cat([x, r]) * 0.5 + 0.5, out / f"recon_{step:06d}.png", nrow=8)
    vae.train()
    return float(np.mean(lp)), float(np.mean(psnr))


log = open(out / "log.jsonl", "a")
t0, run = time.time(), {}
while step < args.steps:
    x = batch(rng.choice(train_idx, args.bs, replace=False))
    r, mean, logvar = vae(x)
    l_perc = perc(r, x).mean()
    l_l1 = (r - x).abs().mean()
    l_kl = 0.5 * (mean.pow(2) + logvar.exp() - 1 - logvar).sum((1, 2, 3)).mean()
    loss = args.lpips_w * l_perc + args.l1_w * l_l1 + args.kl_w * l_kl
    use_gan = args.gan_start >= 0 and step >= args.gan_start
    if use_gan:
        l_g = -disc(r).mean()
        loss = loss + args.gan_w * l_g
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0); opt.step()

    if use_gan:  # hinge discriminator update
        d_loss = F.relu(1 - disc(x)).mean() + F.relu(1 + disc(r.detach())).mean()
        opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
        run["d"] = run.get("d", 0) + d_loss.item()

    for k, v in (("loss", loss), ("lpips", l_perc), ("l1", l_l1), ("kl", l_kl)):
        run[k] = run.get(k, 0) + v.item()
    step += 1

    if step % args.log_every == 0:
        rec = {k: round(v / args.log_every, 5) for k, v in run.items()}
        rec.update(step=step, it_s=round(args.log_every / (time.time() - t0), 2), gan=use_gan)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        run, t0 = {}, time.time()
    if step % args.sample_every == 0:
        lp, ps = evaluate()
        rec = dict(step=step, val_lpips=round(lp, 4), val_psnr=round(ps, 2))
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if step % args.ckpt_every == 0:
        save("last.pt")
        (out / "ckpts").mkdir(exist_ok=True)
        torch.save(dict(vae=vae.state_dict(), step=step, args=vars(args)),
                   out / "ckpts" / f"vae_{step:06d}.pt")  # weights only, kept for progress shots
save("last.pt")
