"""Train the world-model DiT (flow matching + diffusion forcing) on pre-encoded latents.

  # unconditional (option 1)
  uv run python dit/train.py --out runs/dit_uncond
  # action-conditioned (option 3)
  uv run python dit/train.py --actions --out runs/dit_action
  # quick local check
  uv run python dit/train.py --smoke

Noise schedule per sample, one noise level per 4-frame block (blocks match the causal mask):
  50%  "forcing":  every block gets its own level            -> learns all context/noise mixes
  50%  "rollout":  context blocks ~ U(0, 0.1), last block any -> exactly the generation setting
Levels for denoised blocks are logit-normal (as in SD3). Loss: MSE on velocity (noise - data).
"""
import argparse, copy, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from model import WorldDiT
from data import Clips
from sampling import rollout, decode, load_vae, write_video

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--out", default=str(ROOT / "runs" / "dit_uncond"))
p.add_argument("--actions", action="store_true", help="condition on controller inputs (option 3)")
p.add_argument("--steps", type=int, default=100_000)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--warmup", type=int, default=2000)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--frames", type=int, default=12)
p.add_argument("--stride", type=int, default=6, help="source is 30 fps: 6 -> 5 fps, 12 frames = 2.4 s span")
p.add_argument("--block", type=int, default=4)
p.add_argument("--ctx-noise", type=float, default=0.1, help="rollout-mode context noise ~ U(0, this)")
p.add_argument("--sample-steps", type=int, default=20)
p.add_argument("--sample-ctx-t", type=float, default=0.02, help="context noise used for preview rollouts")
p.add_argument("--layers", type=int, default=8)
p.add_argument("--heads", type=int, default=6, help="x64 = model width")
p.add_argument("--ffn", type=int, default=None, help="default 4x width")
p.add_argument("--anchor", action="store_true", help="condition on a real future frame (cross-attention)")
p.add_argument("--anchor-mode", default="multi", choices=["multi", "concat", "xattn"])
p.add_argument("--anchor-slots", type=int, default=3, help="multi: anchors seen at once")
p.add_argument("--anchor-first", type=int, nargs=2, default=[-3, 12], help="multi: first anchor, frames past window end (neg = inside the block)")
p.add_argument("--anchor-gap", type=int, nargs=2, default=[4, 16], help="multi: frames between consecutive anchors")
p.add_argument("--anchor-inblock-p", type=float, default=0.5, help="multi: P(first anchor inside the generated block)")
p.add_argument("--anchor-loss-weight", type=float, default=10.0, help="multi: extra x0 loss on frames that have an anchor")
p.add_argument("--anchor-max", type=int, default=25, help="anchor up to this many frames past the window (25 = 5 s at 5 fps)")
p.add_argument("--drop-anchor", type=float, default=0.2, help="null anchor this often: same model also runs free")
p.add_argument("--anchor-every", type=float, default=2.0, help="seconds between anchors in preview rollouts")
p.add_argument("--drop-actions", type=float, default=0.1, help="for classifier-free guidance later")
p.add_argument("--sample-every", type=int, default=5000)
p.add_argument("--ckpt-every", type=int, default=5000)
p.add_argument("--log-every", type=int, default=100)
p.add_argument("--val-every", type=int, default=1000)
p.add_argument("--ss-p", type=float, default=0.0, help="scheduled sampling: fraction of each batch whose last "
               "context blocks are replaced by the model's own generation (0 = off)")
p.add_argument("--ss-blocks", type=int, default=2, help="scheduled sampling: regenerate 1..this many context blocks")
p.add_argument("--ss-steps", type=int, default=4, help="scheduled sampling: denoising steps for the self-generated blocks")
p.add_argument("--resume", default=None)
p.add_argument("--init-from", default=None, help="warm-start weights (EMA) from another checkpoint; "
               "a single-anchor concat checkpoint is mapped onto multi-anchor slot 1")
p.add_argument("--smoke", action="store_true", help="tiny model, few steps, CPU/MPS friendly")
p.add_argument("--compile", action="store_true")
args = p.parse_args()

if args.smoke:
    args.steps, args.bs, args.sample_every, args.ckpt_every, args.log_every, args.warmup = 30, 2, 30, 30, 10, 5
    args.val_every = 15
    args.out = str(ROOT / "runs" / "dit_smoke")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
out = Path(args.out); (out / "ckpts").mkdir(parents=True, exist_ok=True); (out / "samples").mkdir(exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(args), indent=2))

cfg = dict(num_layers=2, num_attention_heads=2) if args.smoke else \
    dict(num_layers=args.layers, num_attention_heads=args.heads, ffn_dim=args.ffn or args.heads * 64 * 4)
MULTI = (args.anchor_slots, *args.anchor_first, *args.anchor_gap, args.anchor_inblock_p) if args.anchor and args.anchor_mode == "multi" else None
if MULTI:
    args.anchor_max = args.anchor_first[1] + (args.anchor_slots - 1) * args.anchor_gap[1]
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
model = WorldDiT(use_actions=args.actions, use_anchor=args.anchor, anchor_max_ahead=args.anchor_max,
                 anchor_mode=args.anchor_mode, anchor_slots=args.anchor_slots,
                 num_frame_per_block=args.block, **cfg).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01,
                        fused=dev == "cuda")
step = 0
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
if args.init_from and not args.resume:
    src = torch.load(args.init_from, map_location="cpu")["ema"]
    dst = model.state_dict()
    copied, mapped = 0, []
    with torch.no_grad():
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k].copy_(v); copied += 1
        w_old, w_new = src.get("backbone.patch_embedding.weight"), dst["backbone.patch_embedding.weight"]
        if w_old is not None and w_old.shape != w_new.shape:
            # [noisy | anchor | mask] -> [noisy | slot1 anchor | slot1 mask | other slots = 0]
            w_new.zero_(); w_new[:, :w_old.shape[1]].copy_(w_old); mapped.append("patch_embedding")
        if "ahead_embed.0.weight" in src and "dist_embed.weight" in dst:
            e_old, e_new, off = src["ahead_embed.0.weight"], dst["dist_embed.weight"], model.dist_off
            n = min(len(e_old), len(e_new) - off)
            e_new[off:off + n].copy_(e_old[:n]); e_new[:off].copy_(e_old[0])   # negative distances start as 0
            dst["dist_mlp.1.weight"].copy_(src["ahead_embed.2.weight"]); dst["dist_mlp.1.bias"].copy_(src["ahead_embed.2.bias"])
            mapped.append("ahead_embed->dist_embed")
    model.load_state_dict(dst); ema.load_state_dict(dst)
    print(f"init from {args.init_from}: {copied} tensors copied, mapped {mapped}", flush=True)
fwd = torch.compile(model) if args.compile else model

A_MAX = args.anchor_max if args.anchor else 0
train = Clips("train", args.frames, args.stride, in_memory=not args.smoke, device=dev if dev == "cuda" else None,
              anchor_max=A_MAX, multi=MULTI)
FPS = 30 / args.stride
N_PREVIEW = int(round(12 * FPS / args.block))                         # 12 s of rollout
val = Clips("val", args.frames + N_PREVIEW * args.block, args.stride, in_memory=False, seed=1)  # long clips for previews
n_params = sum(p.numel() for p in model.parameters()) / 1e6
print(f"device={dev} params={n_params:.1f}M actions={args.actions} anchor={args.anchor} train_clips={len(train)} "
      f"val_clips={len(val)} start={step}", flush=True)
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
nb = args.frames // args.block


def noise_levels(B):
    lvl = torch.sigmoid(torch.randn(B, nb, device=dev))                   # logit-normal
    rollout_mode = torch.rand(B, device=dev) < 0.5
    ctx = torch.rand(B, nb - 1, device=dev) * args.ctx_noise
    lvl[rollout_mode, :-1] = ctx[rollout_mode]
    return lvl.repeat_interleave(args.block, 1)                           # [B, F]


@torch.no_grad()
def self_context(x, a, akw, sel):
    """Scheduled sampling. For samples `sel`, regenerate the last k context blocks (k in 1..ss_blocks)
    with the EMA model, one block at a time from the (real) blocks before them, exactly like a rollout.
    The target block stays real, so the model learns to continue cleanly from its own imperfect frames."""
    k = int(torch.randint(1, min(args.ss_blocks, nb - 2) + 1, (1,)))
    xs = x[sel].clone()
    ts = torch.linspace(1, 0, args.ss_steps + 1, device=dev)
    for j in range(nb - 1 - k, nb - 1):                                     # context blocks to replace
        c0, end = j * args.block, (j + 1) * args.block
        kw = {}
        if args.anchor:                                                     # anchors are relative to the window end
            shift = x.shape[2] - end
            kw = dict(anchor=akw["anchor"][sel], ahead=akw["ahead"][sel] + shift, drop_anchor=akw["drop_anchor"][sel])
        act = a[sel][:, :end] if args.actions else None
        z = torch.randn_like(xs[:, :, c0:end])
        ctx = xs[:, :, :c0]
        ctx = (1 - args.sample_ctx_t) * ctx + args.sample_ctx_t * torch.randn_like(ctx)
        for i in range(args.ss_steps):
            tv = torch.cat([torch.full((len(xs), c0), args.sample_ctx_t, device=dev),
                            torch.full((len(xs), args.block), float(ts[i]), device=dev)], 1)
            with torch.autocast(**amp):
                v = ema(torch.cat([ctx, z], 2), tv, act, **kw)[:, :, -args.block:]
            z = z + (ts[i + 1] - ts[i]) * v.float()
        xs[:, :, c0:end] = z
    x = x.clone()
    x[sel] = xs
    return x


def lr_at(s):
    if s < args.warmup:
        return args.lr * s / args.warmup
    return args.lr * 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / max(1, args.steps - args.warmup)))


vae = None
val_starts = val.starts[np.linspace(0, len(val.starts) - 1, 3).astype(int)] if len(val) else []


def preview():
    global vae
    if not len(val_starts):
        return
    vae = vae or load_vae(dev)
    x, a = val.get(np.array(val_starts))
    x, a = x.to(dev), a.to(dev)
    keep = args.frames - args.block
    nblk = 2 if args.smoke else N_PREVIEW
    kw = dict(steps=args.sample_steps, ctx_t=args.sample_ctx_t, actions=a if args.actions else None,
              block=args.block, window=args.frames)
    gen = rollout(ema, x[:, :, :keep], nblk, **kw)
    if args.anchor:                       # same start, same noise, real frames every anchor_every s as targets
        every = max(1, int(round(args.anchor_every * FPS)))
        idx = list(range(keep - 1 + every, x.shape[2], every))
        gen_a = rollout(ema, x[:, :, :keep], nblk, anchors=(x, idx), **kw)
    for k in range(len(val_starts)):
        real = decode(vae, x[k, :, :keep + nblk * args.block])
        fake = decode(vae, torch.cat([x[k, :, :keep], gen[k]], 1))
        panels, labels = [real, fake], ["real", f"free (first {keep / FPS:.1f}s = real context)"]
        if args.anchor:
            panels.append(decode(vae, torch.cat([x[k, :, :keep], gen_a[k]], 1)))
            labels.append(f"anchored (real frame every {args.anchor_every:g}s)")
        write_video(out / "samples" / f"step{step:06d}_clip{k}.mp4", panels, labels, fps=FPS)


# fixed validation batch: same clips, noise and levels every time, so val loss is comparable
_vclips = Clips("val", args.frames, args.stride, in_memory=False, seed=2, anchor_max=A_MAX, multi=MULTI)
_g = torch.Generator().manual_seed(0)
_vstarts = np.random.default_rng(0).choice(_vclips.starts, 4 if args.smoke else 256, replace=False)
_vb = _vclips.get(np.sort(_vstarts))
_vx, _va = _vb[:2]
_vz, _vk = _vb[2:] if args.anchor else (torch.zeros(len(_vx)), torch.zeros(len(_vx)).long())
_vn = torch.randn(_vx.shape, generator=_g)
_vt_gen = torch.cat([torch.full((len(_vx), args.frames - args.block), 0.05),          # generation setting:
                     torch.rand(len(_vx), 1, generator=_g).repeat(1, args.block)], 1)  # clean ctx, noisy block


@torch.no_grad()
def anchor_x0_loss(v, xt, t, z, k, drop=None):
    """Extra loss for multi anchors: where an anchor sits inside the generated block, the predicted
    clean frame there (x0 = xt - t * v) must match it. Returns (loss, number of anchored frames)."""
    Fn = xt.shape[2]
    x0 = (xt - t[:, None, :, None, None] * v).permute(0, 2, 1, 3, 4)          # [B, F, C, H, W]
    idx = (Fn - 1 + k).clamp(0, Fn - 1)                                     # [B, K]
    sel = x0[torch.arange(len(k), device=k.device)[:, None], idx]           # [B, K, C, H, W]
    valid = (k <= 0) & (k >= -(args.block - 1))
    if drop is not None:
        valid = valid & ~drop
    err = ((sel.float() - z) ** 2).mean(dim=(2, 3, 4))
    n = valid.sum()
    return (err * valid).sum() / n.clamp(min=1), n


def val_loss():
    tot_all, tot_blk, tot_anc, tot_ax0, n_ax0 = 0.0, 0.0, 0.0, 0.0, 0
    for i in range(0, len(_vx), 32):
        x, a, n, t, z, k = (v[i:i + 32].to(dev) for v in (_vx, _va, _vn, _vt_gen, _vz, _vk))
        tt = t[:, None, :, None, None]
        with torch.autocast(**amp):
            v = ema((1 - tt) * x + tt * n, t, a if args.actions else None)          # free (null anchor)
            if args.anchor:
                va = ema((1 - tt) * x + tt * n, t, a if args.actions else None, anchor=z, ahead=k)
                if MULTI:
                    lx, nx = anchor_x0_loss(va.float(), (1 - tt) * x + tt * n, t, z, k)
                    tot_ax0 += float(lx) * int(nx); n_ax0 += int(nx)
        err = (v.float() - (n - x)) ** 2
        tot_all += err.mean().item() * len(x)
        tot_blk += err[:, :, -args.block:].mean().item() * len(x)   # loss on the generated block only
        if args.anchor:
            tot_anc += ((va.float() - (n - x)) ** 2)[:, :, -args.block:].mean().item() * len(x)
    return tot_all / len(_vx), tot_blk / len(_vx), tot_anc / len(_vx), tot_ax0 / max(1, n_ax0)


log = open(out / "log.jsonl", "a")
t0, run, run_a = time.time(), torch.zeros((), device=dev), torch.zeros((), device=dev)
ema_p, model_p = list(ema.parameters()), list(model.parameters())
while step < args.steps:
    batch = [b.to(dev, non_blocking=True) for b in train.sample(args.bs)]
    x, a = batch[:2]
    akw = {}
    if args.anchor:
        if MULTI:   # whole sample free with p=drop_anchor, else each slot dropped with p=0.3
            B_ = x.shape[0]
            adrop = (torch.rand(B_, 1, device=dev) < args.drop_anchor) | (torch.rand(B_, args.anchor_slots, device=dev) < 0.3)
        else:
            adrop = torch.rand(x.shape[0], device=dev) < args.drop_anchor
        akw = dict(anchor=batch[2], ahead=batch[3], drop_anchor=adrop)
    t = noise_levels(x.shape[0])
    if args.ss_p > 0:
        sel = torch.rand(x.shape[0], device=dev) < args.ss_p
        if sel.any():
            x = self_context(x, a, akw, sel)
            # these samples are in the generation setting: lightly-noised context, any level on the target block
            nctx = (nb - 1) * args.block
            t[sel, :nctx] = (torch.rand(int(sel.sum()), nb - 1, device=dev) * args.ctx_noise).repeat_interleave(args.block, 1)
    n = torch.randn_like(x)
    tt = t[:, None, :, None, None]
    xt = (1 - tt) * x + tt * n
    drop = torch.rand(x.shape[0], device=dev) < args.drop_actions
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    with torch.autocast(**amp):
        v = fwd(xt, t, a if args.actions else None, drop if args.actions else None, **akw)
    loss = F.mse_loss(v.float(), n - x)
    if MULTI and args.anchor_loss_weight > 0:
        aloss, _ = anchor_x0_loss(v.float(), xt, t, batch[2], batch[3], adrop)
        loss = loss + args.anchor_loss_weight * aloss
        run_a += aloss.detach()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema_p, model_p, 1 - args.ema)
        run += loss.detach()                                              # no per-step GPU sync
    step += 1
    if step % args.log_every == 0:
        run = run.item()
        rec = dict(step=step, loss=round(run / args.log_every, 5), grad_norm=round(float(gn), 3),
                   lr=round(lr_at(step), 7), it_s=round(args.log_every / (time.time() - t0), 2))
        if MULTI:   # "loss" above is the total; the anchor term on its own:
            rec["anchor_loss"] = round(run_a.item() / args.log_every, 5)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if not math.isfinite(run):
            raise SystemExit("loss is not finite")
        run, run_a, t0 = torch.zeros((), device=dev), torch.zeros((), device=dev), time.time()
    if step % args.val_every == 0 or step == args.steps:
        va, vb, vc, vd = val_loss()
        rec = dict(step=step, val_loss=round(va, 5), val_loss_next_block=round(vb, 5))
        if args.anchor:
            rec["val_loss_next_block_anchored"] = round(vc, 5)
        if MULTI:
            rec["val_anchor_loss"] = round(vd, 5)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if step % args.ckpt_every == 0 or step == args.steps:
        state = dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                     args=vars(args), cfg=model.cfg)
        torch.save(state, out / "last.pt")
        torch.save(dict(ema=ema.state_dict(), step=step, args=vars(args), cfg=model.cfg),
                   out / "ckpts" / f"dit_{step:06d}.pt")              # kept, for the video
    if step % args.sample_every == 0 or step == args.steps:
        preview()
        t0 = time.time()
print("done", flush=True)
