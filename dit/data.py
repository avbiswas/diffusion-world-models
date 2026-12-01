"""Clip sampling from dataset/latents.npy.

A clip is `frames` latents taken every `stride` source frames (stride 3 -> 10 fps), entirely
inside one episode, all usable, all in the requested split. Actions are the per-frame controller
state at the same frames.
"""
from pathlib import Path
import numpy as np, pandas as pd, torch
from model import ACTION_KEYS

ROOT = Path(__file__).resolve().parents[1]


class Clips:
    def __init__(self, split="train", frames=24, stride=3, in_memory=True, seed=0, device=None, anchor_max=0,
                 multi=None):
        acts = pd.read_parquet(ROOT / "dataset" / "actions.parquet")
        lat = np.load(ROOT / "dataset" / "latents.npy", mmap_mode="r")
        self.lat = np.asarray(lat) if in_memory else lat
        self.act = acts[ACTION_KEYS].to_numpy(np.float32)
        self.frames, self.stride = frames, stride
        self.anchor_max = anchor_max               # >0: also return a future frame up to this many frames ahead
        # multi=(K, first_lo, first_hi, gap_lo, gap_hi): K anchors, the first at first_lo..first_hi frames
        # past the window's last frame (negative = inside the window), then gaps of gap_lo..gap_hi
        self.multi = multi
        if multi:
            K, f_lo, f_hi, g_lo, g_hi = multi[:5]
            self.inblock_p = multi[5] if len(multi) > 5 else None   # P(first anchor inside the block, i.e. <= 0)
            self.anchor_max = anchor_max = max(0, f_hi + (K - 1) * g_hi)
        span = (frames - 1 + anchor_max) * stride + 1
        ok = (acts.split == split).to_numpy() & acts.usable.to_numpy()
        ep = acts.episode_id.to_numpy()
        # start i is valid if every frame in [i, i+span) is ok and in the same episode
        bad = np.r_[0, np.cumsum(~ok)]
        n = len(acts) - span + 1
        all_ok = (bad[span:span + n] - bad[:n]) == 0
        same_ep = ep[:n] == ep[span - 1:span - 1 + n]
        self.starts = np.where(all_ok & same_ep)[0]
        self.rng = np.random.default_rng(seed)
        self.split = split
        self.device = device
        if device is not None:                      # whole dataset on the GPU: no CPU gather per step
            self.lat_t = torch.from_numpy(np.asarray(lat)).to(device)
            self.act_t = torch.from_numpy(self.act).to(device)
            self.starts_t = torch.from_numpy(self.starts).to(device)
            self.offs_t = torch.arange(frames, device=device) * stride

    def __len__(self):
        return len(self.starts)

    def get(self, starts, ahead=None):
        idx = starts[:, None] + np.arange(self.frames)[None] * self.stride  # [B, F]
        x = torch.from_numpy(self.lat[idx].astype(np.float32))               # [B, F, C, H, W]
        a = torch.from_numpy(self.act[idx])                                   # [B, F, 5]
        x = x.permute(0, 2, 1, 3, 4).contiguous()                             # [B, C, F, H, W]
        if not self.anchor_max:
            return x, a
        if self.multi:
            ahead = self._multi_ahead(len(starts), np) if ahead is None else np.asarray(ahead)
            ai = starts[:, None] + (self.frames - 1 + ahead) * self.stride      # [B, K]
            z = torch.from_numpy(self.lat[ai.reshape(-1)].astype(np.float32)).view(*ai.shape, *self.lat.shape[1:])
            return x, a, z, torch.from_numpy(ahead).long()
        if ahead is None:
            ahead = self.rng.integers(0, self.anchor_max + 1, len(starts))
        ai = starts + (self.frames - 1 + ahead) * self.stride
        z = torch.from_numpy(self.lat[ai].astype(np.float32))                 # [B, C, H, W]
        return x, a, z, torch.from_numpy(np.asarray(ahead)).long()

    def sample(self, batch):
        if self.device is not None:
            st = self.starts_t[torch.randint(len(self.starts_t), (batch,), device=self.device)]
            idx = st[:, None] + self.offs_t[None]
            x, a = self.lat_t[idx].float().permute(0, 2, 1, 3, 4).contiguous(), self.act_t[idx]
            if not self.anchor_max:
                return x, a
            if self.multi:
                ahead = self._multi_ahead(batch, torch)
                z = self.lat_t[st[:, None] + (self.frames - 1 + ahead) * self.stride].float()   # [B, K, C, H, W]
                return x, a, z, ahead
            ahead = torch.randint(0, self.anchor_max + 1, (batch,), device=self.device)
            z = self.lat_t[st + (self.frames - 1 + ahead) * self.stride].float()
            return x, a, z, ahead
        return self.get(self.rng.choice(self.starts, batch))

    def _multi_ahead(self, B, lib):
        K, f_lo, f_hi, g_lo, g_hi = self.multi[:5]
        if lib is torch:
            first = torch.randint(f_lo, f_hi + 1, (B, 1), device=self.device)
            if self.inblock_p is not None:
                inb = torch.rand(B, 1, device=self.device) < self.inblock_p
                first = torch.where(inb, torch.randint(f_lo, 1, (B, 1), device=self.device),
                                    torch.randint(1, f_hi + 1, (B, 1), device=self.device))
            gaps = torch.randint(g_lo, g_hi + 1, (B, K - 1), device=self.device)
            return torch.cat([first, first + gaps.cumsum(1)], 1)
        first = self.rng.integers(f_lo, f_hi + 1, (B, 1))
        if self.inblock_p is not None:
            first = np.where(self.rng.random((B, 1)) < self.inblock_p, self.rng.integers(f_lo, 1, (B, 1)),
                             self.rng.integers(1, f_hi + 1, (B, 1)))
        gaps = self.rng.integers(g_lo, g_hi + 1, (B, K - 1))
        return np.concatenate([first, first + gaps.cumsum(1)], 1)
