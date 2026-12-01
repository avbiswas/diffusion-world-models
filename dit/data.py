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
    def __init__(self, split="train", frames=24, stride=3, in_memory=True, seed=0, device=None, anchor_max=0):
        acts = pd.read_parquet(ROOT / "dataset" / "actions.parquet")
        lat = np.load(ROOT / "dataset" / "latents.npy", mmap_mode="r")
        self.lat = np.asarray(lat) if in_memory else lat
        self.act = acts[ACTION_KEYS].to_numpy(np.float32)
        self.frames, self.stride = frames, stride
        self.anchor_max = anchor_max               # >0: also return a future frame up to this many frames ahead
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
            ahead = torch.randint(0, self.anchor_max + 1, (batch,), device=self.device)
            z = self.lat_t[st + (self.frames - 1 + ahead) * self.stride].float()
            return x, a, z, ahead
        return self.get(self.rng.choice(self.starts, batch))
