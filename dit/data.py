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
    def __init__(self, split="train", frames=24, stride=3, in_memory=True, seed=0):
        acts = pd.read_parquet(ROOT / "dataset" / "actions.parquet")
        lat = np.load(ROOT / "dataset" / "latents.npy", mmap_mode="r")
        self.lat = np.asarray(lat) if in_memory else lat
        self.act = acts[ACTION_KEYS].to_numpy(np.float32)
        self.frames, self.stride = frames, stride
        span = (frames - 1) * stride + 1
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

    def __len__(self):
        return len(self.starts)

    def get(self, starts):
        idx = starts[:, None] + np.arange(self.frames)[None] * self.stride  # [B, F]
        x = torch.from_numpy(self.lat[idx].astype(np.float32))               # [B, F, C, H, W]
        a = torch.from_numpy(self.act[idx])                                   # [B, F, 5]
        return x.permute(0, 2, 1, 3, 4).contiguous(), a                       # [B, C, F, H, W]

    def sample(self, batch):
        return self.get(self.rng.choice(self.starts, batch))
