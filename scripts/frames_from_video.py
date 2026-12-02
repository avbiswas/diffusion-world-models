"""Rebuild dataset/frames_256x144.npy (needed only to retrain the VAE) from the published videos.
Row i of the array is frame i of actions.parquet: video_256x144_v1.mp4 frames, then v2's.

  hf download avbiswas/diffusion-world-models --repo-type dataset --local-dir dataset
  uv run python scripts/frames_from_video.py
"""
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "dataset"
H, W = 144, 256
counts = []
for v in ("v1", "v2"):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
                          str(D / f"video_256x144_{v}.mp4")], capture_output=True, text=True, check=True)
    counts.append(int(out.stdout.strip()))
arr = np.lib.format.open_memmap(D / "frames_256x144.npy", mode="w+", dtype=np.uint8, shape=(sum(counts), H, W, 3))
i = 0
for v, n in zip(("v1", "v2"), counts):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(D / f"video_256x144_{v}.mp4"),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    for _ in range(n):
        arr[i] = np.frombuffer(p.stdout.read(H * W * 3), np.uint8).reshape(H, W, 3); i += 1
    p.wait()
    print(f"{v}: {n} frames", flush=True)
arr.flush()
print("wrote", D / "frames_256x144.npy", arr.shape)
