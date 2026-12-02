"""Pretrained models and data on the Hugging Face Hub.

  models: https://huggingface.co/avbiswas/diffusion-world-models            <name>/model.safetensors + <name>/config.json
  data:   https://huggingface.co/datasets/avbiswas/diffusion-world-models

`load_world_model("multi")` downloads (once, into the HF cache) and builds a model; a local
training checkpoint path (runs/.../dit_XXXXXX.pt) works too. `ensure_data()` puts the files the
world model needs (latents + actions) into dataset/, and `vae_path()` the VAE into runs/vae/.
"""
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "avbiswas/diffusion-world-models"
DATA_REPO = "avbiswas/diffusion-world-models"

MODELS = {   # name -> what it is (README / --help)
    "uncond":    "unconditional, 12-frame memory (1.6 s), 20M params",
    "long":      "unconditional, 20-frame memory (3.2 s), 30M params",
    "long_ss":   "long + scheduled sampling fine-tune",
    "long_noss": "long + same fine-tune without scheduled sampling (control)",
    "anchor":    "one future anchor frame (channel concat)",
    "multi":     "multi-anchor: up to 3 real frames as waypoints (+ scheduled sampling)",
    "action":    "action-conditioned world model: throttle, brake, steer, camera",
}
WM_DATA = ["actions.parquet", "latents.npy", "meta.json"]


def _download(filename, repo=MODEL_REPO, repo_type="model", local_dir=None):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, filename, repo_type=repo_type, local_dir=local_dir))


def ensure_data(files=WM_DATA):
    """Download dataset files into dataset/ unless they are already there."""
    out = ROOT / "dataset"
    for f in files:
        if not (out / f).exists():
            print(f"downloading {f} from {DATA_REPO} ...", flush=True)
            _download(f, DATA_REPO, "dataset", local_dir=out)
    return out


def vae_path():
    p = ROOT / "runs" / "vae" / "vae.pt"
    if not p.exists():
        print(f"downloading the VAE from {MODEL_REPO} ...", flush=True)
        from safetensors.torch import load_file
        sd = load_file(_download("vae/model.safetensors"))
        cfg = json.loads(_download("vae/config.json").read_text())
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"vae": sd, "z": cfg["z"]}, p)
    return p


def load_world_model(name_or_path, dev="cpu"):
    """-> (WorldDiT in eval mode with EMA weights, training args dict)."""
    from model import WorldDiT
    p = Path(name_or_path)
    if p.suffix == ".pt" and p.exists():               # local training checkpoint
        ck = torch.load(p, map_location=dev, weights_only=False)
        sd, cfg, a = ck["ema"], ck["cfg"], ck["args"]
    else:
        if name_or_path not in MODELS:
            raise SystemExit(f"unknown model {name_or_path!r}; choose from {', '.join(MODELS)} or give a .pt path")
        from safetensors.torch import load_file
        meta = json.loads(_download(f"{name_or_path}/config.json").read_text())
        sd, cfg, a = load_file(_download(f"{name_or_path}/model.safetensors")), meta["cfg"], meta["args"]
        cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    model = WorldDiT(use_actions=a["actions"], use_anchor=a.get("anchor", False),
                     anchor_max_ahead=a.get("anchor_max", 64), anchor_mode=a.get("anchor_mode", "xattn"),
                     anchor_slots=a.get("anchor_slots", 3), **cfg)
    model.load_state_dict(sd)
    return model.to(dev).eval(), a
