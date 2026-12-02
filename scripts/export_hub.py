"""Export final checkpoints (EMA weights only) to hub_export/<name>/{model.safetensors, config.json}
for `hf upload avbiswas/diffusion-world-models hub_export .`"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "pod_mirror"
FINAL = {
    "uncond":    R / "dit_uncond/ckpts/dit_015000.pt",
    "long":      R / "dit_long/ckpts/dit_015000.pt",
    "long_ss":   R / "dit_long_ss/ckpts/dit_008000.pt",
    "long_noss": R / "dit_long_noss/ckpts/dit_008000.pt",
    "anchor":    R / "dit_anchor/ckpts/dit_012500.pt",
    "multi":     R / "dit_multi/ckpts/dit_020000.pt",
    "action":    R / "dit_action/ckpts/dit_015000.pt",
}
KEEP = ["actions", "frames", "stride", "block", "anchor", "anchor_mode", "anchor_slots", "anchor_max",
        "anchor_every", "layers", "heads", "steps", "bs", "lr", "ema", "ctx_noise", "ss_p", "ss_blocks",
        "anchor_loss_weight", "drop_actions", "drop_anchor", "init_from"]
out = ROOT / "hub_export"
for name, p in FINAL.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    d = out / name; d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in ck["ema"].items()}, d / "model.safetensors")
    a = {k: ck["args"][k] for k in KEEP if k in ck["args"]}
    n = sum(v.numel() for v in ck["ema"].values())
    json.dump({"cfg": {k: list(v) if isinstance(v, tuple) else v for k, v in ck["cfg"].items()},
               "args": a, "step": ck["step"], "params": n, "source": str(p.relative_to(ROOT))},
              open(d / "config.json", "w"), indent=1)
    print(f"{name:10s} step {ck['step']:6d}  {n/1e6:5.1f}M params")
v = torch.load(ROOT / "runs/vae/vae.pt", map_location="cpu", weights_only=False)
(out / "vae").mkdir(parents=True, exist_ok=True)
save_file({k: t.contiguous() for k, t in v["vae"].items()}, out / "vae/model.safetensors")
json.dump({"z": v["z"], "params": sum(t.numel() for t in v["vae"].values())}, open(out / "vae/config.json", "w"))
print("vae done")
