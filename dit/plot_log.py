"""Plot train/val loss from a run's log.jsonl -> <run>/curves.png.   uv run python dit/plot_log.py runs/dit_uncond"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
recs = [json.loads(l) for l in open(run / "log.jsonl")]
tr = [(r["step"], r["loss"]) for r in recs if "loss" in r]
va = [(r["step"], r["val_loss"], r["val_loss_next_block"]) for r in recs if "val_loss" in r]
fig, ax = plt.subplots(figsize=(8, 4.5))
if tr: ax.plot(*zip(*tr), lw=1, alpha=.7, label="train")
if va:
    s, a, b = zip(*va)
    ax.plot(s, a, "o-", ms=3, label="val (all frames)")
    ax.plot(s, b, "o-", ms=3, label="val (generated block)")
ax.set_xlabel("step"); ax.set_ylabel("flow-matching MSE"); ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend()
ax.set_title(run.name)
fig.tight_layout(); fig.savefig(run / "curves.png", dpi=130)
print("wrote", run / "curves.png", f"(last train {tr[-1][1] if tr else '-'}, last val {va[-1][1] if va else '-'})")
