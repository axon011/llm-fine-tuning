"""Draw the training loss curve from eval/train_log.json into docs/loss_curve.png."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
log = json.loads((ROOT / "eval" / "train_log.json").read_text(encoding="utf-8"))
pts = [(h["step"], h["loss"]) for h in log["log_history"] if "loss" in h]

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(*zip(*pts, strict=True), color="#1f5fa8", lw=1.8)
ax.set_xlabel("optimizer step (8 ads each)")
ax.set_ylabel("training loss (JSON tokens only)")
minutes = log["wall_time_seconds"] / 60
ax.set_title(f"Qwen2-0.5B QLoRA, {log['n_train_examples']} ads, 5 epochs, {minutes:.0f} min")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "loss_curve.png", dpi=130)
print("wrote docs/loss_curve.png")
