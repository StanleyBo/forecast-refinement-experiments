"""Plot the root-matched action-reader comparisons."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
    }
)
rows = json.loads((root / "readers_confirmation.json").read_text())
fig, ax = plt.subplots(figsize=(3.34, 1.95), layout="constrained")
ax.axvline(0, color=".45", lw=0.8, ls=":")
for y, ref in [(1, "base"), (0, "direct")]:
    small = [r["contrasts"][ref]["mean"] for r in rows[1:]]
    ax.scatter(small, y + np.linspace(-0.22, -0.04, 6), s=12, color="#aaa", zorder=2)
    full = rows[0]["contrasts"][ref]
    lo, hi = full["interval"]
    ax.plot([lo, hi], [y + 0.12, y + 0.12], color="#225b68", lw=1.8)
    ax.plot(full["mean"], y + 0.12, "D", markersize=4.5, color="#225b68")
ax.set(
    xlabel="Aux reader minus comparator (mean regret)",
    yticks=[0, 1],
    yticklabels=["Direct", "Base reader"],
    ylim=(-0.56, 1.45),
)
fig.savefig(root.parent / "figures" / "reader_confirmation.pdf")
