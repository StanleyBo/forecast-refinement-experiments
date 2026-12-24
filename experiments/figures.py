from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent


def draw(destination):
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.6,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.labelcolor": "#262625",
        }
    )
    accent = "#843F40"
    graphite = "#424240"
    fresh = np.array(json.loads((P / "location_controls.json").read_text())["fresh"])
    fig, ax = plt.subplots(figsize=(3.38, 1.92), layout="constrained")
    ax.grid(axis="y", color="#E6E4E1", lw=0.6, zorder=0)
    for i, (color, marker, style, label) in enumerate(
        [
            (accent, "o", "-", "Own query mask"),
            (graphite, "s", "--", "Donor query mask"),
        ]
    ):
        values = fresh[::-1, i]
        ax.plot([0, 1], values, color=color, ms=4.4, lw=1.5, ls=style, marker=marker, label=label, zorder=3)
        for j, (xx, yy) in enumerate(zip([0, 1], values)):
            ax.annotate(
                f"{yy:.2f}",
                (xx, yy),
                xytext=((-6 if j == 0 else 6), 0),
                textcoords="offset points",
                va="center",
                ha="right" if j == 0 else "left",
                color=color,
                fontsize=7.4,
                weight="bold",
            )
    ax.set(xlim=(-0.32, 1.32), ylim=(0.0, 3.15), ylabel="Mean gain over Base")
    ax.set_xticks([0, 1], ["Donor Aux content", "Own Aux content"])
    ax.legend(loc="upper left", fontsize=7.0, frameon=False, labelspacing=0.25)
    fig.savefig(destination / "location_content.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else P.parent / "figures")
