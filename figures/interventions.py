"""Replot the original measured examples. Time follows the recorded index."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "intervention_data"
CASES = json.loads((DATA / "CASES.json").read_text())["cases"]
PANELS = [
    ("A", "Accuracy gain, unchanged action", 1, 1, [10, 20, 30], (1.5, 33)),
    ("B", "Helpful action switch", 3, 2, [5, 10], (1.8, 13.2)),
    ("C", "Perfect repair unavailable from Aux", 2, 2, [5, 10], (2.3, 14.3)),
]


def main():
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 7.4,
                         "pdf.fonttype": 42, "axes.linewidth": .65})
    fig = plt.figure(figsize=(3.32, 3.83))
    axes = []
    annotations = []
    for row, (letter, title, case, old_action, ticks, limits) in enumerate(PANELS):
        item = CASES[case - 1]
        top = .996 - row * .292
        ax = fig.add_axes([.145, top - .262, .835, .161])
        axes.append(ax)
        fig.text(.023, top, f"{letter}   {title}", va="top", fontsize=8.1,
                 weight="bold", color="#262625")
        stats = (f"D = {item['D']:.0f}    E = {item['E']:.3f}    H = {item['H']:.3f}"
                 f"      action {old_action} → {item['aux_action'] + 1}")
        annotations.append(fig.text(.065, top - .049, stats, va="top",
                                    fontsize=7, color="#565552"))
        with np.load(DATA / f"case{case}.npz") as data:
            time = np.arange(56) * .1
            start, stop = [(0, 19), (19, 37), (37, 56)][item["bin"]]
            ax.axvspan(time[start], time[stop-1], color="#F0EDEB", zorder=0)
            ax.axhline(3, color="#706C68", ls=":", lw=.7, zorder=1)
            for field, label, color, style in [
                ("base", "Base", "#62605C", "--"),
                ("aux", "Aux", "#843F40", "-."),
                ("outcome_mean", "Outcome mean", "#242423", "-"),
            ]:
                separation = np.linalg.norm(data["ego"] - data[field], axis=-1)
                assert separation.shape == time.shape and np.isfinite(separation).all()
                assert limits[0] <= separation.min() and separation.max() <= limits[1]
                ax.plot(time, separation, label=label, color=color, ls=style, lw=1.1)
        ax.set(xlim=(-.08,5.58), ylim=limits, yticks=ticks,
               ylabel="Separation (m)", xticks=np.arange(6))
        ax.yaxis.label.set_size(6.8)
        ax.tick_params(length=2.3, width=.6, pad=1.5, labelsize=6.7,
                       labelbottom=row==2)
        ax.spines[["right","top"]].set_visible(False)
    axes[-1].set_xlabel("Time (s)", fontsize=7.5, labelpad=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.55,.006), ncol=3, frameon=False,
               handlelength=2, columnspacing=1.2, fontsize=7)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for label in annotations:
        box = label.get_window_extent(renderer)
        assert not any(box.overlaps(ax.bbox) for ax in axes)
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"interventions.{ext}", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
