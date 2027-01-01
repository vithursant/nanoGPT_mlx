"""
Plot the train/val loss curves that train.py prints at each eval.

$ python train.py configs/train_gpt2_shakespeare.py | tee scratch.log
$ python train.py configs/finetune_shakespeare.py | tee finetune.log
$ python assets/plot_loss.py scratch.log finetune.log
"""

import re
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

STEP = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  train="#257de0", val="#f47230"),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#333333",
                 train="#338ced", val="#e76624"),
}
TITLES = ["From scratch (30M params)", "Finetuning GPT-2 (124M params)"]


def read_log(path):
    steps, train, val = [], [], []
    with open(path) as f:
        for line in f:
            m = STEP.match(line)
            if m:
                steps.append(int(m[1])); train.append(float(m[2])); val.append(float(m[3]))
    return steps, train, val


def plot(runs, theme, out):
    t = THEMES[theme]
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.6), facecolor=t["surface"])
    axes = [axes] if len(runs) == 1 else axes
    for ax, (steps, train, val), title in zip(axes, runs, TITLES):
        ax.set_facecolor(t["surface"])
        for ys, color, name in [(train, t["train"], "train"), (val, t["val"], "val")]:
            ax.plot(steps, ys, color=color, linewidth=2, marker="o", markersize=4, label=name)
            ax.annotate(name, (steps[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=t["text"], fontsize=9)
        best = min(range(len(val)), key=val.__getitem__)
        last = best == len(val) - 1
        ax.annotate(f"best val {val[best]:.2f}", (steps[best], val[best]), xytext=(-4 if last else 0, 12),
                    textcoords="offset points", ha="right" if last else "center", color=t["text"], fontsize=9)
        ax.set_title(title, color=t["text"], fontsize=11, loc="left")
        ax.set_xlabel("iteration", color=t["muted"], fontsize=9)
        ax.set_ylabel("loss (nats/token)", color=t["muted"], fontsize=9)
        ax.set_xlim(steps[0], steps[-1] + (steps[-1] - steps[0]) * 0.12)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5, 10]))
        ax.set_xticks([x for x in ax.get_xticks() if steps[0] <= x <= steps[-1]])
        ax.grid(axis="y", color=t["grid"], linewidth=0.8)
        ax.tick_params(colors=t["muted"], labelsize=8, length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(t["grid"])
        leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
        for text in leg.get_texts():
            text.set_color(t["text"])
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    print(f"wrote {out}")


if __name__ == "__main__":
    runs = [read_log(p) for p in sys.argv[1:]]
    for theme in THEMES:
        plot(runs, theme, f"assets/shakespeare_loss_{theme}.png")
