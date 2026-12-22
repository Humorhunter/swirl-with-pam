#!/usr/bin/env python3
"""Generate vector figures for the method-first PAM manuscript."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#2F5D8A"
GREEN = "#2E7D5B"
ORANGE = "#B5651D"
PURPLE = "#6A4C93"
GRAY = "#5B6573"
LIGHT = "#F5F7FA"


def box(ax, xy, w, h, text, edge, face="#FFFFFF", fontsize=9, lw=1.4, ls="-"):
    patch = FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=lw, edgecolor=edge, facecolor=face, linestyle=ls, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color="#111111", zorder=3)
    return patch


def arrow(ax, start, end, color=GRAY, style="-|>", ls="-", lw=1.25,
          connectionstyle="arc3,rad=0", shrink=0.02):
    patch = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=11, linewidth=lw,
        color=color, linestyle=ls, connectionstyle=connectionstyle,
        shrinkA=4, shrinkB=4, zorder=1,
    )
    ax.add_patch(patch)


def architecture():
    fig, ax = plt.subplots(figsize=(6.9, 3.35))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, (0.02, 0.40), 0.19, 0.20,
        r"History" "\n" r"$H=(X,A^-)$", BLUE, face="#EEF4FA")
    box(ax, (0.30, 0.73), 0.24, 0.17,
        r"PAM prior" "\n" r"$p_\psi(Z\mid H)$", GREEN, face="#EEF7F1")
    box(ax, (0.68, 0.73), 0.16, 0.17,
        r"Plan" "\n" r"$Z$", GRAY, face=LIGHT)
    box(ax, (0.62, 0.40), 0.32, 0.19,
        r"FDM likelihood" "\n" r"$p_\theta(Y\mid H,Z)$", PURPLE, face="#F3EFF8")
    box(ax, (0.68, 0.07), 0.16, 0.17,
        r"Future" "\n" r"$Y$", BLUE, face="#EEF4FA")
    box(ax, (0.30, 0.07), 0.24, 0.17,
        r"IDM posterior" "\n" r"$q_\phi(Z\mid H,Y)$", ORANGE, face="#FBF1E7")

    arrow(ax, (0.21, 0.53), (0.30, 0.78), color=GREEN)
    arrow(ax, (0.54, 0.815), (0.68, 0.815), color=GREEN)
    arrow(ax, (0.21, 0.47), (0.62, 0.49), color=BLUE,
          connectionstyle="arc3,rad=-0.05")
    arrow(ax, (0.76, 0.73), (0.76, 0.59), color=GRAY)
    arrow(ax, (0.78, 0.40), (0.78, 0.24), color=PURPLE)
    arrow(ax, (0.68, 0.155), (0.54, 0.155), color=ORANGE)
    arrow(ax, (0.50, 0.24), (0.68, 0.73), color=ORANGE, ls="--",
          connectionstyle="arc3,rad=-0.22")

    ax.text(0.585, 0.845, r"sample", fontsize=7.5, color=GREEN)

    fig.savefig(OUT / "pam_architecture.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "pam_architecture.png", dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def diagnostic_gap():
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.45))

    labels = ["SPARSE", "DENSE"]
    predicted = [0.125, 0.4375]
    target = [137.5625, 137.5625]
    x = [0, 1]
    width = 0.34
    ax = axes[0]
    ax.bar([v - width / 2 for v in x], predicted, width, color="#D98B4A",
           label="Predicted change")
    ax.bar([v + width / 2 for v in x], target, width, color="#2F5D8A",
           label="Ground-truth change")
    ax.set_yscale("log")
    ax.set_ylim(0.08, 3000)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Horizon-change tokens (log)")
    ax.set_title("Horizon-change tokens", fontsize=9.5, pad=6)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.1)
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(predicted):
        ax.text(i - width / 2, value * 1.25, f"{value:.3f}", ha="center", fontsize=7)
    for i, value in enumerate(target):
        ax.text(i + width / 2, value * 1.25, f"{value:.1f}", ha="center", fontsize=7)

    source = [0.989685, 0.982269]
    target_agree = [0.827148, 0.827667]
    ax = axes[1]
    ax.bar([v - width / 2 for v in x], source, width, color="#2E7D5B",
           label="With last input frame")
    ax.bar([v + width / 2 for v in x], target_agree, width, color="#9AA5B1",
           label="With target frame")
    ax.set_ylim(0, 1.40)
    ax.set_xticks(x, labels)
    ax.set_ylabel("VQ token agreement")
    ax.set_title("Copy-collapse signature", fontsize=9.5, pad=6)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.1)
    ax.grid(axis="y", alpha=0.25)
    for i, value in enumerate(source):
        ax.text(i - width / 2, value + 0.025, f"{100 * value:.1f}%", ha="center", fontsize=7)
    for i, value in enumerate(target_agree):
        ax.text(i + width / 2, value + 0.025, f"{100 * value:.1f}%", ha="center", fontsize=7)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "diagnostic_gap.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "diagnostic_gap.png", dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def gate_pipeline():
    fig, ax = plt.subplots(figsize=(6.9, 1.75))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stages = [
        ("1", "Audit data &\nalignment", BLUE),
        ("2", "Warm-start\nFDM / IDM / PAM", PURPLE),
        ("3", "Reward audit\n& variance", ORANGE),
        ("4", "Three-body\nGRPO + ablations", GREEN),
        ("5", "Locked-test\nclosed-loop eval", GRAY),
    ]
    xs = [0.02, 0.22, 0.42, 0.62, 0.82]
    w, h, y = 0.15, 0.50, 0.27
    for (idx, label, color), x in zip(stages, xs):
        box(ax, (x, y), w, h, f"{idx}. {label}", color, face="#FFFFFF", fontsize=7.4)
        if idx != "5":
            arrow(ax, (x + w + 0.003, y + h / 2), (x + 0.195, y + h / 2),
                  color=GRAY, lw=1.1)
    ax.text(0.5, 0.08,
            "A failed gate stops downstream stages; every stage emits status, metrics, config hash and provenance.",
            ha="center", fontsize=7.2, color="#333333")
    fig.savefig(OUT / "gate_pipeline.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "gate_pipeline.png", dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    diagnostic_gap()
    gate_pipeline()
    print(f"Wrote figures to {OUT}")
