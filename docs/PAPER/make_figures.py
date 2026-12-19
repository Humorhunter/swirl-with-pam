"""Generate paper figures from local CSVs only.

All CSV values are transcribed from docs/PAPER/EVIDENCE_LEDGER.md; this script never reads
shared experiment directories. Run from the repository root:

    python docs/PAPER/make_figures.py
"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def read_csv(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


# Fig 1: copy collapse and motion baselines
rows = read_csv("domino_sparse_dense.csv")
methods = [r["method"] for r in rows]
motion_lpips = [float(r["motion_lpips"]) for r in rows]
colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#937860"]

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), layout="constrained")
ax = axes[0]
ax.bar(methods, motion_lpips, color=colors)
ax.set_ylabel("Motion LPIPS (lower is better)")
ax.set_title("(a) Motion quality vs. copy controls")
ax.tick_params(axis="x", rotation=25)
for i, v in enumerate(motion_lpips):
    ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_ylim(0, max(motion_lpips) * 1.22)

ax = axes[1]
labels = ["SPARSE", "DENSE", "GT target"]
changes = [0.125, 0.4375, 137.5625]
bars = ax.bar(labels, changes, color=["#4C72B0", "#55A868", "#555555"])
ax.set_yscale("log")
ax.set_ylabel("Changed tokens (log scale)")
ax.set_title("(b) Staticity despite low CE")
ax.text(0, 0.125 * 1.35, "0.125", ha="center", va="bottom", fontsize=7)
ax.text(1, 0.4375 * 1.35, "0.438", ha="center", va="bottom", fontsize=7)
ax.text(2, 137.5625 * 1.35, "137.56", ha="center", va="bottom", fontsize=7)
ax.set_ylim(0.08, 500)
ax.text(0.0, 0.92, "source agreement: 98.97% / 98.23%", transform=ax.transAxes,
        fontsize=7, color="#333333")
save(fig, "fig1_copy_collapse")

# Fig 2: overfit dissociation
rows = {r["metric"]: r for r in read_csv("overfit_dissociation.csv")}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
labels = ["train", "val"]
x = np.arange(2)
width = 0.35
for ax, metric, title in [
    (axes[0], "tf_global_ce", "(a) Teacher-forced global CE"),
    (axes[1], "generated_motion_lpips", "(b) Generated motion LPIPS"),
]:
    before = [float(rows[metric]["train_before"]), float(rows[metric]["val_before"])]
    after = [float(rows[metric]["train_after"]), float(rows[metric]["val_after"])]
    ax.bar(x - width / 2, before, width, label="before", color="#9ECAE1")
    ax.bar(x + width / 2, after, width, label="after", color="#08519C")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7)
save(fig, "fig2_overfit_dissociation")

# Fig 3: gated pilot
rows = read_csv("gated_pilot.csv")
groups = [r["group"] for r in rows]
vals = [float(r["motion_lpips"]) for r in rows]
fig, ax = plt.subplots(figsize=(4.8, 2.7))
ax.bar(groups, vals, color=["#4C72B0", "#55A868", "#8172B2", "#999999"])
ax.set_ylabel("Motion LPIPS (lower is better)")
ax.set_title("Gated latent-dynamics pilot (16 dev trajectories, single seed)")
ax.tick_params(axis="x", rotation=15)
for i, v in enumerate(vals):
    ax.text(i, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
ax.set_ylim(0, max(vals) * 1.18)
save(fig, "fig3_gated_pilot")

# Fig 4: PAM ranking fit/holdout gap
rows = read_csv("pam_ranking.csv")
splits = [r["split"].replace("_", "\n") for r in rows]
rates = [float(r["true_motion_over_copy_rate"]) * 100 for r in rows]
fig, ax = plt.subplots(figsize=(4.8, 2.7))
ax.bar(splits, rates, color=["#C44E52", "#DD8452", "#55A868", "#4C72B0"])
ax.set_ylabel("True motion ranked over copy (%)")
ax.set_title("PAM ranking repair: fit vs. held-out splits")
ax.set_ylim(0, 115)
for i, r in enumerate(rows):
    ax.text(i, rates[i] + 2, f"{r['n_positive']}/{r['n_total']}", ha="center", fontsize=7)
save(fig, "fig4_pam_ranking")

print("wrote figures to", OUT)
