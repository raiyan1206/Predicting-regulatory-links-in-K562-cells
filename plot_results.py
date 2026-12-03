"""Draw study figures from locked K562 predictions and the evaluation tables."""
import argparse
import json
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

LABELS = {"boosting": "Boosted trees", "distance": "Distance", "ridge": "Ridge", "interaction": "Ridge + interactions",
          "rbf": "Classical RBF", "product": "Product state", "quantum": "Quantum fidelity",
          "abc": "ABC", "re2g": "ENCODE-rE2G"}
COLORS = {"boosting": "#006461", "distance": "#946940", "ridge": "#15816C", "interaction": "#007F7E",
          "rbf": "#28548B", "product": "#7A669D", "quantum": "#BF4C24",
          "abc": "#74743E", "re2g": "#8B4169"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E2E7EA", lw=0.65)
    ax.set_axisbelow(True)


def draw_pr(ax, data, names):
    """Make matched-coverage curves for the current panel."""
    d = data.dropna(subset=names)
    n, pos = len(d), int(d.y.sum())
    ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel="Recall", ylabel="Precision")
    style(ax)
    if d.y.nunique() < 2:
        ax.text(0.5, 0.52, "Discrimination cannot be estimated\nwith fewer than two classes.",
                ha="center", va="center", transform=ax.transAxes, fontsize=10)
        return n, pos
    for method in names:
        p, r, _ = precision_recall_curve(d.y, d[method])
        ap = average_precision_score(d.y, d[method])
        ax.step(r[::-1], p[::-1], where="pre", lw=1.65, color=COLORS[method],
                label=f"{LABELS[method]}  ·  AP {ap:.3f}")
    ax.axhline(pos/n, color="#50575B", ls="--", lw=1, label=f"Prevalence {pos/n:.3f}")
    return n, pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparators", help="Same optional TSV passed to evaluate.py report")
    args = parser.parse_args()
    out = Path("results")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(out/"frozen_predictions.tsv", sep="\t")
    truth = pd.read_csv("data/external_truth.tsv", sep="\t")
    data = predictions.merge(truth[["row_id", "y"]], on="row_id", validate="one_to_one")
    if len(data) != len(predictions) or len(data) != len(truth):
        raise ValueError("External truth and frozen predictions have different row keys")
    reference = json.loads(Path("fit/locked.json").read_text())["selected_classical"]
    main_names = list(dict.fromkeys(["quantum", reference, "rbf"]))
    pr_names = main_names.copy()
    if args.comparators:
        extra = pd.read_csv(args.comparators, sep="\t")
        available = [c for c in ["abc", "re2g"] if c in extra]
        if not available or not set(extra.row_id) <= set(data.row_id):
            raise ValueError("Check comparator column names and external row IDs")
        data = data.merge(extra[["row_id"]+available], on="row_id", how="left", validate="one_to_one")
        pr_names.extend(available)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "savefig.dpi": 300})

    fig, ax = plt.subplots(figsize=(7.2, 5.1), layout="constrained")
    n, pos = draw_pr(ax, data, pr_names)
    ax.set_title(f"Independent K562 screens\n{pos:,} positives among {n:,} jointly scored pairs",
                 loc="left", pad=12)
    if data.dropna(subset=pr_names).y.nunique() == 2:
        ax.legend(loc="upper right", frameon=False)
    fig.savefig(figs/"k562_precision_recall.png")
    plt.close(fig)

    bins = pd.read_csv(out/"calibration.tsv", sep="\t")
    fig, ax = plt.subplots(figsize=(6.6, 5.1), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#50575B", lw=1, label="Perfect calibration")
    for name in main_names:
        d = bins.loc[(bins["group"] == "all") & (bins["model"] == name)].sort_values("bin")
        if d.empty:
            raise ValueError(f"Missing pooled calibration rows for {name}; run evaluate.py report")
        ax.plot(d.mean_p, d.observed, lw=1, color=COLORS[name], alpha=.8)
        ax.scatter(d.mean_p, d.observed, s=15+6*np.log1p(d.n), color=COLORS[name],
                   label=LABELS[name], alpha=.9)
    ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xlabel="Mean predicted probability in bin",
           ylabel="Observed positive fraction",
           title="Pooled calibration on all scored K562 pairs")
    style(ax)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(figs/"k562_calibration.png")
    plt.close(fig)

    screens = list(data.groupby("Dataset", sort=True))
    cols = min(2, len(screens))
    rows = ceil(len(screens)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.6*cols, 3.6*rows),
                             squeeze=False, layout="constrained")
    for ax, (screen, d) in zip(axes.flat, screens):
        n, pos = draw_pr(ax, d, main_names)
        ax.set_title(f"{screen} • {pos:,}/{n:,} positive", loc="left")
        if d.dropna(subset=main_names).y.nunique() == 2:
            ax.legend(loc="upper right", fontsize=8, frameon=False)
    for ax in list(axes.flat)[len(screens):]:
        ax.axis("off")
    fig.suptitle("Precision–recall by independent K562 screen",
                 fontsize=15, fontweight="bold")
    fig.savefig(figs/"k562_precision_recall_by_screen.png")
    plt.close(fig)
    print("Saved three 300-dpi PNGs to", figs)


if __name__ == "__main__":
    main()
