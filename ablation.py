"""Re-fit the prespecified held-out four-feature deletion experiment.

Run 'python ablation.py fit' before 'python ablation.py report'. The fit stage
only accesses development outcomes and external features. Each quantum and
locked classical ablation uses the original grouped, nested tuning scheme.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from evaluate import compare
from prepare import XCOL
from train import calibrate, fit_family, grouped


def fit():
    dest = Path("ablations")
    dest.mkdir(exist_ok=False)
    dev = pd.read_csv("data/development.tsv", sep="\t")
    ext = pd.read_csv("data/external_features.tsv", sep="\t")
    lock = json.loads(Path("fit/locked.json").read_text())
    families = ["quantum", lock["selected_classical"]]
    if families[1] == "distance":
        raise ValueError("Use fixed distance ordering for a comparator selected as distance")
    y, grp = dev.y.to_numpy(), dev.chrom.to_numpy()
    folds = grouped(dev[XCOL].to_numpy(), y, grp, 5, 17)
    preds = ext[["row_id"]].copy()
    for j, feature in enumerate(XCOL):
        x, z = dev[XCOL].to_numpy().copy(), ext[XCOL].to_numpy().copy()
        x[:, j] = 0
        z[:, j] = 0
        for name in families:
            raw = np.empty(len(y))
            for tr, va in folds:
                model = fit_family(x[tr], y[tr], grp[tr], name)
                raw[va] = model.decision_function(x[va])
            calibration, threshold = calibrate(raw, y)
            model = fit_family(x, y, grp, name)
            col = name + "_minus_" + feature
            score = model.decision_function(z)
            preds[col] = score
            preds[col+"_prob"] = calibration.predict_proba(score[:, None])[:, 1]
            joblib.dump(dict(model=model.best_estimator_, calibrator=calibration,
                             threshold=threshold), dest/(col+".joblib"))
    preds.to_csv(dest/"frozen_predictions.tsv", sep="\t", index=False, mode="x")


def report():
    dest = Path("ablations")
    full = pd.read_csv("results/frozen_predictions.tsv", sep="\t")
    truth = pd.read_csv("data/external_truth.tsv", sep="\t")
    held = pd.read_csv(dest/"frozen_predictions.tsv", sep="\t")
    d = full.merge(truth, on="row_id", validate="1:1").merge(held,on="row_id",validate="1:1")
    assert len(d) == len(full) == len(truth) == len(held)
    lock = json.loads(Path("fit/locked.json").read_text())
    stats = []
    for name in ["quantum", lock["selected_classical"]]:
        for feature in XCOL:
            col = name+"_minus_"+feature
            result = compare(d, name, col)
            result.update(family=name, removed=feature,
                          full_ap=average_precision_score(d.y, d[name]),
                          reduced_ap=average_precision_score(d.y,d[col]),
                          full_brier=brier_score_loss(d.y,d[name+"_prob"]),
                          reduced_brier=brier_score_loss(d.y,d[col+"_prob"]))
            stats.append(result)
    stats = pd.DataFrame(stats)
    stats.to_csv(dest/"feature_deletion.tsv", sep="\t",index=False)
    fig, ax = plt.subplots(figsize=(6.4,3.7))
    for offset, (family, table) in zip([-.10,.10], stats.groupby("family",sort=False)):
        y = np.arange(len(table)) + offset
        ax.errorbar(table.delta_ap,y, xerr=[table.delta_ap-table.ci_lo,
                    table.ci_hi-table.delta_ap], fmt="o", capsize=3,label=family)
    ax.set_yticks(np.arange(len(XCOL)),XCOL)
    ax.set_xlabel("Average precision of full model minus reduced model")
    ax.axvline(0,color="gray",linestyle="--",linewidth=1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dest/"feature_deletion.png",dpi=300)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("step", choices=["fit","report"])
    if cli.parse_args().step == "fit":
        fit()
    else:
        report()
