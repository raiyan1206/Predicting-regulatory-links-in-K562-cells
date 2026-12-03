import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from prepare import XCOL
from train import FAMILIES

OUT = Path("results")


def predict():
    df = pd.read_csv("data/external_features.tsv", sep="\t")
    if "y" in df:
        raise ValueError("Target in feature file")
    if not Path("fit/locked.json").exists():
        raise FileNotFoundError("No completed frozen benchmark")
    X = df[XCOL].to_numpy()
    for name in FAMILIES:
        saved = joblib.load(f"fit/{name}.joblib")
        score = (-np.log1p(X[:, 0]) if name == "distance"
                 else saved["model"].decision_function(X))
        df[name] = score
        df[name+"_prob"] = saved["calibrator"].predict_proba(score[:, None])[:, 1]
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "frozen_predictions.tsv", sep="\t", index=False, mode="x")


def locus_ids(df):
    parent = list(range(len(df)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def unite(a, b):
        parent[root(a)] = root(b)

    for _, rows in df.groupby("measuredGeneEnsemblId"):
        for i in rows.index[1:]:
            unite(rows.index[0], i)
    for _, rows in df.groupby("chrom"):
        high, anchor = -1, 0
        for r in rows.sort_values("chromStart").itertuples():
            if r.chromStart < high:
                unite(anchor, r.Index)
                high = max(high, r.chromEnd)
            else:
                high, anchor = r.chromEnd, r.Index
    return np.array([root(i) for i in range(len(df))])


def compare(df, lhs, rhs, draws=2000):
    s = df.dropna(subset=[lhs, rhs]).reset_index(drop=True)
    if not len(s) or s.y.nunique() < 2:
        return dict(lhs=lhs, rhs=rhs, n=len(s), positive=int(s.y.sum()),
                    reason="insufficient class coverage")
    groups = locus_ids(s)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    y = s.y.to_numpy()
    a, b = s[lhs].to_numpy(), s[rhs].to_numpy()
    def delta(idx):
        return (average_precision_score(y[idx], a[idx])
                - average_precision_score(y[idx], b[idx]))
    rng = np.random.default_rng(17)
    differences = []
    for _ in range(draws):
        chosen = rng.integers(len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[i] for i in chosen])
        if np.unique(y[sample]).size == 2:
            differences.append(delta(sample))
    ci = np.quantile(differences, [0.025, 0.975]) if differences else [np.nan]*2
    return dict(lhs=lhs, rhs=rhs, n=len(s), positive=int(y.sum()), loci=len(blocks),
                delta_ap=delta(np.arange(len(s))), ci_lo=ci[0], ci_hi=ci[1],
                valid_draws=len(differences))


def report(comparator_file=None, draws=2000):
    scores = pd.read_csv(OUT / "frozen_predictions.tsv", sep="\t")
    truth = pd.read_csv("data/external_truth.tsv", sep="\t")
    df = scores.merge(truth, on="row_id", validate="one_to_one")
    if len(df) != len(truth) or len(df) != len(scores):
        raise ValueError("Prediction/truth key mismatch")
    lock = json.loads(Path("fit/locked.json").read_text())
    thresholds = {r["family"]: r["threshold"] for r in lock["models"]}
    extras = []
    if comparator_file:
        extra = pd.read_csv(comparator_file, sep="\t")
        extras = [c for c in ["abc", "re2g"] if c in extra]
        if not extras or not set(extra.row_id) <= set(df.row_id):
            raise ValueError("Check comparator headers and external keys")
        df = df.merge(extra[["row_id"]+extras], on="row_id", how="left",
                      validate="one_to_one")
    slices = [("all", df), ("unseen_gene", df.loc[df.unseen_gene]),
              ("adequate_power_neg", df.loc[df.y.eq(1) | df.PowerAtEffectSize25.ge(.8)])]
    slices.extend(df.groupby("Dataset"))
    detail, bins = [], []
    for group, data in slices:
        for name in FAMILIES + extras:
            s = data.dropna(subset=[name]).copy()
            row = dict(group=group, model=name, eligible=len(data), scored=len(s),
                       positives=int(s.y.sum()), prevalence=s.y.mean())
            if len(s):
                s = s.sort_values([name, "row_id"], ascending=[False, True])
                row["top20_hits"] = int(s.head(20).y.sum())
                row["top20_denom"] = min(20, len(s))
                row["AP"] = (average_precision_score(s.y, s[name])
                             if s.y.nunique() == 2 else np.nan)
                if name in FAMILIES:
                    p = s[name+"_prob"]
                    row["brier"] = brier_score_loss(s.y, p)
                    called = s.loc[p >= thresholds[name]]
                    row["n_called"] = len(called)
                    row["false_call_fraction"] = (1-called.y.mean()) if len(called) else np.nan
                    order = s.sort_values([name+"_prob", "row_id"],
                                          ascending=[False, True])
                    top = order.iloc[:max(1, int(np.ceil(len(s)*.1)))]
                    row["top10pct_false_fraction"] = 1-top.y.mean()
                    for bucket, part in s.groupby(np.minimum((p*10).astype(int), 9)):
                        bins.append(dict(group=group, model=name, bin=bucket, n=len(part),
                                         mean_p=part[name+"_prob"].mean(), observed=part.y.mean()))
            detail.append(row)
    classical = lock["selected_classical"]
    refs = list(dict.fromkeys([classical, "rbf", "product", "boosting"] + extras))
    deltas = [compare(df, "quantum", ref, draws) for ref in refs]
    pd.DataFrame(detail).to_csv(OUT/"metrics.tsv", sep="\t", index=False)
    pd.DataFrame(bins).to_csv(OUT/"calibration.tsv", sep="\t", index=False)
    pd.DataFrame(deltas).to_csv(OUT/"paired_delta_ap.tsv", sep="\t", index=False)
    print("Wrote metrics, reliability bins and paired AP intervals to", OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["predict", "report"])
    cli.add_argument("--comparators")
    args = cli.parse_args()
    if args.step == "predict":
        predict()
    else:
        report(args.comparators)
