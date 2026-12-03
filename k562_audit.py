"""Audit frozen K562 predictions on strictly defined subsets and common rows."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import compare, locus_ids
from train import FAMILIES


def overlaps_training_enhancer(development, external):
    """Any positive-length interval overlap, regardless of target gene."""
    result = pd.Series(False, index=external.index)
    for chrom, test in external.groupby("chrom"):
        tr = development.loc[development.chrom.eq(chrom)].sort_values("chromStart")
        if tr.empty:
            continue
        left = tr.chromStart.to_numpy()
        max_end = np.maximum.accumulate(tr.chromEnd.to_numpy())
        idx = np.searchsorted(left, test.chromEnd.to_numpy(), side="left") - 1
        result.loc[test.index] = ((idx >= 0) &
            (max_end[np.maximum(idx, 0)] > test.chromStart.to_numpy()))
    return result


def main():
    out = Path("results")
    dev = pd.read_csv("data/development.tsv", sep="\t")
    pred = pd.read_csv(out/"frozen_predictions.tsv", sep="\t")
    truth = pd.read_csv("data/external_truth.tsv", sep="\t")
    domains = pd.read_csv(out/"domain_scores.tsv", sep="\t")
    d = pred.merge(truth, on="row_id", validate="1:1").merge(
        domains, on="row_id", validate="1:1", how="left")
    if len(d) != len(pred) or len(d) != len(truth):
        raise ValueError("Frozen score and truth sets differ")
    d["overlap_dev_enhancer"] = overlaps_training_enhancer(dev, d)
    d["novel_both"] = d.unseen_gene & ~d.overlap_dev_enhancer
    domain = d.abc.notna() & d.re2g.notna()
    classical = json.loads(Path("fit/locked.json").read_text())["selected_classical"]
    primary = ["quantum", classical, "boosting", "product"]
    selection = [("all", d, FAMILIES),
                 ("unseen_gene", d.loc[d.unseen_gene], primary),
                 ("unseen_enhancer", d.loc[~d.overlap_dev_enhancer], primary),
                 ("unseen_gene_and_enhancer", d.loc[d.novel_both], primary),
                 ("powered_negatives", d.loc[d.y.eq(1) | d.PowerAtEffectSize25.ge(.8)], primary),
                 ("both_domain_matched", d.loc[domain], primary + ["abc", "re2g"]),
                 ("both_domain_missing_or_ambiguous", d.loc[~domain], primary)]
    for screen, data in d.groupby("Dataset"):
        selection.append(("screen_" + screen, data, primary))
        selection.append(("omit_" + screen, d[d.Dataset.ne(screen)], primary))
    rows = []
    for label, data, methods in selection:
        data = data.reset_index(drop=True)
        for method in methods:
            if data[method].isna().any():
                raise ValueError(f"Missing prediction for {method} in {label}")
            ap = average_precision_score(data.y, data[method]) if data.y.nunique()==2 else None
            ranked = data.sort_values([method, "row_id"], ascending=[False, True])
            head = ranked.head(20)
            rows.append(dict(group=label, model=method, n=len(data), positive=int(data.y.sum()),
                             genes=data.measuredGeneEnsemblId.nunique(),
                             loci=len(np.unique(locus_ids(data))), AP=ap,
                             top_hits=int(head.y.sum()), top_n=len(head)))
    pd.DataFrame(rows).to_csv(out/"k562_robustness.tsv", sep="\t", index=False)
    d[["row_id","unseen_gene","overlap_dev_enhancer","novel_both"]].to_csv(
        out/"k562_overlap_flags.tsv", sep="\t", index=False)
    paired = []
    for label, sub, methods in [selection[3], selection[5]]:
        for method in methods[1:]:
            stat = compare(sub, "quantum", method)
            paired.append(dict(group=label, **stat))
    pd.DataFrame(paired).to_csv(out/"k562_sensitivity_intervals.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
