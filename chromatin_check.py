"""Inspect label ascertainment on annotated K562 elements. Run after ablation.py report."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import compare
from prepare import KEY


def main():
    raw = Path("raw/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz")
    anno = pd.read_csv(raw, sep="\t", usecols=KEY+["elementChromatinCategory","direct_vs_indirect_negative"])
    anno = anno[anno.CellType.eq("K562")].copy()
    anno["row_id"] = anno[KEY].astype(str).agg("|".join,axis=1)
    d = pd.read_csv("results/frozen_predictions.tsv",sep="\t")
    for file in ["data/external_truth.tsv", "ablations/frozen_predictions.tsv"]:
        t = pd.read_csv(file,sep="\t")
        if set(d.row_id) != set(t.row_id):
            raise ValueError("Different frozen row keys")
        d = d.merge(t,on="row_id",validate="1:1")
    d = d.merge(anno[["row_id","elementChromatinCategory","direct_vs_indirect_negative"]],on="row_id",validate="1:1")
    if (len(d) != 1918 or d.elementChromatinCategory.isna().any() or
            not d.direct_vs_indirect_negative.between(0,1).all()):
        raise ValueError("Incomplete chromatin annotation")
    categories = d.groupby("elementChromatinCategory").y.agg(["size","sum"])
    categories.to_csv("results/chromatin_categories.tsv",sep="\t")
    strata = {
        "all_K562": d,
        "H3K27ac_or_high": d[d.elementChromatinCategory.isin(["H3K27ac","High H3K27ac"])],
        "H3K27ac_only": d[d.elementChromatinCategory.eq("H3K27ac")],
        "high_H3K27ac_only": d[d.elementChromatinCategory.eq("High H3K27ac")],
    }
    results = []
    contrasts = []
    for label, data in strata.items():
        for name in ["quantum", "rbf", "quantum_minus_H3K27ac.RPM","rbf_minus_H3K27ac.RPM"]:
            results.append(dict(group=label, n=len(data), positive=int(data.y.sum()), method=name,
                AP=average_precision_score(data.y,data[name]),
                direct_weighted_AP=average_precision_score(data.y,data[name],
                    sample_weight=data.direct_vs_indirect_negative),
                total_weight=data.direct_vs_indirect_negative.sum(),
                positive_weight=data.loc[data.y.eq(1),"direct_vs_indirect_negative"].sum()))
        if label == "H3K27ac_or_high":
            for lhs,rhs in [("quantum","rbf"),("quantum","quantum_minus_H3K27ac.RPM"),
                            ("quantum_minus_H3K27ac.RPM","rbf_minus_H3K27ac.RPM")]:
                contrasts.append(dict(group=label,**compare(data,lhs,rhs)))
    pd.DataFrame(results).to_csv("results/chromatin_ap.tsv",sep="\t",index=False)
    pd.DataFrame(contrasts).to_csv("results/chromatin_delta.tsv",sep="\t",index=False)


if __name__ == "__main__":
    main()
