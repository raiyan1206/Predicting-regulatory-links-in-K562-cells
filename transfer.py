"""No-refit transport test on all four other contexts in the pinned CRISPR benchmark."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import compare
from prepare import KEY, XCOL, boolean

OUT = Path("results/transfer")
EXPECTED = {"GM12878": 68, "HCT116": 396, "Jurkat": 75, "WTC11": 1921}


def score():
    lock = json.loads(Path("fit/locked.json").read_text())
    models = [r["family"] for r in lock["models"]]
    path, = Path("raw").glob("*heldout_5_cell_types.GRCh38.tsv.gz")
    frame = pd.read_csv(path, sep="\t", usecols=KEY + XCOL + ["Dataset"])
    d = frame.loc[frame.CellType.isin(EXPECTED)].copy()
    assert d.groupby("CellType").size().to_dict() == EXPECTED
    assert not d.duplicated(KEY).any()
    d["row_id"] = d[KEY].astype(str).agg("|".join, axis=1)
    d["distanceToTSS"] = d["distanceToTSS"].abs()
    x = d[XCOL].to_numpy()
    assert np.isfinite(x).all() and (x >= 0).all()
    dev = pd.read_csv("data/development.tsv", sep="\t")
    d["target_seen"] = d.measuredGeneEnsemblId.isin(dev.measuredGeneEnsemblId)
    intervals = {k: v[["chromStart","chromEnd"]].to_numpy()
                 for k,v in dev.groupby(["chrom","measuredGeneEnsemblId"])}
    overlaps = []
    for r in d.itertuples():
        ref = intervals.get((r.chrom,r.measuredGeneEnsemblId))
        overlaps.append(ref is not None and
                        ((ref[:,0] < r.chromEnd) & (r.chromStart < ref[:,1])).any())
    d["pair_overlaps_development"] = overlaps
    for name in models:
        saved = joblib.load(f"fit/{name}.joblib")
        d[name] = (-np.log1p(x[:,0]) if name == "distance"
                   else saved["model"].decision_function(x))
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT/"frozen_predictions.tsv", sep="\t", index=False, mode="x")


def evaluate():
    lock = json.loads(Path("fit/locked.json").read_text())
    classical = lock["selected_classical"]
    models = [r["family"] for r in lock["models"]]
    path, = Path("raw").glob("*heldout_5_cell_types.GRCh38.tsv.gz")
    truth = pd.read_csv(path, sep="\t", usecols=KEY + ["Regulated","ValidConnection"])
    truth = truth.loc[truth.CellType.isin(EXPECTED)].copy()
    assert boolean(truth["ValidConnection"]).all()
    truth["y"] = boolean(truth.Regulated).astype(int)
    p = pd.read_csv(OUT/"frozen_predictions.tsv", sep="\t")
    d = p.merge(truth[KEY+["y"]], validate="one_to_one", on=KEY)
    assert len(d) == len(p) == sum(EXPECTED.values())
    metrics, differences = [], []
    for name, group in d.groupby("CellType"):
        for label, part in [("all", group),("new_pair", group[~group.pair_overlaps_development]),
                            ("new_target", group[~group.target_seen])]:
            for model in models:
                hit = (int(part.sort_values([model,"row_id"],ascending=[False,True])
                           .head(10).y.sum()) if len(part)>=10 else None)
                ap = average_precision_score(part.y,part[model]) if part.y.nunique()==2 else None
                metrics.append(dict(cell_type=name,subset=label,n=len(part),genes=part.measuredGeneEnsemblId.nunique(),
                    positive=int(part.y.sum()),model=model,AP=ap,top10_hits=hit))
            if label == "all":
                row = compare(part, "quantum", classical, draws=2000)
                differences.append(dict(cell_type=name,**row))
    pd.DataFrame(metrics).to_csv(OUT/"metrics.tsv", sep="\t",index=False)
    pd.DataFrame(differences).to_csv(OUT/"delta.tsv",sep="\t",index=False)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["score","report"])
    args = cli.parse_args()
    score() if args.step=="score" else evaluate()
