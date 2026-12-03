from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["chrom", "chromStart", "chromEnd", "measuredGeneEnsemblId", "CellType"]
XCOL = ["distanceToTSS", "DHS.RPM", "H3K27ac.RPM", "H3K4me1.RPM"]
META = ["Dataset", "measuredGeneSymbol", "EffectSize", "pValueAdjusted",
        "PowerAtEffectSize25", "ValidConnection", "Regulated"]
EXPECTED = {"training_K562": (10356, 471), "heldout_5_cell_types": (1918, 118)}


def boolean(col):
    values = col.astype("string").str.strip().str.upper()
    if not values.isin(["TRUE", "FALSE"]).all():
        raise ValueError(f"Unknown boolean in {col.name}")
    return values.eq("TRUE")


def read_k562(tag):
    name = f"EPCrisprBenchmark_combined_data.{tag}.GRCh38.tsv.gz"
    df = pd.read_csv(Path("raw") / name, sep="\t", usecols=KEY + XCOL + META)
    df = df.loc[df["CellType"].eq("K562")].copy()
    df["y"] = boolean(df["Regulated"]).astype(int)
    assert boolean(df["ValidConnection"]).all()
    assert (len(df), int(df.y.sum())) == EXPECTED[tag]
    assert df.loc[df.y.eq(1), "EffectSize"].lt(0).all()
    assert not df[KEY].isna().any().any()
    assert not df.duplicated(KEY).any()
    df["row_id"] = df[KEY].astype(str).agg("|".join, axis=1)
    df["distanceToTSS"] = df["distanceToTSS"].abs()
    a = df[XCOL].apply(pd.to_numeric, errors="raise")
    if not (np.isfinite(a).all().all() and a.ge(0).all().all()):
        raise ValueError("Inspect missing or invalid core inputs before proceeding")
    return df.reset_index(drop=True)


def assert_no_overlap(dev, ext):
    by_gene = {k: v for k, v in dev.groupby(["chrom", "measuredGeneEnsemblId"])}
    for k, rows in ext.groupby(["chrom", "measuredGeneEnsemblId"]):
        if k not in by_gene:
            continue
        ref = by_gene[k]
        for lo, hi in rows[["chromStart", "chromEnd"]].itertuples(index=False):
            if ((ref.chromStart < hi) & (ref.chromEnd > lo)).any():
                raise ValueError(f"Development/test enhancer–target overlap for {k}")


def main():
    out = Path("data")
    out.mkdir(exist_ok=True)
    dev, ext = [read_k562(t) for t in EXPECTED]
    assert_no_overlap(dev, ext)
    ext["unseen_gene"] = ~ext.measuredGeneEnsemblId.isin(dev.measuredGeneEnsemblId)
    subset = ext.loc[ext.unseen_gene]
    assert (len(subset), int(subset.y.sum())) == (439, 59)
    dev[KEY + XCOL + ["row_id", "Dataset", "y"]].to_csv(
        out / "development.tsv", sep="\t", index=False)
    ext[KEY + XCOL + ["row_id", "Dataset", "unseen_gene"]].to_csv(
        out / "external_features.tsv", sep="\t", index=False)
    ext[["row_id", "y", "EffectSize", "PowerAtEffectSize25"]].to_csv(
        out / "external_truth.tsv", sep="\t", index=False)
    audit = pd.concat([dev.assign(split="dev"), ext.assign(split="external")])
    print(audit.groupby(["split", "Dataset"])["y"].agg(["size", "sum"]))


if __name__ == "__main__":
    main()
