#!/usr/bin/env python3
"""Exploratory K562 context-feature experiment described in K562_Programmer_Review.docx.

Run from the original project root. It reads raw/ and data/, writes only to a new
promoter_run/ directory, and keeps labels out of feature construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from kernel import AngleMap, KernelMap
from prepare import KEY, XCOL, boolean

EXTRA_CONT = ["CTCF.RPM", "H3K27me3.RPM"]
EXPR = "measuredGeneUbiquitousExpressed"
FEATURES = XCOL + EXTRA_CONT + [EXPR]
EXPECTED_ROWS, EXPECTED_POSITIVES = 10356, 471
OUT = Path("promoter_run")
LOG_PATH = None


def log(message):
    """Print each major procedure and mirror it to the run log."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    if LOG_PATH is not None:
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class ContextMap(TransformerMixin, BaseEstimator):
    """Four original kernel features plus three fold-scaled context annotations."""
    def __init__(self, mode="quantum", m=32, layers=1, seed=17):
        self.mode, self.m, self.layers, self.seed = mode, m, layers, seed

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.kernel_scale_ = AngleMap().fit(X[:, :4])
        self.context_low_, self.context_high_ = np.percentile(
            np.log1p(X[:, 4:6]), [1, 99], axis=0
        )
        self.kernel_ = KernelMap(
            mode=self.mode, m=self.m, layers=self.layers, seed=self.seed
        ).fit(self.kernel_scale_.transform(X[:, :4]))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        kernel_part = self.kernel_.transform(
            self.kernel_scale_.transform(X[:, :4])
        )
        span = self.context_high_ - self.context_low_
        scaled = (np.log1p(X[:, 4:6]) - self.context_low_) / np.where(
            span > 0, span, 1
        )
        context_part = np.pi * np.where(span > 0, np.clip(scaled, 0, 1), 0)
        return np.column_stack((kernel_part, context_part, X[:, 6]))


def load_context_data():
    raw = Path("raw/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz")
    log(f"Loading benchmark annotations from {raw}")
    if not raw.exists():
        raise FileNotFoundError(f"Missing benchmark table: {raw}")
    needed = KEY + XCOL + EXTRA_CONT + [EXPR, "Regulated", "ValidConnection", "Dataset"]
    full = pd.read_csv(raw, sep="\t", usecols=needed)
    full = full.loc[full.CellType.eq("K562")].copy()
    log(f"Loaded {len(full):,} K562 source rows")
    if full[KEY].isna().any().any() or full.duplicated(KEY).any():
        raise ValueError("Original table has missing or duplicate join keys")
    full["row_id"] = full[KEY].astype(str).agg("|".join, axis=1)

    # Match annotation columns onto the exact development rows with a key-checked join.
    base = pd.read_csv("data/development.tsv", sep="\t")
    log(f"Loaded {len(base):,} prepared development rows")
    annotations = full[KEY + EXTRA_CONT + [EXPR, "row_id"]]
    joined = base.merge(annotations, on=KEY, how="left", validate="one_to_one",
                        suffixes=("", "_annotation"), indicator=True)
    if len(joined) != len(base) or not joined["_merge"].eq("both").all():
        raise ValueError("Annotation join did not retain every development row")
    if not joined.row_id.eq(joined.row_id_annotation).all():
        raise ValueError("Stable row identifiers differ after the keyed join")
    joined = joined.drop(columns=["_merge", "row_id_annotation"])
    if (len(joined), int(joined.y.sum())) != (EXPECTED_ROWS, EXPECTED_POSITIVES):
        raise ValueError("Expected 10,356 rows and 471 positives")
    log(f"Annotation join passed: {len(joined):,} rows, {int(joined.y.sum()):,} positives")
    for col in EXTRA_CONT:
        joined[col] = pd.to_numeric(joined[col], errors="raise")
    if not np.isfinite(joined[EXTRA_CONT].to_numpy()).all() or (joined[EXTRA_CONT] < 0).any().any():
        raise ValueError("Context continuous annotations must be finite and nonnegative")
    values = joined[EXPR].astype("string").str.strip().str.upper()
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all() and numeric.isin([0, 1]).all():
        joined[EXPR] = numeric.astype(int)
    elif values.isin(["TRUE", "FALSE"]).all():
        joined[EXPR] = values.eq("TRUE").astype(int)
    else:
        raise ValueError(f"{EXPR} must contain explicit 0/1 or TRUE/FALSE values")
    log("Validated continuous annotations and parsed the expression flag")
    return joined


def grouped(X, y, groups, folds, seed):
    split = list(StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    ).split(X, y, groups))
    for train, test in split:
        if set(groups[train]) & set(groups[test]) or np.unique(y[test]).size != 2:
            raise ValueError("Invalid chromosome grouped fold")
    return split


def fit_model(X, y, chrom, mode, label="model"):
    log(f"{label}: starting 3-fold chromosome-grouped parameter search on {len(y):,} rows")
    pipeline = Pipeline([
        ("features", ContextMap(mode=mode)),
        ("lr", LogisticRegression(max_iter=1000, solver="lbfgs")),
    ], memory="cache")
    grid = {
        "features__m": [32, 64],
        "features__layers": [1, 2],
        "lr__C": [0.1, 1.0, 10.0],
    }
    inner = grouped(X, y, chrom, 3, 29)
    return GridSearchCV(
        pipeline, grid, scoring="average_precision", cv=inner,
        n_jobs=1, error_score="raise", refit=True, verbose=1
    ).fit(X, y)


def run_context(data):
    X = data[FEATURES].to_numpy(dtype=float)
    y, chrom = data.y.to_numpy(), data.chrom.to_numpy()
    outer = grouped(X, y, chrom, 5, 17)
    log(f"Context run: {len(y):,} rows, {int(y.sum()):,} positives, 5 chromosome folds")
    rows, models, summary = [], {}, []
    for mode in ["quantum", "rbf"]:
        start = time.monotonic()
        log(f"Starting outer-fold training for {mode}")
        pred = np.full(len(y), np.nan)
        fold_ids = np.full(len(y), -1)
        settings = []
        for fold, (tr, va) in enumerate(outer):
            log(f"{mode}: outer fold {fold + 1}/5, train={len(tr):,}, validation={len(va):,}")
            search = fit_model(X[tr], y[tr], chrom[tr], mode,
                               label=f"{mode} outer fold {fold + 1}/5")
            pred[va] = search.decision_function(X[va])
            fold_ids[va] = fold
            settings.append(search.best_params_)
            fold_ap = average_precision_score(y[va], pred[va])
            log(f"{mode}: fold {fold + 1} validation AP={fold_ap:.4f}; selected {search.best_params_}")
        log(f"{mode}: fitting final model on all development rows")
        final = fit_model(X, y, chrom, mode, label=f"{mode} final fit")
        settings.append(final.best_params_)
        log(f"{mode}: final selected settings {final.best_params_}")
        models[mode] = final.best_estimator_
        rows.append(pd.DataFrame({
            "row_id": data.row_id, "Dataset": data.Dataset, "fold": fold_ids,
            "y": y, "model": mode, "score": pred
        }))
        oof_ap = float(average_precision_score(y, pred))
        elapsed = time.monotonic() - start
        summary.append({
            "model": mode,
            "oof_ap": oof_ap,
            "settings": settings,
            "seconds": elapsed,
        })
        log(f"{mode}: pooled out-of-fold AP={oof_ap:.4f}; elapsed={elapsed:.1f}s")
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(OUT / "context_oof_long.tsv", sep="\t", index=False)
    wide = predictions.pivot(index=["row_id", "Dataset", "fold", "y"],
                             columns="model", values="score").reset_index()
    wide.to_csv(OUT / "context_oof.tsv", sep="\t", index=False)
    joblib.dump(models, OUT / "context_models.joblib")
    (OUT / "context_summary.json").write_text(json.dumps(summary, indent=2))
    log("Saved context_oof_long.tsv, context_oof.tsv, context_models.joblib, and context_summary.json")
    log("Development screen counts:\n" + wide.groupby("Dataset").y.agg(["size", "sum"]).to_string())
    log("Pooled model results:\n" + pd.DataFrame(summary)[["model", "oof_ap"]].to_string(index=False))


def run_screens(data):
    X = data[FEATURES].to_numpy(dtype=float)
    y, chrom = data.y.to_numpy(), data.chrom.to_numpy()
    rows = []
    screens = sorted(data.Dataset.unique())
    log(f"Screen-holdout run: {len(screens)} screens, training on the remaining screens each time")
    for held in screens:
        tr = data.Dataset.ne(held).to_numpy()
        va = ~tr
        if np.unique(y[va]).size != 2:
            log(f"Skipping {held}: held-out screen has one class")
            continue
        for mode in ["quantum", "rbf"]:
            log(f"Holding out {held} for {mode}: train={int(tr.sum()):,}, test={int(va.sum()):,}, positives={int(y[va].sum()):,}")
            search = fit_model(X[tr], y[tr], chrom[tr], mode,
                               label=f"{held} held-out {mode}")
            scores = search.decision_function(X[va])
            screen_ap = float(average_precision_score(y[va], scores))
            rows.append({
                "held_out_screen": held, "model": mode, "n": int(va.sum()),
                "positive": int(y[va].sum()),
                "AP": screen_ap,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
            })
            log(f"{held} held-out {mode}: AP={screen_ap:.4f}; selected {search.best_params_}")
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "screen_holdout.tsv", sep="\t", index=False)
    log("Saved screen_holdout.tsv")
    log("Screen-holdout results:\n" + result.to_string(index=False))


def main():
    global LOG_PATH
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--context", action="store_true",
                       help="Run five-fold chromosome OOF comparison.")
    group.add_argument("--screens", action="store_true",
                       help="Hold out each development screen in turn.")
    args = parser.parse_args()
    log(f"Starting promoter_kernel.py with mode={'context' if args.context else 'screens'}")
    data = load_context_data()
    OUT.mkdir(exist_ok=False)
    LOG_PATH = OUT / "run.log"
    log(f"Created output folder {OUT}")
    (OUT / "input_sha256.json").write_text(json.dumps({
        "source": "raw/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz",
        "sha256": hashlib.sha256(Path(
            "raw/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"
        ).read_bytes()).hexdigest(),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }, indent=2))
    log("Saved input SHA-256 and software-version record")
    data[KEY + ["row_id", "Dataset", "y"] + EXTRA_CONT + [EXPR]].to_csv(
        OUT / "joined_development.tsv", sep="\t", index=False
    )
    log("Saved joined_development.tsv")
    if args.context:
        run_context(data)
    else:
        run_screens(data)
    log("Run completed successfully")


if __name__ == "__main__":
    main()
