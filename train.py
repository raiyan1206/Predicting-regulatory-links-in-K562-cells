import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from kernel import AngleMap, KernelMap
from prepare import XCOL

FAMILIES = ["distance", "ridge", "interaction", "rbf", "product", "quantum", "boosting"]


def grouped(X, y, groups, n, seed):
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y, groups))
    for a, b in splits:
        if set(groups[a]) & set(groups[b]) or np.unique(y[b]).size != 2:
            raise ValueError("Invalid chromosome fold; inspect support")
    return splits


def fit_family(X, y, groups, family, fast=False):
    ridge = LogisticRegression(max_iter=1000, solver="lbfgs")
    grid = {"lr__C": [1.0] if fast else [0.1, 1.0, 10.0]}
    steps = [("scale", AngleMap())]
    if family == "interaction":
        steps.append(("terms", PolynomialFeatures(
            degree=2, interaction_only=True, include_bias=False)))
    if family in {"quantum", "product", "rbf"}:
        steps.append(("kernel", KernelMap(mode=family)))
        grid["kernel__m"] = [32] if fast else [32, 64]
        grid["kernel__layers"] = [1] if fast else [1, 2]
    if family == "boosting":
        steps.append(("boost", HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, l2_regularization=1.0,
            early_stopping=False, random_state=17)))
        grid = {"boost__max_leaf_nodes": [7] if fast else [7, 15],
                "boost__min_samples_leaf": [30] if fast else [30, 75]}
    else:
        steps.append(("lr", ridge))
    splits = grouped(X, y, groups, 2 if fast else 3, 29)
    search = GridSearchCV(Pipeline(steps, memory="cache"), grid,
                          scoring="average_precision", cv=splits, n_jobs=1,
                          error_score="raise", refit=True)
    return search.fit(X, y)


def calibrate(raw, y):
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(raw[:, None], y)
    prob = cal.predict_proba(raw[:, None])[:, 1]
    _, recall, thresholds = precision_recall_curve(y, prob)
    return cal, float(thresholds[recall[:-1] >= 0.70].max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="Use synthetic data to check software and exit.")
    args = parser.parse_args()
    fast = args.smoke
    if fast:
        rng = np.random.default_rng(9)
        X = rng.gamma(2, 1, size=(240, 4))
        groups = np.repeat(np.arange(12), 20)
        y = np.tile(([1] * 4) + ([0] * 16), 12)
        ids = np.arange(len(y)).astype(str)
    else:
        d = pd.read_csv("data/development.tsv", sep="\t")
        X, y = d[XCOL].to_numpy(), d.y.to_numpy()
        groups, ids = d.chrom.to_numpy(), d.row_id.to_numpy()
    out = Path("smoke_fit" if fast else "fit")
    out.mkdir(exist_ok=False)
    splits = grouped(X, y, groups, 2 if fast else 5, 17)
    fold = np.empty(len(y), dtype=int)
    for i, (_, val) in enumerate(splits):
        fold[val] = i
    pd.DataFrame({"row_id": ids, "chrom": groups, "fold": fold}).to_csv(
        out / "folds.tsv", sep="\t", index=False)
    results = []
    for family in FAMILIES:
        start = time.monotonic()
        print("Fitting", family, flush=True)
        scores = np.empty(len(y))
        settings = []
        for tr, va in splits:
            if family == "distance":
                scores[va] = -np.log1p(X[va, 0])
                continue
            search = fit_family(X[tr], y[tr], groups[tr], family, fast)
            scores[va] = search.decision_function(X[va])
            settings.append(search.best_params_)
        cal, threshold = calibrate(scores, y)
        model = None
        if family != "distance":
            final = fit_family(X, y, groups, family, fast)
            model = final.best_estimator_
            settings.append(final.best_params_)
        payload = dict(model=model, calibrator=cal, threshold=threshold)
        joblib.dump(payload, out / f"{family}.joblib")
        pd.DataFrame({"row_id": ids, "fold": fold, "score": scores}).to_csv(
            out / f"{family}_oof.tsv", sep="\t", index=False)
        results.append(dict(family=family, oof_ap=average_precision_score(y, scores),
                            settings=settings, threshold=threshold,
                            wall_seconds=time.monotonic()-start))
    reference = max((r for r in results if r["family"] in
                     {"distance", "ridge", "interaction", "rbf"}),
                    key=lambda r: r["oof_ap"])["family"]
    lock = dict(selected_classical=reference, models=results, cpu=platform.machine())
    (out / "locked.json").write_text(json.dumps(lock, indent=2))
    print(out, "selected classical comparator:", reference)


if __name__ == "__main__":
    main()
