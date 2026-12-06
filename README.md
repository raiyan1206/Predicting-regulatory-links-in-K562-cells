# Predicting Regulatory Links in K562 Cells

This repository compares quantum and classical machine-learning models for predicting enhancer–gene regulatory links in K562 cells. Each row represents a candidate enhancer paired with a target gene. The task is to rank experimentally supported pairs near the top of a list.

The project contains two experiments:

1. **Original benchmark.** Train seven models on four biological measurements, freeze their predictions, and evaluate them on five independent K562 screens.
2. **Three-annotation extension.** Add CTCF signal, H3K27me3 signal, and a target-gene expression indicator to the quantum and classical RBF models. Evaluate the change using the same development rows and chromosome folds as the original experiment.

## Main results

| Evaluation | Pairs | Positives | Quantum AP | Classical RBF AP |
|---|---:|---:|---:|---:|
| Original four features, development out-of-fold predictions | 10,356 | 471 | 0.4991 | 0.5064 |
| Four original features plus three annotations, development out-of-fold predictions | 10,356 | 471 | 0.5664 | 0.5814 |
| Original models, all independent K562 screens | 1,918 | 118 | 0.5388 | 0.5382 |
| Original models, independent pairs covered by both published comparators | 1,611 | 96 | 0.5678 | 0.5738 |

**What improved?** Adding the three annotations increased development average precision by **0.0673** for the quantum model and **0.0750** for classical RBF. Both comparisons use the same 10,356 pairs and the same held-out chromosomes. Independent-screen evaluation of the augmented models remains open.

**What did the external benchmark establish?** On all 1,918 independent K562 pairs, the original quantum and RBF models had nearly identical AP. The paired quantum-minus-RBF difference was **+0.00064**, with a 95% locus-bootstrap interval of **−0.02292 to +0.02279**. On the 1,611 pairs covered by both published methods, ABC achieved **0.5854** and ENCODE-rE2G achieved **0.6953**.

**Where to verify the numbers:** [original development scores](fit/locked.json) · [three-annotation development scores](promoter_run/context_summary.json) · [external metrics](results/metrics.tsv) · [matched comparisons](results/k562_robustness.tsv) · [paired uncertainty intervals](results/paired_delta_ap.tsv)

## Contents

- [Data sources](#data-sources)
- [Data preparation and screen counts](#data-preparation-and-screen-counts)
- [Features and labels](#features-and-labels)
- [How the models work](#how-the-models-work)
- [Training, validation, and calibration](#training-validation-and-calibration)
- [The three-annotation extension](#the-three-annotation-extension)
- [How the evaluation metrics are calculated](#how-the-evaluation-metrics-are-calculated)
- [Reproduce the experiment](#reproduce-the-experiment)
- [Verify the reported scores without retraining](#verify-the-reported-scores-without-retraining)
- [Repository file guide](#repository-file-guide)
- [How to interpret the figures](#how-to-interpret-the-figures)

## Data sources

The analysis starts from published GRCh38 tables. The experimental labels, genomic coordinates, normalized signals, and target-gene annotations come from the upstream benchmark. The two published comparator scores come from ENCODE.

| Source | Data used | Used by |
|---|---|---|
| [Engreitz Lab CRISPR comparison, release v1.0.0](https://github.com/EngreitzLab/CRISPR_comparison/tree/v1.0.0) | Versioned source of the development and held-out perturbation tables | `fetch.py`, `prepare.py` |
| [K562 development table](https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/v1.0.0/resources/crispr_data/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz) | Development pairs, labels, four original features, and the three additional annotations | `prepare.py`, `promoter_kernel.py` |
| [Held-out five-cell-type table](https://raw.githubusercontent.com/EngreitzLab/CRISPR_comparison/v1.0.0/resources/crispr_data/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz) | Independent K562 pairs, four other cell types, and annotations for sensitivity analysis | `prepare.py`, `chromatin_check.py`, `transfer.py` |
| [ENCODE ABC scores — ENCFF681DDZ](https://www.encodeproject.org/files/ENCFF681DDZ/) | Published K562 Activity-by-Contact scores. The script reads `ABC.Score` and `TargetGeneEnsembl_ID`. | `domain_scores.py` |
| [ENCODE-rE2G scores — ENCFF970QAX](https://www.encodeproject.org/files/ENCFF970QAX/) | Published K562 regulatory scores. The script reads `Score` and `TargetGeneEnsemblID`. | `domain_scores.py` |

**Benchmark publication:** Gschwind et al., [“An encyclopedia of human enhancer–gene regulatory interactions.”](https://doi.org/10.1038/s41586-026-10781-4)

### Download integrity

`fetch.py` checks the SHA-256 of each compressed benchmark file and writes its filename, byte count, digest, and URL to `raw/manifest.tsv`. `domain_scores.py` checks the compressed byte count and MD5 of each ENCODE file.

| File | Expected verification value |
|---|---|
| `EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz` | SHA-256 `9eddfe18f6797ba33db8ba7e75378cc6af6b79cbb83f62d470c6e0cefed79405` |
| `EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz` | SHA-256 `7783534a5ecd0a3b4bccb1923d60c0507536afb81dc0c886392667df4e5ffd38` |
| `ENCFF681DDZ.bed.gz` | 408,420,139 bytes; MD5 `c03f0239d9f83476bd19ac88496624d8` |
| `ENCFF970QAX.bed.gz` | 333,743,457 bytes; MD5 `935d4418891babd748cd74dc074cf73f` |

The raw files can be regenerated with the download commands below. Readers who only want to verify the reported AP values can use the committed predictions directly.

## Data preparation and screen counts

[prepare.py](prepare.py) identifies a pair using five fields in this order:

```text
chrom | chromStart | chromEnd | measuredGeneEnsemblId | CellType
```

The script concatenates these values with `|` to create `row_id`. This identifier connects the same pair across features, labels, predictions, and comparator scores. A gene name alone is insufficient because several candidate enhancers can be tested against the same gene.

The importer parses the literal `TRUE` and `FALSE` values, checks that the included connections are valid, verifies unique and complete keys, and checks that the four core inputs are finite and nonnegative after taking the absolute distance. It also checks that a development interval and an external interval do not overlap for the same target gene on the same chromosome.

| Partition | Screen | Tested pairs | Positive pairs |
|---|---|---:|---:|
| Development | Gasperini2019 | 5,299 | 360 |
| Development | Nasser2021 | 3,751 | 88 |
| Development | Schraivogel2020 | 1,306 | 23 |
| **Development total** | **3 screens** | **10,356** | **471** |
| External K562 | K562_DC_TAP | 1,252 | 12 |
| External K562 | Klann | 33 | 21 |
| External K562 | Morris | 184 | 35 |
| External K562 | Reilly | 8 | 8 |
| External K562 | Xie | 441 | 42 |
| **External total** | **5 screens** | **1,918** | **118** |

Reilly contains eight positive pairs and zero negative pairs. It contributes rows to the pooled analysis, but its within-screen ability to distinguish positives from negatives cannot be estimated. The original screen counts are recorded in [data_audit.txt](data_audit.txt).

## Features and labels

| Column | Meaning | Role |
|---|---|---|
| `distanceToTSS` | Absolute distance in base pairs to the target transcription start site | Original input 1 |
| `DHS.RPM` | Released normalized DNase hypersensitivity signal, a measure of chromatin accessibility | Original input 2 |
| `H3K27ac.RPM` | Released normalized H3K27ac histone-mark signal | Original input 3 |
| `H3K4me1.RPM` | Released normalized H3K4me1 histone-mark signal | Original input 4 |
| `CTCF.RPM` | Released normalized CTCF signal | Added continuous annotation |
| `H3K27me3.RPM` | Released normalized H3K27me3 histone-mark signal | Added continuous annotation |
| `measuredGeneUbiquitousExpressed` | Released binary flag indicating whether the target gene is classified as ubiquitously expressed | Added binary annotation |
| `Regulated` / `y` | The released experimental call. `TRUE` becomes `y=1`; `FALSE` becomes `y=0`. | Prediction target |
| `Dataset` / `chrom` | Experimental screen / chromosome | Screen-level reporting / grouped validation |
| `EffectSize`, `pValueAdjusted`, `PowerAtEffectSize25` | Released effect size, adjusted significance, and power | Eligibility checks or interpretation |
| `elementChromatinCategory`, `direct_vs_indirect_negative` | Released chromatin category and direct-effect weight | Secondary sensitivity analysis |

A positive label means the upstream screen reported a regulatory effect for that pair. A negative label describes the result under that screen’s experimental conditions. The project takes the released labels and normalized signals as inputs.

## How the models work

### Scale the original measurements

[AngleMap in kernel.py](kernel.py) fits a separate transformation for each of the four original input columns. For each training partition:

1. Calculate `u = log(1 + x)`.
2. Estimate the 1st and 99th percentiles of `u`, denoted by `L` and `H`.
3. Scale the value to an angle between zero and π:

   ```text
   angle = π × clip((u − L) / (H − L), 0, 1)
   ```

4. If the training range is zero, assign angle zero.
5. Reuse the fitted bounds when transforming validation or external rows.

Learning the bounds inside the training fold keeps held-out rows from influencing the transformation.

### Compare seven model families

| Family in the code | How it produces a ranking |
|---|---|
| `distance` | Uses `−log(1 + absolute distance)`. Shorter distances receive higher scores. |
| `ridge` | Fits L2-regularized logistic regression to the four scaled inputs. |
| `interaction` | Adds pairwise products of the scaled inputs to L2-regularized logistic regression. |
| `rbf` | Computes classical radial basis function similarities to training landmarks, transforms those similarities, and fits logistic regression. |
| `product` | Uses a four-qubit product-state feature map, omitting the adjacent ZZ gates, followed by the landmark transform and logistic regression. |
| `quantum` | Uses a four-qubit fidelity feature map with adjacent ZZ gates, followed by the landmark transform and logistic regression. |
| `boosting` | Fits histogram gradient boosting. The search varies maximum leaves and minimum samples per leaf. |

### Calculate the quantum and classical kernels

The **quantum model** assigns one angle to each of four qubits. Each circuit layer applies a Hadamard and a Z rotation to each qubit, followed by ZZ rotations on the three adjacent qubit pairs. For adjacent angles `x[j]` and `x[j+1]`, the ZZ rotation angle is `x[j] × x[j+1] / π`. The model tests one or two layers.

A four-qubit circuit produces a 16-entry statevector. For two rows `a` and `b`, their quantum similarity is:

```text
K(a, b) = |⟨ψ(a) | ψ(b)⟩|²
```

The benchmark calculates these statevectors numerically on a CPU. The batched implementation checks selected landmark states against Qiskit’s statevector calculation. Optional hardware circuits are documented separately below.

The **classical RBF model** compares the scaled features directly:

```text
K(a, b) = exp(−γ × ||a − b||²)
```

The implementation tests `γ = 0.5 / median_distance²` and `γ = 2 / median_distance²`, where the denominator is the median of the nonzero **squared** distances between training landmarks. In the RBF pipeline, the parameter named `layers` selects between these two bandwidths.

### Convert similarities into model inputs

A seeded permutation selects 32 or 64 training rows as landmarks. The first 32 are shared between the two settings. The code computes the landmark-to-landmark matrix `W`, symmetrizes it, and uses an eigendecomposition to construct a regularized inverse square root. For an eigenvalue `λ`, the factor is:

```text
1 / sqrt(max(λ, 0) + 10⁻⁸)
```

Each candidate pair is then represented by:

```text
landmark features = similarities to the stored landmarks × inverse square root of W
```

Logistic regression uses this feature vector. New rows reuse the stored scaling bounds, landmarks, matrix transform, and fitted coefficients.

## Training, validation, and calibration

[train.py](train.py) uses nested chromosome-grouped cross-validation.

| Stage | What happens |
|---|---|
| Outer validation | Five outer folds hold out entire chromosomes. Each development row receives one prediction from a model trained without its chromosome. Outer split seed: `17`. |
| Inner tuning | Three chromosome-grouped folds inside each outer training partition select settings by mean inner-fold AP. Inner split seed: `29`. |
| Model settings | Logistic regression tests `C = 0.1, 1, 10`. Kernel models test 32 or 64 landmarks and two circuit-depth or RBF-bandwidth choices. Boosting tests 7 or 15 maximum leaves and minimum leaf sizes of 30 or 75. |
| Development reporting | The code pools all outer-fold decision scores and calculates one AP per family. This pooled `oof_ap` can differ from the arithmetic mean of the five fold APs. |
| Final fit | Each trainable family is tuned and refitted using all development rows. Its first five saved settings correspond to the outer folds; the sixth corresponds to the final fit. |
| Calibration | A logistic sigmoid fitted to pooled out-of-fold scores maps each family’s raw decision score to a probability. |
| Operating threshold | The code selects the highest development probability threshold that achieves at least 70% recall on the pooled development predictions. |
| Primary classical comparator | The largest pooled OOF AP among `distance`, `ridge`, `interaction`, and `rbf` determines the primary classical comparator. The archived run selected `rbf`. |

The fold assignments are stored in [fit/folds.tsv](fit/folds.tsv). The selected comparator, settings, AP values, and thresholds are in [fit/locked.json](fit/locked.json).

## The three-annotation extension

[promoter_kernel.py](promoter_kernel.py) joins the three additional annotations from the original training table to the prepared development pairs. The join must cover all **10,356 rows and 471 positives**.

The extension changes the inputs to the final regression stage:

```text
Four original inputs → original quantum or RBF kernel → m landmark features

CTCF.RPM                        → fold-scaled numerical feature
H3K27me3.RPM                    → fold-scaled numerical feature
measuredGeneUbiquitousExpressed → binary 0/1 feature

Final regression input = m landmark features + 3 biological annotations
```

The two continuous annotations use training-fold log and percentile scaling. The expression flag is explicitly parsed as a binary value. The quantum circuit still contains four qubits. The three added values enter the regression alongside the kernel representation.

| Runner option | Evaluation question | Main output |
|---|---|---|
| `--context` | Do all three annotations together improve rankings on held-out development chromosomes? | `promoter_run/context_summary.json` |
| `--screens` | How do the augmented models perform when one development study is held out and the other studies provide training data? | `promoter_run/screen_holdout.tsv` |

The committed `promoter_run/` contains the `--context` experiment. Both modes create the same destination directory and refuse to overwrite it. The observed AP gains measure the contribution of the three annotations **together**; this experiment does not estimate each annotation’s individual contribution.

## How the evaluation metrics are calculated

| Quantity | Calculation |
|---|---|
| **Average precision (AP)** | Rank rows by descending score. At each distinct score threshold, multiply the increase in recall by precision and sum those contributions. The implementation uses `sklearn.metrics.average_precision_score`. |
| **Prevalence** | Number of positive pairs divided by number of scored pairs. On the four-way matched comparison, this is `96 / 1,611 ≈ 0.060`. |
| **Development AP gain** | Augmented pooled OOF AP minus original pooled OOF AP for the same model family on the same development pairs. |
| **Precision at 20** | Number of positive pairs among the top 20 divided by 20, or by the available number of rows when fewer than 20 exist. Ties are broken by ascending `row_id`. On all external K562 rows, quantum recovered 18 positives in its top 20. |
| **Brier score** | Mean of `(predicted probability − observed label)²`. Lower values indicate smaller probability errors. |
| **Calibration** | Group predicted probabilities into bins of width 0.1. Report each bin’s count, mean predicted probability, and observed fraction of positive pairs. |
| **Threshold performance** | Apply the threshold frozen during development. The original quantum model called 110 external K562 pairs positive. Of these, 62 were supported and 48 were unsupported. External recall was `62 / 118 ≈ 52.5%`. |
| **Top-decile false fraction** | Rank by predicted probability, select the first `ceil(0.10 × n)` rows, and calculate the fraction with label zero. |
| **Paired AP difference** | Compute AP for both models on identical scored rows and subtract the right-hand model’s AP from the left-hand model’s AP. |
| **95% paired locus-bootstrap interval** | Connect pairs that share a target gene or overlapping enhancer intervals. Resample the resulting connected blocks with replacement 2,000 times using seed `17`. Retain draws with both classes and report the 2.5th and 97.5th percentiles of the paired differences. |
| **Feature-deletion effect** | Hold one original input at zero throughout development and external scoring, refit the model, and calculate `full AP − reduced AP`. Removing distance reduced quantum AP from `0.5388` to about `0.1801`. |

### Why the external denominators differ

[domain_scores.py](domain_scores.py) matches published K562 scores on chromosome, target Ensembl ID, and enhancer interval. It prefers an exact interval with one distinct score. If an exact interval is unavailable, it accepts a single uniquely overlapping interval with one distinct score. Uncovered or ambiguous pairs remain missing.

- **1,918 pairs:** all original externally scored K562 pairs.
- **1,616 pairs:** pairs available for the pairwise quantum–ABC comparison.
- **1,611 pairs:** pairs covered by both ABC and ENCODE-rE2G, used for the four-way comparison.
- **439 pairs:** external pairs whose target gene was absent from development.
- **390 pairs:** external pairs whose target gene and enhancer interval were both absent from development.

Use the same rows for both sides of a comparison. For example, compare ENCODE-rE2G’s `0.6953` with quantum’s `0.5678` on the 1,611 matched pairs.

## Reproduce the experiment

### 1. Clone the repository and prepare an empty run directory

The repository includes completed runs. Several scripts create their output directories or prediction files exclusively. A fresh run directory lets you reproduce the workflow while preserving the archived evidence.

```bash
git clone https://github.com/raiyan1206/Predicting-regulatory-links-in-K562-cells.git
cd Predicting-regulatory-links-in-K562-cells

repo_root="$PWD"
run_root="$(mktemp -d ../k562-run.XXXXXX)"

cp "$repo_root"/*.py \
   "$repo_root"/step6_evaluate.sh \
   "$repo_root"/requirements.lock \
   "$run_root"/

cd "$run_root"

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
```

### 2. Test the environment and prepare the data

```bash
python train.py --smoke
python fetch.py
python prepare.py > data_audit.txt
cat data_audit.txt
```

The smoke run uses 240 synthetic rows and writes to `smoke_fit/`. Check that the biological data audit gives **10,356 development pairs** and **1,918 external K562 pairs**.

### 3. Train the original models and freeze external predictions

```bash
python train.py
python -m json.tool fit/locked.json
python evaluate.py predict
```

Record the digest before joining the predictions to external outcomes:

```bash
python - <<'PY'
from hashlib import sha256
from pathlib import Path

p = Path("results/frozen_predictions.tsv")
digest = sha256(p.read_bytes()).hexdigest()
p.with_suffix(".sha256").write_text(f"{digest}  {p}\n")
PY

python evaluate.py report
```

### 4. Add published scores and create the figures

```bash
python domain_scores.py \
  --features data/external_features.tsv \
  --cache raw/encode \
  --output results/domain_scores.tsv

python evaluate.py report --comparators results/domain_scores.tsv
python plot_results.py --comparators results/domain_scores.tsv
bash step6_evaluate.sh
```

The second report uses the same frozen predictions. The Bash helper draws the separate quantum calibration plot with bin counts. Main evaluation is performed by `evaluate.py`.

### 5. Run the sensitivity, deletion, and transfer analyses

```bash
python k562_audit.py
python ablation.py fit

python - <<'PY'
from hashlib import sha256
from pathlib import Path

p = Path("ablations/frozen_predictions.tsv")
p.with_suffix(".sha256").write_text(sha256(p.read_bytes()).hexdigest() + "\n")
PY

python ablation.py report
python chromatin_check.py
python transfer.py score
python transfer.py report
```

`chromatin_check.py` uses the deletion predictions from the preceding step. `transfer.py` applies the original frozen K562 models to GM12878, HCT116, Jurkat, and WTC11 without refitting.

### 6. Run the three-annotation experiment

```bash
python promoter_kernel.py --context
python -m json.tool promoter_run/context_summary.json
```

Read `promoter_run/run.log` for fold progress, validation AP, selected settings, and pooled scores. To run the optional study-holdout analysis in the same fresh workspace, first preserve the completed context run:

```bash
mv promoter_run promoter_run_context
python promoter_kernel.py --screens
```

### 7. Optional quantum circuit check

After the original models have been fitted:

```bash
python overlaps.py hardware_panel
python ibm_run.py hardware_panel/overlaps.qpy local_shots.json
```

When using the already committed `hardware_panel/`, run only the second command. The panel contains four self-overlap controls and 60 external-row/landmark comparisons. The local sampler uses 2,048 shots per circuit by default. Estimated fidelity is the fraction of shots returning `0000`; compare it with the ideal value at the same circuit index in `overlap_keys.tsv`.

Live IBM hardware execution uses the separate `--submit` mode, the optional IBM Runtime dependency, and a configured account and backend. The reported model AP values come from the numerical statevector benchmark.

## Verify the reported scores without retraining

Run this Python block **from the repository checkout**, where the committed predictions are available. It recalculates the scores from individual rows, checks that the original and augmented folds agree, and verifies the development results against the saved JSON summaries.

```python
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def read_table(path):
    return pd.read_csv(path, sep="\t").set_index("row_id", verify_integrity=True)


dev = read_table("data/development.tsv")
context = read_table("promoter_run/context_oof.tsv").loc[dev.index]

assert (len(dev), int(dev.y.sum())) == (10356, 471)
np.testing.assert_array_equal(dev.y, context.y)

original_summary = json.loads(Path("fit/locked.json").read_text())
context_summary = json.loads(Path("promoter_run/context_summary.json").read_text())

original_ap = {row["family"]: row["oof_ap"] for row in original_summary["models"]}
context_ap = {row["model"]: row["oof_ap"] for row in context_summary}

for model in ("quantum", "rbf"):
    original = read_table(f"fit/{model}_oof.tsv").loc[dev.index]
    np.testing.assert_array_equal(original.fold, context.fold)

    before = average_precision_score(dev.y, original.score)
    after = average_precision_score(context.y, context[model])

    np.testing.assert_allclose(
        [before, after],
        [original_ap[model], context_ap[model]],
    )
    print(f"{model}: {before:.4f} -> {after:.4f}, change {after - before:+.4f}")

predictions = read_table("results/frozen_predictions.tsv")
truth = read_table("data/external_truth.tsv")
domains = read_table("results/domain_scores.tsv")

assert set(predictions.index) == set(truth.index)
external = predictions.join(truth[["y"]]).join(domains)
matched = external.dropna(subset=["abc", "re2g"])

assert (len(external), int(external.y.sum())) == (1918, 118)
assert (len(matched), int(matched.y.sum())) == (1611, 96)

for sample, models in [
    (external, ["quantum", "rbf"]),
    (matched, ["quantum", "rbf", "abc", "re2g"]),
]:
    scores = {
        model: round(average_precision_score(sample.y, sample[model]), 4)
        for model in models
    }
    print(len(sample), scores)
```

Expected output from the archived predictions:

```text
quantum: 0.4991 -> 0.5664, change +0.0673
rbf: 0.5064 -> 0.5814, change +0.0750
1918 {'quantum': 0.5388, 'rbf': 0.5382}
1611 {'quantum': 0.5678, 'rbf': 0.5738, 'abc': 0.5854, 're2g': 0.6953}
```

## Repository file guide

This inventory describes commit `d7fa0fd`. Repeated files with the same structure are grouped under a filename pattern.

### Root files and executable scripts

| File | Purpose |
|---|---|
| [Paper_1_K562_Postdoc_Runbook.docx](Paper_1_K562_Postdoc_Runbook.docx) | Original protocol, embedded baseline Python sources, expected checks, and optional hardware procedure. |
| [requirements.lock](requirements.lock) | Exact Python package versions for reproducing the environment. |
| [.gitignore](.gitignore) | Environment, bytecode, and cache exclusions. At this commit, the final entry is `.DS_Storeraw/`, so `raw/` is not independently excluded by that line. |
| [path.txt](path.txt) | Records the original operator’s local project path. The scripts use paths relative to the project root. |
| [research_notes.txt](research_notes.txt) | Records the seed and Qiskit version used in the original work. |
| [fetch.py](fetch.py) | Downloads and verifies the versioned benchmark tables and writes the source manifest. |
| [prepare.py](prepare.py) | Validates benchmark rows and creates the development, external-feature, and external-truth tables. |
| [data_audit.txt](data_audit.txt) | Saved counts of tested and positive pairs by partition and screen. |
| [kernel.py](kernel.py) | Implements angle scaling, four-qubit encoding, batched statevectors, RBF similarity, and the landmark transform. |
| [train.py](train.py) | Runs grouped tuning, generates OOF scores, fits calibrators, refits models, and selects the primary classical comparator. |
| [evaluate.py](evaluate.py) | Freezes external predictions, joins truth during reporting, calculates metrics, and estimates paired AP intervals. |
| [domain_scores.py](domain_scores.py) | Downloads the two ENCODE comparator files, verifies them, and matches scores to external rows. |
| [plot_results.py](plot_results.py) | Generates pooled precision–recall, per-screen precision–recall, and pooled calibration figures. |
| [step6_evaluate.sh](step6_evaluate.sh) | Reads `results/calibration.tsv` and draws the standalone quantum calibration figure with bin counts. |
| [k562_audit.py](k562_audit.py) | Calculates results by screen, novelty, comparator coverage, and power; also evaluates the effect of omitting each screen from the pooled analysis. |
| [ablation.py](ablation.py) | Refits quantum and the locked classical comparator after holding one original feature constant, then reports AP changes. |
| [chromatin_check.py](chromatin_check.py) | Recalculates results under chromatin-category restrictions and published direct-effect weights. |
| [transfer.py](transfer.py) | Applies the frozen K562 models to four additional cell types and evaluates them separately. |
| [promoter_kernel.py](promoter_kernel.py) | Implements the three-annotation model, chromosome-fold evaluation, optional study holdouts, and execution logging. |
| [overlaps.py](overlaps.py) | Builds the optional circuit panel and records ideal fidelities and row-to-landmark mappings. |
| [ibm_run.py](ibm_run.py) | Samples the circuits locally or submits them to a configured IBM backend when explicitly requested. |

### Prepared data and fitted models

| File or pattern | Contents |
|---|---|
| [data/development.tsv](data/development.tsv) | Development keys, four original features, screen, and label. |
| [data/external_features.tsv](data/external_features.tsv) | External keys, four original features, screen, and unseen-target indicator. Used during prediction. |
| [data/external_truth.tsv](data/external_truth.tsv) | External row ID, label, measured effect, and power. Used during reporting. |
| [fit/folds.tsv](fit/folds.tsv) | Development row ID, chromosome, and outer-fold assignment. |
| [fit/locked.json](fit/locked.json) | Selected classical comparator, family APs, thresholds, hyperparameters, timing, and CPU architecture. |
| `fit/<family>_oof.tsv` | One table per family with development row ID, fold, and raw OOF score. |
| `fit/<family>.joblib` | Saved model, calibrator, and threshold for each family. The distance family uses a fixed scoring formula. |
| `smoke_fit/` | The same fold, lock, OOF, and model file patterns as `fit/`, generated from synthetic data for software testing. |

For both `fit/` and `smoke_fit/`, `<family>` is one of `distance`, `ridge`, `interaction`, `rbf`, `product`, `quantum`, or `boosting`.

### Three-annotation outputs

| File | Contents |
|---|---|
| [promoter_run/joined_development.tsv](promoter_run/joined_development.tsv) | Development keys, screen, label, and three joined annotations. Rejoin the four original inputs by `row_id` when needed. |
| [promoter_run/context_oof.tsv](promoter_run/context_oof.tsv) | Wide table containing both models’ OOF scores for each pair. |
| [promoter_run/context_oof_long.tsv](promoter_run/context_oof_long.tsv) | Long table containing one row per pair and model, with fold, screen, label, and score. |
| [promoter_run/context_summary.json](promoter_run/context_summary.json) | Pooled OOF AP, selected settings, and elapsed time for each augmented model. |
| `promoter_run/context_models.joblib` | Final augmented estimators fitted to the complete development set. |
| [promoter_run/input_sha256.json](promoter_run/input_sha256.json) | Development source hash, Python and package versions, and platform information. |
| [promoter_run/run.log](promoter_run/run.log) | Execution record with fold sizes, validation APs, selected settings, and pooled results. |

### Independent K562 predictions and reports

| File | Contents |
|---|---|
| `results/frozen_predictions.tsv` | Original models’ external raw scores and calibrated probabilities. |
| `results/frozen_predictions.sha256` | Archived digest of the frozen external prediction file. |
| `results/domain_scores.tsv` | Matched ABC and ENCODE-rE2G scores by external row ID. |
| `results/domain_scores_audit.tsv` | Match type and overlap count for each source and pair. |
| `results/metrics.tsv` | AP, prevalence, top-20 hits, probability error, and threshold results by model and evaluation group. |
| `results/calibration.tsv` | Bin counts, mean predicted probabilities, and observed positive fractions. |
| `results/paired_delta_ap.tsv` | Paired external AP differences, locus counts, valid bootstrap draws, and interval bounds. |
| `results/k562_overlap_flags.tsv` | Row-level flags for target novelty, enhancer overlap, and joint novelty. |
| `results/k562_robustness.tsv` | Subset and screen-specific results, including the four-way common-coverage comparison. |
| `results/k562_sensitivity_intervals.tsv` | Paired AP intervals for selected novelty and common-coverage subsets. |
| `results/chromatin_categories.tsv` | Counts and positives by released chromatin category. |
| `results/chromatin_ap.tsv` | Ordinary and direct-weighted AP under the specified chromatin restrictions. |
| `results/chromatin_delta.tsv` | Selected paired AP contrasts within the H3K27ac-or-high subset. |

The powered-negative sensitivity analysis retains all positives and negatives with `PowerAtEffectSize25 >= 0.8`. The weighted chromatin analysis supplies the upstream `direct_vs_indirect_negative` values as `sample_weight` when calculating AP.

### Feature deletion, transfer, and circuit outputs

| File or pattern | Contents |
|---|---|
| `ablations/quantum_minus_<feature>.joblib` | Four refitted quantum models, one per removed input. |
| `ablations/rbf_minus_<feature>.joblib` | Four refitted classical RBF models, one per removed input. |
| `ablations/frozen_predictions.tsv` | Frozen external scores and probabilities from the eight deletion fits. |
| `ablations/frozen_predictions.sha256` | Digest of the deletion prediction file. |
| `ablations/feature_deletion.tsv` | Full and reduced AP, full and reduced Brier score, paired AP changes, and uncertainty intervals. |
| `results/transfer/frozen_predictions.tsv` | Original K562 model scores for GM12878 (68 pairs), HCT116 (396), Jurkat (75), and WTC11 (1,921). |
| `results/transfer/metrics.tsv` | Per-cell-type AP and top-10 counts for all pairs, new targets, and new pairs. A new pair excludes an overlapping development interval for the same target. |
| `results/transfer/delta.tsv` | Paired quantum-minus-RBF AP differences and intervals by cell type. |
| `hardware_panel/overlaps.qpy` | Serialized Qiskit circuits for the optional overlap experiment. |
| `hardware_panel/overlap_keys.tsv` | Circuit index, external row ID, landmark index, and ideal fidelity. Landmark `−1` denotes a self-overlap control. |

## How to interpret the figures

| Figure | Question it answers | How to read it |
|---|---|---|
| [Pooled precision–recall](results/figures/k562_precision_recall.png) | Which method ranks more supported links highly on common external rows? | Compare models on the same 1,611 pairs when both published scores are included. The dashed line shows positive prevalence. |
| [Precision–recall by screen](results/figures/k562_precision_recall_by_screen.png) | Does ranking performance differ across experimental screens? | Read AP alongside each panel’s sample size and prevalence. Reilly contains a single class. |
| [Pooled calibration](results/figures/k562_calibration.png) | Do predicted probabilities agree with observed frequencies? | The diagonal represents agreement. A point above it means the observed positive fraction exceeded the mean prediction for that bin. |
| [Quantum calibration with bin counts](results/calibration_quantum.png) | How many pairs support each quantum calibration point? | Each label gives the bin count; sparsely populated bins are more sensitive to individual observations. |
| [Feature deletion](ablations/feature_deletion.png) | How much does each original input contribute after refitting? | A positive value means AP fell when that input was held constant. Distance produced the largest observed drop for both kernels. |

For the original-versus-augmented comparison, use the development OOF predictions in `fit/` and `promoter_run/`. For claims about independent screens, use the external predictions in `results/`. Always report the model, evaluation population, number of scored pairs, and metric together.
