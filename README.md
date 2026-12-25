# TNBC vs other breast cancers: a cross-validated classifier on TCGA-BRCA

Can gene expression separate triple-negative breast cancer (TNBC) from ER-positive and HER2-positive breast cancer? This repository tests that with logistic regression and random forest models on public TCGA-BRCA data, and reports honest cross-validated performance.

It builds on my earlier [TNBC expression analysis](https://github.com/yuvrajtomar-git/tnbc-expression-tcga), which compared four genes between subtypes with statistical tests. Here the question is predictive: how well do those genes, or a wider gene panel, classify tumours?

## Question

1. How well do four extracellular matrix genes (SPP1, LOX, FN1, COL5A1) discriminate TNBC from other breast cancers?
2. Does a wider panel of the most variable genes do better?

## Data

Public TCGA-BRCA data from UCSC Xena (xenabrowser.net, TCGA Hub): a gene-level RNA-seq matrix and the clinical table with ER, PR and HER2 status. Save them as `data/expression.gz` and `data/clinical.tsv`. Data files are not stored in this repository. If your clinical file uses other column names, edit the `CONFIG` block at the top of `tnbc_classifier.py`.

## Methods

- **Labels:** TNBC (ER-negative, PR-negative, HER2-negative) = 1. Other = 0, made up of ER-positive/HER2-negative and HER2-positive tumours.
- **Feature set 1:** the four genes above.
- **Feature set 2:** the 500 most variable genes. The receptor genes that define the labels (ESR1, PGR, ERBB2) are excluded, because they would make the task trivially circular. The variance filter is fitted on the training data of each fold only.
- **Models:** logistic regression (standardised features, balanced class weights) and random forest (300 trees, balanced class weights).
- **Evaluation:** 5-fold stratified cross-validation repeated 3 times. I report ROC AUC (mean and standard deviation across folds), average precision and balanced accuracy, plus out-of-fold ROC curves.

## How to run

```bash
pip install -r requirements.txt
python tnbc_classifier.py
```

Outputs go to `results/`:

- `cv_results.csv`: performance of each feature set and model
- `roc_curves.png`: out-of-fold ROC curves
- `four_gene_coefficients.csv`: standardised logistic regression coefficients for the four genes

## Results

_Add after running on the real data._

- Samples: [n] (TNBC [n], other [n])
- Four genes: ROC AUC [value] (logistic regression), [value] (random forest)
- Top 500 variable genes: ROC AUC [value] (logistic regression), [value] (random forest)
- Figure: `results/roc_curves.png`

## Limitations

- Labels come from clinical annotations of receptor status, which can be incomplete or inconsistent.
- Only TCGA data is used. There is no external validation cohort, so performance may not generalise.
- Cross-validation estimates are optimistic if there is hidden structure in the data, such as batch effects.
- This is an exploratory analysis, not a diagnostic tool.

## Licence

MIT
