# TNBC vs other breast cancers: a cross-validated classifier on TCGA-BRCA

Can gene expression separate triple-negative breast cancer (TNBC) from ER-positive and HER2-positive breast cancer? This repository tests that with logistic regression and random forest models on public TCGA-BRCA data, and reports cross-validated performance.

It builds on my earlier [TNBC expression analysis](https://github.com/yuvrajtomar-git/tnbc-expression-tcga), which compared four genes between subtypes with statistical tests. Here the question is predictive: how well do those genes, or a wider gene panel, classify tumours?

## Question

1. How well do four extracellular matrix genes (SPP1, LOX, FN1, COL5A1) discriminate TNBC from other breast cancers?
2. Does a wider panel of the most variable genes do better?

## Data

Public TCGA-BRCA data from UCSC Xena (xenabrowser.net, TCGA Hub): a gene-level RNA-seq matrix and the clinical table with ER, PR and HER2 status. Save them as `data/expression.gz` and `data/clinical.tsv`. Data files are not stored in this repository. If your clinical file uses other column names, edit the `CONFIG` block at the top of `tnbc_classifier.py`.

## Methods

- **Labels:** TNBC (ER-negative, PR-negative, HER2-negative) = 1. Other = 0, made up of ER-positive/HER2-negative and HER2-positive tumours.
- **Feature set 1:** the four genes above.
- **Feature set 2:** the 500 most variable genes. The receptor genes that define the labels (ESR1, PGR, ERBB2) are excluded. The variance filter is fitted on the training data of each fold only.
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

TNBC (n = 123) versus other breast cancers (ER-positive or HER2-positive, n = 600). Values are means over 5-fold cross-validation repeated 3 times, with the standard deviation of ROC AUC across folds in brackets. A random classifier has a ROC AUC of 0.5, and its average precision equals the TNBC prevalence (about 0.17).

| Features | Model | ROC AUC | Average precision | Balanced accuracy |
|----------|-------|---------|-------------------|-------------------|
| 4 ECM genes | Logistic regression | 0.78 (0.04) | 0.47 | 0.72 |
| 4 ECM genes | Random forest | 0.74 (0.04) | 0.43 | 0.59 |
| Top 500 variable genes | Logistic regression | 0.95 (0.03) | 0.82 | 0.90 |
| Top 500 variable genes | Random forest | 0.96 (0.03) | 0.87 | 0.89 |

The four extracellular matrix genes carry some signal but are not enough on their own. The wider panel separates TNBC from the other groups very well, which fits TNBC being transcriptionally distinct from hormone receptor positive tumours.

![ROC curves](results/roc_curves.png)

## Limitations

- Labels come from clinical annotations of receptor status, which can be incomplete or inconsistent.
- The wide panel excludes ESR1, PGR and ERBB2, but other genes still track hormone receptor status. Part of the high AUC probably comes from the model recovering the receptor label through correlated genes. Finding which genes drive the result is the next step.
- Only TCGA data is used. There is no external validation cohort, so performance may not generalise.
- Cross-validation can be optimistic if there is hidden structure in the data, such as batch effects.
- This is an exploratory analysis, not a diagnostic tool.

## Licence

MIT
