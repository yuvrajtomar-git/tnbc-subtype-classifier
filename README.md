# TNBC vs other breast cancers: classifier with external validation (TCGA-BRCA and METABRIC)

Can gene expression separate triple-negative breast cancer (TNBC) from ER-positive and HER2-positive breast cancer, and does that hold in an independent cohort? This repository tests that with logistic regression and random forest models trained on TCGA-BRCA and then tested on METABRIC, checks whether the result is just the hormone receptor genes, and relates the model score to survival.

It builds on my earlier [TNBC expression analysis](https://github.com/yuvrajtomar-git/tnbc-expression-tcga), which compared four genes between subtypes with statistical tests.

## Questions

1. How well do four extracellular matrix genes (SPP1, LOX, FN1, COL5A1) discriminate TNBC from other breast cancers?
2. Does a wider panel of the most variable genes do better, and does it hold in an independent cohort?
3. Is the performance driven by hormone receptor genes?
4. Does the model score relate to survival?

## Data

- **TCGA-BRCA** (training): gene-level RNA-seq matrix and clinical table with ER, PR and HER2 status, from UCSC Xena (TCGA Hub). Save as `data/expression.gz` and `data/clinical.tsv`.
- **METABRIC** (external validation): Illumina HT-12 microarray expression from Zenodo (record 18272235, processed from cBioPortal), saved as `data/metabric_expression.tsv.gz`, and the clinical table from cBioPortal (Breast Cancer, METABRIC, Nature 2012 and Nat Commun 2016), saved as `data/brca_metabric_clinical_data.tsv`.

Data files are not stored in this repository. METABRIC is credited to its original authors, and the cBioPortal study page lists the references.

## Methods

- **Labels:** TNBC (ER-negative, PR-negative, HER2-negative) = 1. Other = 0, made up of ER-positive/HER2-negative and HER2-positive tumours. Labels in each cohort come from that cohort's own clinical annotation.
- **Cross-platform handling:** only genes present in both cohorts are used, and each gene is standardised within its own cohort, because TCGA is RNA-seq and METABRIC is microarray.
- **Feature sets:** (1) the four genes; (2) the 500 most variable genes in TCGA, excluding ESR1, PGR and ERBB2; (3) the 500 most variable genes after also dropping any gene with an absolute correlation above 0.5 with ESR1, PGR or ERBB2 in TCGA ("receptor-independent").
- **Models:** logistic regression (balanced class weights) and random forest (300 trees, balanced class weights), trained on TCGA only.
- **External evaluation:** ROC AUC with a 95% bootstrap confidence interval (1000 resamples), average precision and balanced accuracy on METABRIC.
- **Survival:** the receptor-independent logistic regression score is split at its median for Kaplan-Meier curves and log-rank tests, and entered into a Cox model with age at diagnosis, for overall survival and disease-specific survival.

The first script, `tnbc_classifier.py`, runs 5-fold cross-validation repeated 3 times within TCGA.

## How to run

```bash
pip install -r requirements.txt
python tnbc_classifier.py             # cross-validation within TCGA
python tnbc_external_validation.py    # train on TCGA, test on METABRIC
```

## Results

### Within TCGA (cross-validation)

TNBC (n = 123) versus other breast cancers (n = 600). Values are means over 5-fold cross-validation repeated 3 times.

| Features | Model | ROC AUC | Average precision | Balanced accuracy |
|----------|-------|---------|-------------------|-------------------|
| 4 ECM genes | Logistic regression | 0.78 | 0.47 | 0.72 |
| 4 ECM genes | Random forest | 0.74 | 0.43 | 0.59 |
| Top 500 variable genes | Logistic regression | 0.95 | 0.82 | 0.90 |
| Top 500 variable genes | Random forest | 0.96 | 0.87 | 0.89 |

![ROC curves within TCGA](roc_curves.png)

### External validation (trained on TCGA, tested on METABRIC)

TCGA-BRCA: 723 labelled samples (TNBC 123). METABRIC: 1,965 labelled samples (TNBC 320). The two cohorts share 16,258 genes, and 997 genes were dropped from the receptor-independent panel for correlating with ESR1, PGR or ERBB2 (this count can include genes with no variation, whose correlations are undefined).

| Features | Model | ROC AUC (95% CI) | Average precision |
|----------|-------|------------------|-------------------|
| 4 ECM genes | Logistic regression | 0.74 (0.71 to 0.77) | 0.42 |
| 4 ECM genes | Random forest | 0.67 (0.64 to 0.71) | 0.29 |
| Top 500 variable genes | Logistic regression | 0.92 (0.90 to 0.94) | 0.74 |
| Top 500 variable genes | Random forest | 0.98 (0.97 to 0.98) | 0.90 |
| Top 500, receptor-independent | Logistic regression | 0.93 (0.91 to 0.94) | 0.79 |
| Top 500, receptor-independent | Random forest | 0.96 (0.94 to 0.97) | 0.86 |

![External ROC curves](external_roc.png)

The four extracellular matrix genes carry some signal but are weaker in the independent cohort than in cross-validation. The wider panels transfer well from TCGA to METABRIC. Performance stays high when genes correlated with the receptor genes are removed, so it is not only the receptor genes. It may still partly reflect the basal-like tumour programme, which overlaps with TNBC. The most influential genes in the wide panel (for example DIO1, KCNF1, SEZ6L, TRIM58 and DEFB1) are listed in `top_genes.csv` and have not yet been interpreted biologically.

### Survival in METABRIC (receptor-independent logistic regression score)

| Endpoint | n | Events | Log-rank p (high vs low) | Cox hazard ratio per SD (95% CI) | Cox p |
|----------|---|--------|--------------------------|----------------------------------|-------|
| Overall survival | 1964 | 1135 | 0.016 | 1.07 (1.00 to 1.13) | 0.038 |
| Disease-specific survival | 1963 | 641 | 0.67 | 1.10 (1.02 to 1.19) | 0.009 |

The association with survival is weak and inconsistent between the two endpoints, so it should be read as exploratory, not as evidence that the score is prognostic. Kaplan-Meier curves are in `km_overall_survival.png` and `km_disease-specific_survival.png`.

![Overall survival](km_overall_survival.png)
![Disease-specific survival](km_disease-specific_survival.png)



## Limitations

- Receptor status labels come from different annotations in each cohort (TCGA and METABRIC), which can disagree.
- Standardising genes within each cohort helps with the RNA-seq versus microarray difference but does not remove it.
- The receptor-independent panel only removes genes correlated with ESR1, PGR and ERBB2. Other basal-like genes may still drive the result.
- The model was trained to detect TNBC, not to predict outcome, so the survival analysis is exploratory.
- This is not a diagnostic tool.

## Licence

MIT
