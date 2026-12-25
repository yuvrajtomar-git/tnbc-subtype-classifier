"""
Can gene expression separate triple-negative breast cancer (TNBC) from other
breast cancers?  A cross-validated machine learning analysis on public TCGA-BRCA data.

Two feature sets are compared:
  1. four extracellular matrix genes (SPP1, LOX, FN1, COL5A1)
  2. the most variable genes in the training data, excluding the receptor genes
     that define the labels (ESR1, PGR, ERBB2), to avoid a circular result

Two models are compared: logistic regression and random forest.
Put the two input files in data/ and check the CONFIG block below.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------- CONFIG ---------------------------------
EXPRESSION_FILE = "data/expression.gz"    # genes in rows (symbols), samples in columns
CLINICAL_FILE = "data/clinical.tsv"       # samples in rows
SAMPLE_COL = "sampleID"
ER_COL = "ER_Status_nature2012"
PR_COL = "PR_Status_nature2012"
HER2_COL = "HER2_Final_Status_nature2012"
POSITIVE, NEGATIVE = "Positive", "Negative"
FOUR_GENES = ["SPP1", "LOX", "FN1", "COL5A1"]
RECEPTOR_GENES = ["ESR1", "PGR", "ERBB2"]   # excluded from the broad panel
TOP_K = 500                                  # number of variable genes in feature set 2
N_SPLITS, N_REPEATS, SEED = 5, 3, 42
OUT_DIR = Path("results")
# -----------------------------------------------------------------------


class TopVariance(BaseEstimator, TransformerMixin):
    """Keep the k most variable columns, chosen on the training data only."""

    def __init__(self, k=500):
        self.k = k

    def fit(self, X, y=None):
        self.idx_ = np.argsort(np.var(X, axis=0))[::-1][: self.k]
        return self

    def transform(self, X):
        return X[:, self.idx_]


def make_labels(clin):
    er, pr, her2 = clin[ER_COL], clin[PR_COL], clin[HER2_COL]
    label = pd.Series(np.nan, index=clin.index, dtype="float")
    label[(er == POSITIVE) & (her2 == NEGATIVE)] = 0   # ER-positive
    label[her2 == POSITIVE] = 0                         # HER2-positive
    label[(er == NEGATIVE) & (pr == NEGATIVE) & (her2 == NEGATIVE)] = 1  # TNBC
    return label.dropna().astype(int)


def models(k=None):
    steps = [("topvar", TopVariance(k))] if k else []
    lr = Pipeline(steps + [("scale", StandardScaler()),
                           ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    rf = Pipeline(steps + [("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                          random_state=SEED, n_jobs=-1))])
    return {"Logistic regression": lr, "Random forest": rf}


def cross_validate(model, X, y):
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    aucs, aps, bals = [], [], []
    oof = np.zeros(len(y))
    counts = np.zeros(len(y))
    for train, test in cv.split(X, y):
        model.fit(X[train], y[train])
        prob = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y[test], prob))
        aps.append(average_precision_score(y[test], prob))
        bals.append(balanced_accuracy_score(y[test], (prob >= 0.5).astype(int)))
        oof[test] += prob
        counts[test] += 1
    return aucs, aps, bals, oof / counts


def main():
    OUT_DIR.mkdir(exist_ok=True)
    expr = pd.read_csv(EXPRESSION_FILE, sep="\t", index_col=0)
    clin = pd.read_csv(CLINICAL_FILE, sep="\t", index_col=SAMPLE_COL)
    labels = make_labels(clin)
    shared = labels.index.intersection(expr.columns)
    labels = labels.loc[shared]
    y = labels.to_numpy()
    print(f"Samples: {len(y)} (TNBC = {int(y.sum())}, other = {int((1 - y).sum())})\n")

    missing = [g for g in FOUR_GENES if g not in expr.index]
    if missing:
        raise SystemExit(f"Genes not found: {missing}")

    expr = expr.loc[:, shared].dropna(axis=0, how="any")
    four = expr.loc[FOUR_GENES].T.to_numpy(dtype=float)
    broad_genes = [g for g in expr.index if g not in RECEPTOR_GENES]
    broad = expr.loc[broad_genes].T.to_numpy(dtype=float)

    feature_sets = {"4 ECM genes": (four, None), f"Top {TOP_K} variable genes": (broad, TOP_K)}
    rows, curves = [], {}
    for fs_name, (X, k) in feature_sets.items():
        for m_name, model in models(k).items():
            aucs, aps, bals, oof = cross_validate(model, X, y)
            rows.append({
                "features": fs_name, "model": m_name,
                "roc_auc_mean": np.mean(aucs), "roc_auc_sd": np.std(aucs),
                "avg_precision_mean": np.mean(aps), "balanced_acc_mean": np.mean(bals),
            })
            curves[(fs_name, m_name)] = oof
            print(f"{fs_name:25s} {m_name:20s} AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "cv_results.csv", index=False)
    print("\nBaseline (random) AUC = 0.500; prevalence of TNBC =", round(y.mean(), 3))

    fig, ax = plt.subplots(figsize=(5.2, 5))
    for (fs_name, m_name), oof in curves.items():
        fpr, tpr, _ = roc_curve(y, oof)
        ax.plot(fpr, tpr, label=f"{fs_name}, {m_name}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("TNBC vs other breast cancers (out-of-fold)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "roc_curves.png", dpi=200)

    scaler = StandardScaler().fit(four)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(four), y)
    coef = pd.DataFrame({"gene": FOUR_GENES, "standardised_coefficient": lr.coef_[0]})
    coef.to_csv(OUT_DIR / "four_gene_coefficients.csv", index=False)
    print("\nFour-gene logistic regression (fit on all samples, for interpretation only):")
    print(coef.round(3).to_string(index=False))
    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
