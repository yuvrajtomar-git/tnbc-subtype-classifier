"""
External validation of a TNBC expression classifier.

Train on TCGA-BRCA (RNA-seq), test on METABRIC (microarray), check which genes
drive the model and whether they simply track hormone receptor status, and
relate the model score to survival in METABRIC.

Put the input files in data/ and check the CONFIG block.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score, roc_curve

# ----------------------------- CONFIG ---------------------------------
# TCGA-BRCA (UCSC Xena)
TCGA_EXPR = "data/expression.gz"
TCGA_CLIN = "data/clinical.tsv"
TCGA_SAMPLE_COL = "sampleID"
TCGA_ER, TCGA_PR, TCGA_HER2 = "ER_Status_nature2012", "PR_Status_nature2012", "HER2_Final_Status_nature2012"
# METABRIC (expression from Zenodo, clinical table from cBioPortal)
MB_EXPR = "data/metabric_expression.tsv.gz"
MB_CLIN = "data/brca_metabric_clinical_data.tsv"
MB_SAMPLE_COL = "Sample ID"
MB_SYMBOL_COL = "HGNC_Symbol"
MB_ANNOTATION_COLS = ["Dataset_ID", "Entrez_Gene_ID", "HGNC_Symbol", "Ensembl_Gene_ID", "Chromosome", "Gene_Biotype"]
MB_ER, MB_PR, MB_HER2 = "ER Status", "PR Status", "HER2 Status"
MB_OS_MONTHS, MB_OS_STATUS = "Overall Survival (Months)", "Overall Survival Status"
MB_VITAL, MB_AGE = "Patient's Vital Status", "Age at Diagnosis"

POS, NEG = "Positive", "Negative"
FOUR_GENES = ["SPP1", "LOX", "FN1", "COL5A1"]
RECEPTOR_GENES = ["ESR1", "PGR", "ERBB2"]
TOP_K = 500
CORR_CUTOFF = 0.5      # genes correlated with a receptor gene above this are dropped in the receptor-independent model
SEED = 42
N_BOOT = 1000
OUT = Path("results_external")
# -----------------------------------------------------------------------
rng = np.random.default_rng(SEED)


def label_tnbc(er, pr, her2):
    lab = pd.Series(np.nan, index=er.index, dtype="float")
    lab[(er == POS) & (her2 == NEG)] = 0
    lab[her2 == POS] = 0
    lab[(er == NEG) & (pr == NEG) & (her2 == NEG)] = 1
    return lab.dropna().astype(int)


def zscore_rows(df):
    sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(df.mean(axis=1), axis=0).div(sd, axis=0).fillna(0.0)


def load_tcga():
    expr = pd.read_csv(TCGA_EXPR, sep="\t", index_col=0)
    expr = expr.groupby(expr.index).mean()
    clin = pd.read_csv(TCGA_CLIN, sep="\t", index_col=TCGA_SAMPLE_COL)
    y = label_tnbc(clin[TCGA_ER], clin[TCGA_PR], clin[TCGA_HER2])
    shared = y.index.intersection(expr.columns)
    return expr[shared], y.loc[shared]


def load_metabric():
    raw = pd.read_csv(MB_EXPR, sep="\t")
    raw = raw.dropna(subset=[MB_SYMBOL_COL]).set_index(MB_SYMBOL_COL)
    sample_cols = [c for c in raw.columns if c not in MB_ANNOTATION_COLS]
    expr = raw[sample_cols].apply(pd.to_numeric, errors="coerce")
    expr = expr.groupby(expr.index).mean()
    clin = pd.read_csv(MB_CLIN, sep="\t").set_index(MB_SAMPLE_COL)
    y = label_tnbc(clin[MB_ER], clin[MB_PR], clin[MB_HER2])
    shared = y.index.intersection(expr.columns)
    return expr[shared], y.loc[shared], clin


def boot_auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def fit_models(Xtr, ytr):
    lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    return {"Logistic regression": lr, "Random forest": rf}


def evaluate(name_fs, genes, tc_z, y_tc, mb_z, y_mb, rows, curves):
    Xtr = tc_z.loc[genes].T.to_numpy()
    Xte = mb_z.loc[genes].T.to_numpy()
    models = fit_models(Xtr, y_tc.to_numpy())
    for m_name, model in models.items():
        p = model.predict_proba(Xte)[:, 1]
        lo, hi = boot_auc(y_mb, p)
        rows.append({
            "features": name_fs, "n_genes": len(genes), "model": m_name,
            "metabric_auc": roc_auc_score(y_mb, p), "auc_ci_low": lo, "auc_ci_high": hi,
            "avg_precision": average_precision_score(y_mb, p),
            "balanced_acc": balanced_accuracy_score(y_mb, (p >= 0.5).astype(int)),
        })
        curves[(name_fs, m_name)] = p
        print(f"{name_fs:38s} {m_name:20s} METABRIC AUC {roc_auc_score(y_mb, p):.3f} (95% CI {lo:.3f} to {hi:.3f})")
    return models


def survival(clin, score, label_name):
    d = clin.loc[score.index].copy()
    d["score"] = score
    d["months"] = pd.to_numeric(d[MB_OS_MONTHS], errors="coerce")
    d["os_event"] = d[MB_OS_STATUS].astype(str).str.startswith("1").astype(float)
    d.loc[d[MB_OS_STATUS].isna(), "os_event"] = np.nan
    d["dss_event"] = (d[MB_VITAL] == "Died of Disease").astype(float)
    d.loc[d[MB_VITAL].isna(), "dss_event"] = np.nan
    d["age"] = pd.to_numeric(d[MB_AGE], errors="coerce")
    out = []
    for tag, ev in [("overall survival", "os_event"), ("disease-specific survival", "dss_event")]:
        sub = d.dropna(subset=["months", ev, "score", "age"])
        sub = sub[sub["months"] > 0]
        high = sub["score"] >= sub["score"].median()
        lr = logrank_test(sub.loc[high, "months"], sub.loc[~high, "months"], sub.loc[high, ev], sub.loc[~high, ev])
        cox_df = pd.DataFrame({"T": sub["months"], "E": sub[ev],
                               "score_per_SD": (sub["score"] - sub["score"].mean()) / sub["score"].std(),
                               "age": sub["age"]})
        cph = CoxPHFitter().fit(cox_df, "T", "E")
        hr = float(np.exp(cph.params_["score_per_SD"]))
        ci = np.exp(cph.confidence_intervals_.loc["score_per_SD"].to_numpy())
        out.append({"model_score": label_name, "endpoint": tag, "n": len(sub), "events": int(sub[ev].sum()),
                    "logrank_p_high_vs_low": lr.p_value, "cox_HR_per_SD": hr,
                    "cox_CI_low": ci[0], "cox_CI_high": ci[1], "cox_p": float(cph.summary.loc["score_per_SD", "p"])})
        fig, ax = plt.subplots(figsize=(5, 4))
        for flag, nm in [(True, "high score"), (False, "low score")]:
            km = KaplanMeierFitter().fit(sub.loc[high == flag, "months"], sub.loc[high == flag, ev], label=nm)
            km.plot_survival_function(ax=ax, ci_show=False)
        ax.set_title(f"METABRIC {tag}\nlog-rank p = {lr.p_value:.3g}")
        ax.set_xlabel("Months")
        ax.set_ylabel("Survival probability")
        fig.tight_layout()
        fig.savefig(OUT / f"km_{tag.replace(' ', '_')}.png", dpi=200)
        plt.close(fig)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True)
    tcga, y_tc = load_tcga()
    mb, y_mb, mb_clin = load_metabric()
    print(f"TCGA-BRCA: {len(y_tc)} samples (TNBC {int(y_tc.sum())}); METABRIC: {len(y_mb)} samples (TNBC {int(y_mb.sum())})")

    common = tcga.index.intersection(mb.index)
    missing = [g for g in FOUR_GENES if g not in common]
    if missing:
        raise SystemExit(f"Genes missing from one cohort: {missing}")
    print(f"Genes shared by both cohorts: {len(common)}\n")

    tcga, mb = tcga.loc[common], mb.loc[common]
    tcga = tcga.dropna(how="any")
    mb = mb.dropna(how="any")
    common = tcga.index.intersection(mb.index)
    tcga, mb = tcga.loc[common], mb.loc[common]

    tc_z, mb_z = zscore_rows(tcga), zscore_rows(mb)   # standardise each gene within its own cohort

    pool = [g for g in common if g not in RECEPTOR_GENES]
    var = tcga.loc[pool].var(axis=1)
    wide = list(var.sort_values(ascending=False).index[:TOP_K])

    rec = tc_z.loc[[g for g in RECEPTOR_GENES if g in tc_z.index]]
    corr = pd.DataFrame({r: tc_z.loc[pool].apply(lambda row: np.corrcoef(row.to_numpy(), rec.loc[r].to_numpy())[0, 1], axis=1)
                         for r in rec.index})
    max_corr = corr.abs().max(axis=1)
    pool_indep = [g for g in pool if max_corr[g] <= CORR_CUTOFF]
    indep = list(var.loc[pool_indep].sort_values(ascending=False).index[:TOP_K])
    print(f"Genes dropped as receptor-correlated (|r| > {CORR_CUTOFF} with ESR1, PGR or ERBB2): {len(pool) - len(pool_indep)}\n")

    rows, curves = [], {}
    evaluate("4 ECM genes", FOUR_GENES, tc_z, y_tc, mb_z, y_mb, rows, curves)
    m_wide = evaluate(f"Top {TOP_K} variable genes", wide, tc_z, y_tc, mb_z, y_mb, rows, curves)
    m_ind = evaluate(f"Top {TOP_K}, receptor-independent", indep, tc_z, y_tc, mb_z, y_mb, rows, curves)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "external_validation.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.4, 5))
    for (fs, mn), p in curves.items():
        if mn == "Logistic regression":
            fpr, tpr, _ = roc_curve(y_mb, p)
            ax.plot(fpr, tpr, label=fs)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Trained on TCGA, tested on METABRIC")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "external_roc.png", dpi=200)
    plt.close(fig)

    coef = pd.DataFrame({"gene": wide, "coefficient": m_wide["Logistic regression"].coef_[0],
                         "max_abs_corr_with_receptor_genes": max_corr.loc[wide].to_numpy()})
    coef = coef.reindex(coef["coefficient"].abs().sort_values(ascending=False).index)
    coef.head(50).to_csv(OUT / "top_genes.csv", index=False)
    print("\nTop 10 genes by |coefficient| (wide panel):")
    print(coef.head(10).round(3).to_string(index=False))

    score = pd.Series(m_ind["Logistic regression"].predict_proba(mb_z.loc[indep].T.to_numpy())[:, 1], index=mb_z.columns)
    surv = survival(mb_clin, score, "receptor-independent logistic regression")
    surv.to_csv(OUT / "survival_results.csv", index=False)
    print("\nSurvival in METABRIC (model score):")
    print(surv.round(4).to_string(index=False))
    print(f"\nSaved results to {OUT}/")


if __name__ == "__main__":
    main()
