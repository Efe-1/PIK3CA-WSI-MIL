"""Request #2: out-of-fold (OOF) version of the breast phenotype-only ceiling (T5).

    .venv\\Scripts\\python.exe scripts/analysis/breast_ceiling_oof.py

T5 gave each patient the PIK3CA rate of its own stratum computed on ALL patients (in-sample, optimistic).
Here the same information is learned only from training folds, as in the pan-cancer analysis:
  model  : L2 logistic regression (C=0.3), one-hot phenotype variables + the full stratum cell
  folds  : (a) random stratified 3-fold x 5 repeats (pan-cancer method), (b) hospital-grouped 10-fold
           (the same folds as the MIL models, runs/tcga/sitecv10)
Same 943 patients as T5. Output: reports/breast_ceiling_oof.csv (+ printed summary).
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from clinical_fusion import clinical_table  # noqa: E402
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc  # noqa: E402

warnings.filterwarnings("ignore")


def load_cohort():
    """943 patients of the H-optimus MIL run: target, site-grouped fold, MIL score, PAM50, histology, ER."""
    clin = clinical_table(ROOT / "data" / "tcga_brca")
    P = pd.DataFrame(json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json")
                                .read_text(encoding="utf-8"))
                     ).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
    o = pd.read_csv(run / "oof_predictions.csv").groupby("patient_id").agg(
        t=("target", "first"), p=("probability", "mean"), fold=("fold", "first"), site=("site", "first"))
    F = np.load(ROOT / "data/tcga_brca/meanpool_hoptimus.npz")
    o = o.loc[[i for i in o.index if i in F.files]]
    o["pam50"] = P["SUBTYPE"].str.replace("BRCA_", "").reindex(o.index).fillna("NA")
    o["histology"] = clin.histology.reindex(o.index).fillna("NA")
    o["er"] = clin.ER.reindex(o.index).fillna("NA")
    return o, clin, P


def design(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """one-hot main effects + one-hot of the full cell (e.g. LumA|lobular|Positive)"""
    parts = [pd.get_dummies(df[c], prefix=c, dtype=float) for c in cols]
    if len(cols) > 1:
        parts.append(pd.get_dummies(df[cols].agg("|".join, axis=1), prefix="cell", dtype=float))
    return pd.concat(parts, axis=1).values


def fit_predict(X, y, tr, te):
    return LogisticRegression(C=0.3, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]


def oof_random(X, y, repeats=5, k=3):
    """returns the mean AUC over repeats and the score vector averaged over repeats"""
    aucs, avg = [], np.zeros(len(y))
    for r in range(repeats):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=r).split(X, y):
            s[te] = fit_predict(X, y, tr, te)
        aucs.append(roc_auc_score(y, s)); avg += s / repeats
    return float(np.mean(aucs)), avg


def oof_grouped(X, y, folds):
    s = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        s[te] = fit_predict(X, y, ~te, te)
    return s


def main():
    o, _, _ = load_cohort()
    y = o.t.values.astype(int)
    print(f"n={len(y)}  PIK3CA MUT={y.sum()}  (same patients as T5)")
    sets = {"PAM50": ["pam50"], "PAM50 x histology": ["pam50", "histology"],
            "PAM50 x histology x ER": ["pam50", "histology", "er"]}
    rows = []
    for name, cols in sets.items():
        X = design(o, cols)
        cell = o[cols].agg("|".join, axis=1).values
        insample = roc_auc_score(y, pd.Series(y).groupby(cell).transform("mean").values)
        a_rnd, s_rnd = oof_random(X, y)
        s_grp = oof_grouped(X, y, o.fold.values)
        a_grp = roc_auc_score(y, s_grp)
        lo_r, hi_r = bootstrap_auc_ci(y, s_rnd)
        lo_g, hi_g = bootstrap_auc_ci(y, s_grp)
        d = paired_delta_auc(y, o.p.values, s_grp)
        rows.append({"phenotype": name, "n": len(y), "n_mut": int(y.sum()), "in_sample_T5": insample,
                     "oof_random_3x5": a_rnd, "oof_random_lo": lo_r, "oof_random_hi": hi_r,
                     "oof_site10": a_grp, "oof_site10_lo": lo_g, "oof_site10_hi": hi_g,
                     "mil_minus_site10_ceiling": d["delta"] if "delta" in d else roc_auc_score(y, o.p.values) - a_grp,
                     "delta_lo": d.get("ci95", [np.nan, np.nan])[0], "delta_hi": d.get("ci95", [np.nan, np.nan])[1],
                     "delta_p": d.get("p", np.nan)})
        print(f"  {name:24s} in-sample {insample:.3f} | OOF random 3x5 {a_rnd:.3f} ({lo_r:.3f}-{hi_r:.3f}) | "
              f"OOF site-grouped 10 {a_grp:.3f} ({lo_g:.3f}-{hi_g:.3f}) | MIL - ceiling: {d}")
    print(f"  reference: H-optimus MIL (same patients) AUC {roc_auc_score(y, o.p.values):.3f}")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "breast_ceiling_oof.csv", index=False)


if __name__ == "__main__":
    main()
