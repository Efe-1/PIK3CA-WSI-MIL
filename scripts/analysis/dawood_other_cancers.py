"""Request #9 (optional part): Dawood et al. (HistBiases) predictions for colon, endometrium and lung adenocarcinoma.

    .venv\\Scripts\\python.exe scripts/analysis/dawood_other_cancers.py

Same logic as the breast analysis (dawood_independent_test.py, items 1-5), per cancer x model x mutation target:
  labels   : THEIR labels (columns <gene> in their files); patients = their patients that are in the
             PanCancer Atlas phenotype table of that cancer
  1. their AUC (bootstrap 95% CI)
  2. phenotype-only ceiling, v4 variables (ext_plus = no TMB; with_tmb), L2 logistic regression C=0.3,
     their folds (<gene>_fold_idx) and hospital-grouped StratifiedGroupKFold(3)x5 (v4)
  3. pooled within-group AUC of their score; groups:
       colon (CRC = COAD+READ): molecular subtype x MSI status
       UCEC                   : molecular subtype x histological type
       LUAD                   : histological subtype x TMB tertile
  4. what their score separates: MSI-H (CRC, UCEC), TMB high (all)
  5. increment: phenotype (ext_plus) + their score vs phenotype only, their folds, paired bootstrap; also with TMB
Rule fixed in request #9: within-group <= 0.58 and increment upper CI < 0.05 -> "same picture".
Targets with < 20 mutants among the matched patients are skipped; circular pairs (v4 rules) are flagged.
Output: reports/dawood/dawood_other_cancers.csv
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import pancancer_ceiling_v2 as v2  # noqa: E402
from dawood_independent_test import stratified_auc  # noqa: E402
from pancancer_ceiling_v4 import CIRCULAR, ceiling  # noqa: E402
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc  # noqa: E402

warnings.filterwarnings("ignore")
SRC = ROOT / "data" / "external" / "dawood_histbiases"
OUT = ROOT / "reports" / "dawood"
MODELS = ["CTransPath_CLAM", "CTransPath_SGraph", "SHUFFLE_CLAM", "SHUFFLE_SGraph"]
CANCERS = {"colon": "CRC", "ucec": "UCEC", "luad": "LUAD"}
PHENO_TARGETS = {"MSI", "HM", "CIMP", "CINGS"}
v2.STUDY["CRC"] = "coadread"


def strata_for(code, ph):
    if code == "CRC":
        return (ph["subtype"] + "|" + ph["msi"]).values
    if code == "UCEC":
        return (ph["subtype"] + "|" + ph["histology0"]).values
    hist = [c for c in ph.columns if c.startswith("histology")]
    return (ph[hist[-1]] + "|" + ph["tmb"]).values


def oof_lr(X, y, folds):
    s = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        s[te] = LogisticRegression(C=0.3, max_iter=3000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return s


def safe_within(y, s, g):
    """pooled within-group AUC; NaN if no group holds both a mutant and a wild type"""
    try:
        return stratified_auc(y, s, g)
    except ZeroDivisionError:
        return np.nan


def strat_ci(y, s, g, n=1000, seed=0):
    """bootstrap CI; resamples without any mixed group are skipped"""
    rng = np.random.default_rng(seed)
    vals = [safe_within(y[i], s[i], g[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def main():
    rows = []
    for cname, code in CANCERS.items():
        ph, sets = v2.phenotypes(code)
        for mname in MODELS:
            d = pd.read_csv(SRC / f"tcga_{cname}_{mname}.csv").set_index("Patient ID")
            d = d[~d.index.duplicated()]
            common = [i for i in d.index if i in ph.index]
            P = ph.loc[common]
            site = np.array([p[5:7] for p in common])
            X_np = v2.design(P, sets["ext_plus"])
            X_tmb = v2.design(P, sets["with_tmb"])
            strata = strata_for(code, P)
            genes = [c for c in d.columns if f"P_{c}" in d.columns and c not in PHENO_TARGETS]
            for g in genes:
                ok = d[g].reindex(common).notna().values & d[f"P_{g}"].reindex(common).notna().values
                y = d[g].reindex(common).values[ok].astype(int)
                if y.sum() < 20 or (len(y) - y.sum()) < 20:
                    continue
                s = d[f"P_{g}"].reindex(common).values[ok]
                folds = d[f"{g}_fold_idx"].reindex(common).values[ok]
                Xn, Xt, st, si = X_np[ok], X_tmb[ok], strata[ok], site[ok]
                r = {"cancer": code, "model": mname, "gene": g, "n": len(y), "n_mut": int(y.sum()),
                     "circular": (code, g) in CIRCULAR or (("COAD", g) in CIRCULAR and code == "CRC"),
                     "auc": roc_auc_score(y, s)}
                r["auc_lo"], r["auc_hi"] = bootstrap_auc_ci(y, s, n=1000)
                ceil_n, ceil_t = oof_lr(Xn, y, folds), oof_lr(Xt, y, folds)
                r["ceiling_no_tmb"], r["ceiling_tmb"] = roc_auc_score(y, ceil_n), roc_auc_score(y, ceil_t)
                r["ceiling_no_tmb_site"] = ceiling(Xn, y, si)
                r["ceiling_tmb_site"] = ceiling(Xt, y, si)
                r["within"] = safe_within(y, s, st)
                r["within_lo"], r["within_hi"] = strat_ci(y, s, st)
                logit = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))[:, None]
                for tag, X, base in (("no_tmb", Xn, ceil_n), ("tmb", Xt, ceil_t)):
                    dd = paired_delta_auc(y, oof_lr(np.hstack([X, logit]), y, folds), base, n=1000)
                    r[f"inc_{tag}"], (r[f"inc_{tag}_lo"], r[f"inc_{tag}_hi"]), r[f"inc_{tag}_p"] = dd["delta"], dd["ci95"], dd["p"]
                tmb = P["tmb"].values[ok]
                k = tmb != "NA"
                r["score_sep_TMB_high"] = roc_auc_score((tmb[k] == "hi").astype(int), s[k]) if k.any() else np.nan
                if "msi" in P:
                    msi = P["msi"].values[ok]
                    k = np.isin(msi, ["MSI-H", "MSS"])
                    r["score_sep_MSI_H"] = roc_auc_score((msi[k] == "MSI-H").astype(int), s[k]) if (msi[k] == "MSI-H").sum() >= 5 else np.nan
                r["rule_same_picture"] = bool(r["within"] <= 0.58 and r["inc_no_tmb_hi"] < 0.05)
                rows.append(r)
                print(f"{code:5s} {mname:18s} {g:8s} n={len(y):3d} mut={y.sum():3d}  AUC {r['auc']:.3f}  ceil {r['ceiling_no_tmb']:.3f}/{r['ceiling_tmb']:.3f}  "
                      f"within {r['within']:.3f}  inc {r['inc_no_tmb']:+.3f} ({r['inc_no_tmb_lo']:+.3f},{r['inc_no_tmb_hi']:+.3f})  rule {'met' if r['rule_same_picture'] else 'NOT'}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "dawood_other_cancers.csv", index=False)


if __name__ == "__main__":
    main()
