"""Request #9: the same phenotype tests on another group's model (Dawood et al., HistBiases).

    .venv\\Scripts\\python.exe scripts/analysis/dawood_independent_test.py

Input: data/external/dawood_histbiases/tcga_brca_{CTransPath,SHUFFLE}_{CLAM,SGraph}.csv
       (github.com/engrodawood/HistBiases, output/Predictions/; per target: label, P_<target>, <target>_fold_idx).
For each of the 4 models, on patients shared with our 943-patient cohort (our PIK3CA labels):
  1. their PIK3CA AUC
  2. phenotype-only ceiling on the same patients (PAM50, histology, ER; OOF L2 logistic regression) with their
     folds (random 4-fold) and with our hospital-grouped 10 folds
  3. within-group AUC of their PIK3CA score: LumA, LumA x ductal, pooled within PAM50 x histology
  4. what their PIK3CA score separates: LumA vs rest, ER+ vs ER-, lobular vs ductal
  5. incremental value: phenotype + their score vs phenotype only (paired bootstrap delta AUC), their folds
  6. Spearman correlation with our H-optimus MIL score
Pre-stated reading (request #9): within-group <= 0.58 and upper CI of the increment < 0.05 -> "same picture in an
independent model".
Output: reports/dawood/dawood_independent_test.csv, dawood_independent_test.md
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from breast_ceiling_oof import design, load_cohort  # noqa: E402
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc  # noqa: E402

warnings.filterwarnings("ignore")
SRC = ROOT / "data" / "external" / "dawood_histbiases"
OUT = ROOT / "reports" / "dawood"
MODELS = ["CTransPath_CLAM", "CTransPath_SGraph", "SHUFFLE_CLAM", "SHUFFLE_SGraph"]
PHENO = ["pam50", "histology", "er"]


def stratified_auc(y, s, strata):
    """AUC counting only MUT-WT pairs of the same stratum (pooled = weighted by number of pairs)."""
    num = den = 0.0
    for g in np.unique(strata):
        k = strata == g
        pos, neg = s[k][y[k] == 1], s[k][y[k] == 0]
        if len(pos) and len(neg):
            num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
            den += len(pos) * len(neg)
    return num / den


def stratified_ci(y, s, strata, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(stratified_auc(y[i], s[i], strata[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def oof_lr(X, y, folds):
    s = np.zeros(len(y))
    for f in np.unique(folds):
        te = folds == f
        s[te] = LogisticRegression(C=0.3, max_iter=3000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return s


def ci_str(a, lo, hi):
    return f"{a:.3f} ({lo:.3f}–{hi:.3f})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    o, _, _ = load_cohort()
    rows, md = [], ["# Request #9 — Dawood et al. (HistBiases) predictions, same tests", ""]
    for mname in MODELS:
        d = pd.read_csv(SRC / f"tcga_brca_{mname}.csv").set_index("Patient ID")
        d = d[d.P_PIK3CA.notna()]
        d = d[~d.index.duplicated()]
        common = [i for i in o.index if i in d.index]
        c = o.loc[common].copy()
        c["their_p"] = d.P_PIK3CA.reindex(common).values
        c["their_label"] = d.PIK3CA.reindex(common).values
        c["their_fold"] = d.PIK3CA_fold_idx.reindex(common).values
        y = c.t.values.astype(int)
        s = c.their_p.values
        agree = float((c.their_label == c.t).mean())
        r = {"model": mname, "n_their_file": len(d), "n_common": len(c), "n_mut": int(y.sum()), "label_agreement": agree,
             "their_auc_own_labels_all": roc_auc_score(d.PIK3CA.astype(int), d.P_PIK3CA)}
        # 1
        r["auc"] = roc_auc_score(y, s); r["auc_lo"], r["auc_hi"] = bootstrap_auc_ci(y, s)
        r["our_mil_auc_same_patients"] = roc_auc_score(y, c.p.values)
        # 2
        X = design(c, PHENO)
        ceil_their = oof_lr(X, y, c.their_fold.values)
        ceil_site = oof_lr(X, y, c.fold.values)
        r["ceiling_their_folds"] = roc_auc_score(y, ceil_their)
        r["ceiling_site10"] = roc_auc_score(y, ceil_site)
        dd = paired_delta_auc(y, s, ceil_their)
        r["image_minus_ceiling"], (r["imc_lo"], r["imc_hi"]), r["imc_p"] = dd["delta"], dd["ci95"], dd["p"]
        # 3
        luma = (c.pam50 == "LumA").values
        ld = luma & (c.histology == "ductal").values
        r["auc_in_LumA"] = roc_auc_score(y[luma], s[luma]); r["LumA_lo"], r["LumA_hi"] = bootstrap_auc_ci(y[luma], s[luma])
        r["n_LumA"] = int(luma.sum())
        r["auc_in_LumA_ductal"] = roc_auc_score(y[ld], s[ld]); r["LumAd_lo"], r["LumAd_hi"] = bootstrap_auc_ci(y[ld], s[ld])
        r["n_LumA_ductal"] = int(ld.sum())
        strata = (c.pam50 + "|" + c.histology).values
        r["auc_within_pam50xhist"] = stratified_auc(y, s, strata)
        r["within_lo"], r["within_hi"] = stratified_ci(y, s, strata)
        r["our_mil_within_pam50xhist"] = stratified_auc(y, c.p.values, strata)
        # 4
        k = c.pam50 != "NA"
        r["score_sep_LumA"] = roc_auc_score((c.pam50[k] == "LumA").astype(int), s[k.values])
        k = c.er.isin(["Positive", "Negative"])
        r["score_sep_ER"] = roc_auc_score((c.er[k] == "Positive").astype(int), s[k.values])
        k = c.histology.isin(["lobular", "ductal"])
        r["score_sep_lobular"] = roc_auc_score((c.histology[k] == "lobular").astype(int), s[k.values])
        # 5
        logit = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
        both = oof_lr(np.hstack([X, logit[:, None]]), y, c.their_fold.values)
        dd = paired_delta_auc(y, both, ceil_their)
        r["pheno_plus_score"] = roc_auc_score(y, both)
        r["increment"], (r["inc_lo"], r["inc_hi"]), r["inc_p"] = dd["delta"], dd["ci95"], dd["p"]
        # 5b (#19E): the same ceiling comparison and increment on OUR hospital-grouped 10 folds (main version;
        # the random 4-fold version above stays for the supplement). Their scores are unchanged (their own OOF).
        dd = paired_delta_auc(y, s, ceil_site)
        r["image_minus_ceiling_site10"], (r["imc_site10_lo"], r["imc_site10_hi"]), r["imc_site10_p"] = dd["delta"], dd["ci95"], dd["p"]
        both_s = oof_lr(np.hstack([X, logit[:, None]]), y, c.fold.values)
        dd = paired_delta_auc(y, both_s, ceil_site)
        r["pheno_plus_score_site10"] = roc_auc_score(y, both_s)
        r["increment_site10"], (r["inc_site10_lo"], r["inc_site10_hi"]), r["inc_site10_p"] = dd["delta"], dd["ci95"], dd["p"]
        r["rule_same_picture_site10"] = bool(r["auc_within_pam50xhist"] <= 0.58 and r["inc_site10_hi"] < 0.05)
        # 6
        r["spearman_with_our_mil"] = spearmanr(s, c.p.values).correlation
        r["rule_same_picture"] = bool(r["auc_within_pam50xhist"] <= 0.58 and r["inc_hi"] < 0.05)
        rows.append(r)
        md += [f"## {mname}  (n={len(c)}, MUT={y.sum()}, label agreement {agree:.1%})", "",
               f"1. PIK3CA AUC: **{ci_str(r['auc'], r['auc_lo'], r['auc_hi'])}** (our MIL on the same patients {r['our_mil_auc_same_patients']:.3f}; "
               f"their AUC with their own labels on all {len(d)}: {r['their_auc_own_labels_all']:.3f})",
               f"2. Phenotype-only ceiling (PAM50+histology+ER): their folds {r['ceiling_their_folds']:.3f}, hospital-grouped {r['ceiling_site10']:.3f}; "
               f"image − ceiling {r['image_minus_ceiling']:+.3f} ({r['imc_lo']:+.3f} to {r['imc_hi']:+.3f}), p={r['imc_p']:.2f}",
               f"3. Within groups: LumA {ci_str(r['auc_in_LumA'], r['LumA_lo'], r['LumA_hi'])} (n={r['n_LumA']}); "
               f"LumA×ductal {ci_str(r['auc_in_LumA_ductal'], r['LumAd_lo'], r['LumAd_hi'])} (n={r['n_LumA_ductal']}); "
               f"pooled within PAM50×histology **{ci_str(r['auc_within_pam50xhist'], r['within_lo'], r['within_hi'])}** (our MIL {r['our_mil_within_pam50xhist']:.3f})",
               f"4. Their PIK3CA score separates: LumA {r['score_sep_LumA']:.3f}, ER {r['score_sep_ER']:.3f}, lobular {r['score_sep_lobular']:.3f}",
               f"5. Phenotype + their score {r['pheno_plus_score']:.3f} vs phenotype only {r['ceiling_their_folds']:.3f}: "
               f"Δ **{r['increment']:+.3f} ({r['inc_lo']:+.3f} to {r['inc_hi']:+.3f})**, p={r['inc_p']:.2f}",
               f"6. Spearman with our MIL score: {r['spearman_with_our_mil']:.3f}",
               f"→ Pre-stated rule (within ≤0.58 and increment upper CI <0.05): **{'met' if r['rule_same_picture'] else 'NOT met'}**", ""]
        print("\n".join(md[-9:]), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "dawood_independent_test.csv", index=False)
    (OUT / "dawood_independent_test.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
