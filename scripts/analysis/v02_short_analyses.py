"""CODE_MESAJI_v02 task 1 (a-d): short analyses from cached OOF / pair tables, no retraining.

a  Breast PIK3CA morphology-only ceiling (no PAM50): histology, histology + AJCC stage (TCGA-BRCA has no grade
   field). Same 943 patients and hospital-grouped 10 folds as the MIL; L2 LR C=0.3 (ceiling); image - ceiling
   and increment with SINGLE-SEED MIL scores (mean of 3 seeds; increment = cv_logit(phenotype + score) -
   cv_logit(phenotype), C=0.5, as in what_model_learns_seeds.py). Patient bootstrap 2,000.
b  Benjamini-Hochberg version of "image significant" for the 866 TITAN pairs (linear and MLP). The pair tables
   store bootstrap CIs, not p-values: p is the one-sided normal approximation z = (AUC-0.5)/SE,
   SE = (hi-lo)/(2*1.96). Classes unchanged (same rule), only the significant set changes.
c  Threshold sensitivity: rule (gap <= a and inc_hi < b -> explains; inc_lo > a -> beyond) with
   (a,b) = (0.01,0.02), (0.02,0.03) [pre-specified], (0.03,0.04), (0.05,0.06).
d  Mutant-count bins (<50, 50-100, >100) per class among image-significant pairs.
Outputs: reports/v02/*.csv -> paper/01_bulgular/v02_ek_analizler*.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from clinical_fusion import clinical_table  # noqa: E402
from what_model_learns_helpers import cv_logit, onehot  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "v02"
OUT.mkdir(parents=True, exist_ok=True)
NB = 2000
rng = np.random.default_rng(0)


# ---------------- a ----------------
def part_a():
    clin = clinical_table(ROOT / "data" / "tcga_brca")
    P = pd.DataFrame(json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json")
                                .read_text(encoding="utf-8"))
                     ).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
    O = pd.read_csv(run / "oof_predictions.csv")
    F = np.load(ROOT / "data/tcga_brca/meanpool_hoptimus.npz")
    prob = O.pivot_table(index="patient_id", columns="seed", values="probability")
    prob = prob.loc[[i for i in prob.index if i in F.files]]
    meta = O.groupby("patient_id").agg(t=("target", "first"), fold=("fold", "first")).reindex(prob.index)
    y, folds = meta.t.values.astype(int), meta.fold.values
    sc = {s: np.log(prob[s] / (1 - prob[s])).values for s in prob.columns}
    hist = clin.histology.reindex(prob.index).fillna("NA")
    st = P["AJCC_PATHOLOGIC_TUMOR_STAGE"].reindex(prob.index).fillna("")
    stage = st.str.extract(r"STAGE (IV|III|II|I)")[0].fillna("X")
    pam = P["SUBTYPE"].str.replace("BRCA_", "").reindex(prob.index).fillna("NA")
    sets = {"histology": [hist], "histology + stage": [hist, stage], "PAM50 x histology (reference)": [pam, hist]}
    idx = np.arange(len(y))
    rows = []
    for name, cols in sets.items():
        X = np.hstack([onehot(c, sorted(c.unique())) for c in cols])
        if len(cols) > 1:  # full stratum cell, as in breast_ceiling_oof.py
            cell = pd.Series(["|".join(v) for v in zip(*[c.values for c in cols])])
            X = np.hstack([X, onehot(cell, sorted(cell.unique()))])
        ceil = np.zeros(len(y))
        for f in np.unique(folds):
            te = folds == f
            ceil[te] = LogisticRegression(C=0.3, max_iter=3000).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
        base = cv_logit(X, y, folds)
        comb = {s: cv_logit(np.hstack([X, sc[s][:, None]]), y, folds) for s in sc}
        img = np.mean([roc_auc_score(y, sc[s]) for s in sc])
        a_c = roc_auc_score(y, ceil)
        inc = np.mean([roc_auc_score(y, comb[s]) for s in sc]) - roc_auc_score(y, base)
        bc, bg, bi = [], [], []
        for _ in range(NB):
            b = rng.choice(idx, len(idx))
            if y[b].min() == y[b].max():
                continue
            ac = roc_auc_score(y[b], ceil[b])
            bc.append(ac)
            bg.append(np.mean([roc_auc_score(y[b], sc[s][b]) for s in sc]) - ac)
            bi.append(np.mean([roc_auc_score(y[b], comb[s][b]) for s in sc]) - roc_auc_score(y[b], base[b]))
        q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))  # noqa: E731
        rows.append({"phenotype": name, "n": len(y), "n_mut": int(y.sum()), "image_auc_single_seed": img,
                     "ceiling": a_c, "ceiling_lo": q(bc)[0], "ceiling_hi": q(bc)[1],
                     "image_minus_ceiling": img - a_c, "gap_lo": q(bg)[0], "gap_hi": q(bg)[1],
                     "increment": inc, "inc_lo": q(bi)[0], "inc_hi": q(bi)[1]})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "a_breast_morphology_ceiling.csv", index=False)
    return T


# ---------------- b-d ----------------
def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out


def classify(r, a=0.02, b=0.03):
    if np.isnan(r.inc_hi) or np.isnan(r.ceil_ext_plus):
        return "not computable"
    if r.auc - r.ceil_ext_plus <= a and r.inc_hi < b:
        return "phenotype explains"
    if r.inc_lo > a:
        return "beyond phenotype"
    return "indeterminate"


def shares(t, label, sig, extra):
    rows = []
    for stratum, m in {"all": np.ones(len(t), bool), "hypermutator": t.hypermutator_cancer.values,
                       "non-hypermutator": ~t.hypermutator_cancer.values}.items():
        s = t[sig & m]
        n = len(s)
        vc = s["cls"].value_counts()
        rows.append({**extra, "model": label, "stratum": stratum, "n_significant": n,
                     **{f"pct_{k.replace(' ', '_')}": 100 * vc.get(k, 0) / n if n else np.nan
                        for k in ["phenotype explains", "indeterminate", "beyond phenotype"]},
                     **{f"n_{k.replace(' ', '_')}": int(vc.get(k, 0))
                        for k in ["phenotype explains", "indeterminate", "beyond phenotype"]}})
    return rows


def part_bcd():
    tabs = {"linear": pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv"),
            "MLP": pd.read_csv(ROOT / "reports/titan_mlp/titan_pancancer_v5.csv")}
    rb, rc, rd = [], [], []
    for lab, t in tabs.items():
        t = t.copy()
        t["hypermutator_cancer"] = t.hypermutator_cancer.astype(bool)
        se = (t.auc_hi - t.auc_lo) / (2 * 1.96)
        t["p_norm"] = np.nan_to_num(norm.sf(((t.auc - 0.5) / se.replace(0, np.nan)).values), nan=1.0)
        t["q_bh"] = bh(t.p_norm)
        t["cls"] = t.apply(classify, axis=1)
        sig_ci = t.significant.astype(bool).values
        sig_bh = (t.q_bh < 0.05).values
        rb += shares(t, lab, sig_ci, {"definition": "CI lower > 0.5 (original)"})
        rb += shares(t, lab, sig_bh, {"definition": "BH q < 0.05"})
        for a, b in [(0.01, 0.02), (0.02, 0.03), (0.03, 0.04), (0.05, 0.06)]:
            t["cls"] = t.apply(classify, axis=1, a=a, b=b)
            rc += shares(t, lab, sig_ci, {"thresholds": f"{a:.2f}/{b:.2f}"})
        t["cls"] = t.apply(classify, axis=1)
        s = t[sig_ci].copy()
        s["mut_bin"] = pd.cut(s.pos, [0, 49, 100, np.inf], labels=["<50", "50-100", ">100"])
        for (st, c), g in s.groupby([s.hypermutator_cancer.map({True: "hypermutator", False: "non-hypermutator"}),
                                     "cls"]):
            rd.append({"model": lab, "stratum": st, "class": c, "n_pairs": len(g),
                       **{k: int((g.mut_bin == k).sum()) for k in ["<50", "50-100", ">100"]}})
        for c, g in s.groupby("cls"):
            rd.append({"model": lab, "stratum": "all", "class": c, "n_pairs": len(g),
                       **{k: int((g.mut_bin == k).sum()) for k in ["<50", "50-100", ">100"]}})
    B, C, D = pd.DataFrame(rb), pd.DataFrame(rc), pd.DataFrame(rd)
    B.to_csv(OUT / "b_fdr.csv", index=False)
    C.to_csv(OUT / "c_thresholds.csv", index=False)
    D.to_csv(OUT / "d_power.csv", index=False)
    return B, C, D


if __name__ == "__main__":
    A = pd.read_csv(OUT / "a_breast_morphology_ceiling.csv") if (OUT / "a_breast_morphology_ceiling.csv").exists() and "--skip-a" in sys.argv else part_a()
    B, C, D = part_bcd()
    pd.set_option("display.width", 200)
    print(A.round(3).to_string(index=False))
    print(B[B.stratum != "x"].round(1).to_string(index=False))
    print(C.round(1).to_string(index=False))
    print(D.to_string(index=False))
