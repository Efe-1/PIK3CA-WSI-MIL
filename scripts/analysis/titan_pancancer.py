"""Request #6: our own pan-cancer test with TITAN slide embeddings (fast round).

    .venv\\Scripts\\python.exe scripts/analysis/titan_pancancer.py [--only BRCA:PIK3CA] [--jobs 8]

Input : data/external/titan/TCGA_TITAN_features.pkl (MahmoodLab/TITAN, 11,658 TCGA DX slides x 768).
        Patient embedding = mean of the patient's tumour DX slide embeddings (sample type 11 = normal excluded).
        Targets / phenotypes / circular rules: identical to v4 (pancancer_ceiling_v4.py): Arslan gene x cancer pairs,
        non-silent coding mutation (PanCancer Atlas), >= 20 mutants in the TITAN cohort; main layer >= 50.
Folds : for every pair the SAME hospital-grouped StratifiedGroupKFold(5) x 3 repeats (group = tissue-source site)
        are used for all models below.
  1. image      : StandardScaler + L2 logistic regression on the TITAN embedding, C fixed at 0.1 (no inner tuning).
                  AUC = mean over repeats; 95% CI = bootstrap of the repeat-averaged OOF score.
  2. ceiling    : v4 phenotype one-hot (L2 LR, C=0.3) at the four v4 levels; main = ext_plus (no TMB) and with_tmb.
  3. increment  : phenotype (ext_plus) + OOF image score vs phenotype alone, same folds; paired bootstrap dAUC.
  4. proxy      : for each phenotype variable class with >= 20 patients (one-vs-rest), a TITAN model (same model,
                  hospital-grouped 5-fold) predicts the class; its OOF score is scored on the mutation
                  (AUC oriented, max(AUC, 1-AUC)); best proxy reported.
  5. within     : pooled AUC of the image score inside phenotype groups (subtype x first histology column;
                  falls back to whichever exists).
Pre-stated classification (written before results; do not change):
  "phenotype explains"   : image - ceiling(no TMB) <= 0.02 AND increment upper CI < 0.03
  "beyond phenotype"     : increment lower CI > 0.02
  otherwise              : "indeterminate"
Output: reports/titan/titan_pancancer.csv, titan_pancancer_summary.csv
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pancancer_ceiling_v2 as v2
from pancancer_ceiling_v4 import CIRCULAR, HYPERMUT, hm_tumours

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc  # noqa: E402

OUT = ROOT / "reports" / "titan"
C_IMG, C_PH, K, REPEATS = 0.1, 0.3, 5, 3
SKIP_MUT = ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA")
LEVELS = ("morph", "ext", "ext_plus", "with_tmb")


def titan_patients() -> pd.DataFrame:
    d = pickle.load(open(ROOT / "data/external/titan/TCGA_TITAN_features.pkl", "rb"))
    names = pd.Series(d["filenames"])
    keep = (names.str[13:15] != "11").values
    E = pd.DataFrame(d["embeddings"][keep], index=names[keep].str[:12].values)
    return E.groupby(level=0).mean()


def img_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_IMG, max_iter=3000))


def n_folds(site):
    """5 folds, or fewer when the cancer has fewer than 5 tissue-source sites (recorded as k_folds)"""
    return min(K, len(set(site)))


def folds_for(y, site):
    return [list(StratifiedGroupKFold(n_folds(site), shuffle=True, random_state=r).split(np.zeros(len(y)), y, site))
            for r in range(REPEATS)]


def oof(make, X, y, split):
    s = np.zeros(len(y))
    for tr, te in split:
        s[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s


def ph_model():
    return LogisticRegression(C=C_PH, max_iter=3000)


def stratified_auc(y, s, g):
    num = den = 0.0
    for v in np.unique(g):
        k = g == v
        pos, neg = s[k][y[k] == 1], s[k][y[k] == 0]
        if len(pos) and len(neg):
            num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
            den += len(pos) * len(neg)
    return num / den if den else np.nan


def proxies(ph, sets, Xi, site):
    """OOF TITAN score for each phenotype class (one-vs-rest), computed once per cancer."""
    out = {}
    for var in sets["ext_plus"]:
        for cls, n in ph[var].value_counts().items():
            if cls == "NA" or n < v2.MIN_POS or len(ph) - n < v2.MIN_POS:
                continue
            t = (ph[var] == cls).astype(int).values
            split = list(StratifiedGroupKFold(n_folds(site), shuffle=True, random_state=0).split(Xi, t, site))
            out[f"{var}={cls}"] = oof(img_model, Xi, t, split)
    return out


def one_pair(code, gene, y, Xi, X, site, strata, prox, meta):
    t0 = time.time()
    splits = folds_for(y, site)
    img = [oof(img_model, Xi, y, sp) for sp in splits]
    s_img = np.mean(img, axis=0)
    row = {**meta, "n": len(y), "pos": int(y.sum()), "k_folds": n_folds(site),
           "auc": float(np.mean([roc_auc_score(y, s) for s in img]))}
    row["auc_lo"], row["auc_hi"] = bootstrap_auc_ci(y, s_img)
    ph_oof = {}
    for lv in LEVELS:
        if X[lv] is None:
            row["ceil_" + lv] = np.nan; continue
        o = [oof(ph_model, X[lv], y, sp) for sp in splits]
        ph_oof[lv] = np.mean(o, axis=0)
        row["ceil_" + lv] = float(np.mean([roc_auc_score(y, s) for s in o]))
    base = "ext_plus" if X["ext_plus"] is not None else None
    if base:
        comb = [oof(ph_model, np.column_stack([X[base], (img[r] - 0.5) * 4]), y, sp) for r, sp in enumerate(splits)]
        d = paired_delta_auc(y, np.mean(comb, axis=0), ph_oof[base], n=1000)
        row["inc"], (row["inc_lo"], row["inc_hi"]) = d["delta"], d["ci95"]
    else:
        row["inc"] = row["inc_lo"] = row["inc_hi"] = np.nan
    best, bname = np.nan, ""
    for name, s in prox.items():
        a = roc_auc_score(y, s); a = max(a, 1 - a)
        if not (a <= best):
            best, bname = a, name
    row["proxy_best_auc"], row["proxy_best"] = best, bname
    row["within"] = stratified_auc(y, s_img, strata) if strata is not None else np.nan
    row["seconds"] = round(time.time() - t0, 1)
    return row


def classify(r):
    if np.isnan(r.inc_hi) or np.isnan(r.ceil_ext_plus):
        return "not computable"
    if r.auc - r.ceil_ext_plus <= 0.02 and r.inc_hi < 0.03:
        return "phenotype explains"
    if r.inc_lo > 0.02:
        return "beyond phenotype"
    return "indeterminate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="CANCER:GENE for a single pair (timing / sanity check)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--pheno", default="v4", choices=["v4", "v5"],
                    help="v5 = v4 + smoking + TCGA expression subtypes (request #5, pancancer_phenotypes_v5.py)")
    ap.add_argument("--cancers", default="", help="comma list, e.g. LUAD,LUSC (default all)")
    ap.add_argument("--add", default="", help="extra CANCER:GENE pairs not in the Arslan list, e.g. LUAD:KEAP1")
    a = ap.parse_args()
    phen = v2.phenotypes if a.pheno == "v4" else __import__("pancancer_phenotypes_v5").phenotypes
    OUT.mkdir(parents=True, exist_ok=True)
    E = titan_patients()
    ar = pd.read_csv(v2.DATA / "arslan_genes.csv")
    entrez = json.loads((v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}
    if a.add:
        add = pd.DataFrame([dict(zip(("cancer", "gene"), x.split(":"))) for x in a.add.split(",")])
        add = add[~add.set_index(["cancer", "gene"]).index.isin(ar.set_index(["cancer", "gene"]).index)]
        ar = pd.concat([ar, add.assign(auc=np.nan, p_adj=np.nan)], ignore_index=True)
    if a.cancers:
        ar = ar[ar.cancer.isin(a.cancers.split(","))]
    if a.only:
        c, g = a.only.split(":"); ar = ar[(ar.cancer == c) & (ar.gene == g)]
    rows = []
    for code, sub in ar.groupby("cancer"):
        t0 = time.time()
        pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        if not (v2.DATA / pc / "mutations.json").exists():
            continue
        ph, sets = phen(code)
        seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        hm = hm_tumours(code, ph)
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        sub_cols = ("subtype", "expr_subtype") if a.pheno == "v5" else ("subtype",)
        sv = [c for c in sub_cols if c in ph and ph[c][ph[c] != "NA"].nunique() >= 2][:1]
        sv += [c for c in ("histology0",) if c in ph and ph[c][ph[c] != "NA"].nunique() >= 2]
        strata = ph[sv].astype(str).agg("|".join, axis=1).values if sv else None
        mutated = {}
        for f in (v2.DATA / pc / "mutations.json", v2.DATA / "kather_extra" / f"{pc}_mutations.json",
                  v2.DATA / "chief_extra" / f"{pc}_mutations.json"):
            if not f.exists():
                continue
            for m in json.loads(f.read_text()):
                if m["mutationType"] not in SKIP_MUT:
                    mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        jobs = []
        for _, r in sub.iterrows():
            e = entrez.get(r.gene)
            if e is None or (code, r.gene) in CIRCULAR:
                continue
            y = ph.index.isin(mutated.get(e, set())).astype(int)
            if y.sum() < v2.MIN_POS or len(y) - y.sum() < v2.MIN_POS:
                continue
            meta = {"cancer": code, "gene": r.gene, "auc_arslan": r.auc, "p_adj_arslan": r.p_adj,
                    "hypermutator_cancer": code in HYPERMUT,
                    "hm_associated": bool(code in HYPERMUT and hm[y == 1].mean() > 0.5),
                    "strata_vars": "x".join(sv), "vars_ext_plus": "+".join(sets["ext_plus"])}
            jobs.append((r.gene, y, meta))
        if not jobs:
            continue
        prox = proxies(ph, sets, Xi, site)
        res = Parallel(n_jobs=a.jobs)(delayed(one_pair)(code, g, y, Xi, X, site, strata, prox, m) for g, y, m in jobs)
        rows += res
        print(f"{code:5s} n={len(ph):4d} pairs={len(jobs):3d} proxies={len(prox):2d}  {time.time() - t0:6.0f} s", flush=True)
    t = pd.DataFrame(rows)
    t["significant"] = t.auc_lo > 0.5
    t["gap_no_tmb"] = t.auc - t.ceil_ext_plus
    t["gap_tmb"] = t.auc - t.ceil_with_tmb
    t["class"] = t.apply(classify, axis=1)
    name = "titan_pancancer" + ("" if a.pheno == "v4" else "_v5") + ("_" + a.only.replace(":", "_") if a.only else "")
    t.to_csv(OUT / f"{name}.csv", index=False)
    if a.only:
        print(t.T.to_string()); return
    recs = []
    for lname, q in {"all pairs": t, "image significant (AUC lower CI > 0.5)": t[t.significant],
                     "significant, non-hypermutator": t[t.significant & ~t.hypermutator_cancer]}.items():
        for mn in (20, 50):
            qq = q[q.pos >= mn]
            cl = qq["class"].value_counts(normalize=True)
            recs.append({"layer": lname, "min_mutants": mn, "pairs": len(qq), "median_image": qq.auc.median(),
                         "median_ceiling_no_tmb": qq.ceil_ext_plus.median(), "median_increment": qq.inc.median(),
                         "phenotype_explains": cl.get("phenotype explains", 0), "beyond_phenotype": cl.get("beyond phenotype", 0),
                         "indeterminate": cl.get("indeterminate", 0),
                         "did_not_pass_no_tmb": (qq.gap_no_tmb <= 0.02).mean(), "did_not_pass_tmb": (qq.gap_tmb <= 0.02).mean()})
    S = pd.DataFrame(recs)
    S.to_csv(OUT / f"{name}_summary.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
