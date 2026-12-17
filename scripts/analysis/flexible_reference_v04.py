"""IP2 (CODE_MESAJI_v04): flexible image-free phenotype reference. No image model is retrained.

Reference models (the phenotype ceiling), each fitted on the training patients of an outer fold only:
  a  L2 logistic regression, C = 0.3 (the published chain)
  b  elastic-net logistic regression (saga), C in {0.01, 0.1, 1, 10} x l1_ratio in {0.25, 0.5, 0.75}
  c  HistGradientBoosting, learning_rate {0.03, 0.1} x max_leaf_nodes {7, 15} x l2_regularization {0, 1}, max_iter 200
b and c: hyper-parameters chosen by AUC in 3 inner folds of the outer training fold (StratifiedGroupKFold by
hospital), refitted on the whole outer training fold. Outer folds = the published folds.
Features: categorical variables one-hot (missing = its own "NA" level, as in the published chain), plus the
one-hot of the full cell for model a (as published); numeric age (breast layer A) standardised, missing = median.
Increment: same model family on [reference variables + image score]; dAUC = AUC(combined) - AUC(reference),
patient bootstrap (paired). Breast: MIL OOF score per seed, dAUC averaged over seeds (as in what_model_learns_seeds).
TITAN: OOF TITAN linear-probe score per repeat (as in titan_pancancer.one_pair).

Parts:
  breast : 943 patients, layers A (histology, stage, age), B (A + PAM50), C (B + aneuploidy + hypoxia)
  titan  : the 440 image-significant TITAN pairs, v5 variables without TMB (ext_plus), classes with the unchanged rule
Run: python scripts/analysis/flexible_reference_v04.py breast|titan [--jobs N]
Out: reports/v04/flexref_breast.csv, flexref_titan_pairs.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import titan_pancancer as tp  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = tp.ROOT
OUT = ROOT / "reports" / "v04"
GRID_B = [dict(C=c, l1_ratio=l) for c, l in itertools.product([0.01, 0.1, 1, 10], [0.25, 0.5, 0.75])]
GRID_C = [dict(learning_rate=a, max_leaf_nodes=m, l2_regularization=l)
          for a, m, l in itertools.product([0.03, 0.1], [7, 15], [0, 1])]
NB = 1000


def make(kind, hp=None):
    if kind == "a":
        return LogisticRegression(C=0.3, max_iter=3000)
    if kind == "b":
        return make_pipeline(StandardScaler(), LogisticRegression(penalty="elasticnet", solver="saga", max_iter=5000, **hp))
    return HistGradientBoostingClassifier(max_iter=200, random_state=0, **hp)


def safe_auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def fit_pred(kind, X, y, tr, te, site):
    """fit on tr (inner hyper-parameter search for b and c), predict te"""
    if kind == "a":
        return make("a").fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], ""
    grid = GRID_B if kind == "b" else GRID_C
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X[tr], y[tr], site[tr]))
    best, bhp = -1, None
    for hp in grid:
        s = np.zeros(len(tr))
        for itr, ite in inner:
            s[ite] = make(kind, hp).fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
        a = safe_auc(y[tr], s)
        if a > best:
            best, bhp = a, hp
    return make(kind, bhp).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], json.dumps(bhp)


def oof(kind, X, y, split, site):
    s, hps = np.zeros(len(y)), []
    for tr, te in split:
        s[te], hp = fit_pred(kind, X, y, tr, te, site)
        hps.append(hp)
    return s, hps


def boot_delta(y, comb_list, base, rng):
    idx = np.arange(len(y))
    out = []
    for _ in range(NB):
        b = rng.choice(idx, len(idx))
        if y[b].min() == y[b].max():
            continue
        out.append(np.mean([roc_auc_score(y[b], c[b]) for c in comb_list]) - roc_auc_score(y[b], base[b]))
    return np.percentile(out, [2.5, 97.5])


# ---------------------------------------------------------------- breast
def breast(jobs):
    from breast_ceiling_oof import load_cohort
    o, clin, P = load_cohort()
    run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
    seeds = pd.read_csv(run / "oof_predictions.csv").pivot_table(index="patient_id", columns="seed", values="probability")
    seeds = seeds.loc[o.index]
    y = o.t.values.astype(int)
    site = o.site.values
    folds = o.fold.values
    split = [(np.where(folds != f)[0], np.where(folds == f)[0]) for f in np.unique(folds)]
    st = P["AJCC_PATHOLOGIC_TUMOR_STAGE"].reindex(o.index).fillna("")
    stage = st.str.extract(r"STAGE (IV|III|II|I)")[0].fillna("NA")
    age = pd.to_numeric(P["AGE"].reindex(o.index), errors="coerce")
    v5 = __import__("pancancer_phenotypes_v5")
    ph, _ = v5.phenotypes("BRCA")
    ph = ph.reindex(o.index)
    df = pd.DataFrame({"histology": o.histology, "stage": stage, "pam50": o.pam50,
                       "aneuploidy": ph.aneuploidy.fillna("NA"), "hypoxia": ph.hypoxia.fillna("NA")}, index=o.index)
    layers = {"A clinical-pathological (histology, stage, age)": ["histology", "stage"],
              "B = A + PAM50": ["histology", "stage", "pam50"],
              "C = B + aneuploidy + hypoxia": ["histology", "stage", "pam50", "aneuploidy", "hypoxia"]}
    agez = ((age - age.mean()) / age.std()).fillna(0).values[:, None]
    img = {s: np.log(seeds[s] / (1 - seeds[s])).values[:, None] for s in seeds.columns}
    img_auc = np.mean([roc_auc_score(y, seeds[s]) for s in seeds.columns])
    rng = np.random.default_rng(0)
    rows = []
    for lname, cols in layers.items():
        cats = [pd.get_dummies(df[c], prefix=c, dtype=float) for c in cols]
        X1 = np.hstack([pd.concat(cats, axis=1).values, agez])
        Xa = np.hstack([X1, pd.get_dummies(df[cols].agg("|".join, axis=1), prefix="cell", dtype=float).values])
        miss = (df[cols] == "NA").any(axis=1) | age.isna()
        for kind in "abc":
            X = Xa if kind == "a" else X1
            base, hps = oof(kind, X, y, split, site)
            comb = Parallel(n_jobs=jobs)(delayed(oof)(kind, np.hstack([X, img[s]]), y, split, site) for s in seeds.columns)
            comb = [c[0] for c in comb]
            ref = roc_auc_score(y, base)
            d = np.mean([roc_auc_score(y, c) for c in comb]) - ref
            lo, hi = boot_delta(y, comb, base, rng)
            rows.append(dict(layer=lname, model=kind, n=len(y), n_mut=int(y.sum()),
                             n_complete_case=int((~miss).sum()), n_mut_complete_case=int(y[~miss.values].sum()),
                             reference_auc=ref, image_auc_single_seed_mean=img_auc, image_minus_reference=img_auc - ref,
                             delta_auc=d, delta_lo=lo, delta_hi=hi, hyperparams=";".join(sorted(set(hps)))[:300]))
            print(lname[:1], kind, f"ref {ref:.3f}  dAUC {d:+.3f} ({lo:+.3f}; {hi:+.3f})", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "flexref_breast.csv", index=False)
    return t


# ---------------------------------------------------------------- TITAN
def titan_pair(code, gene, y, Xi, Xa, Xp, site, meta):
    t0 = time.time()
    splits = tp.folds_for(y, site)
    img = [tp.oof(tp.img_model, Xi, y, sp) for sp in splits]
    rng = np.random.default_rng(0)
    row = dict(meta)
    for kind in "abc":
        X = Xa if kind == "a" else Xp
        base = [oof(kind, X, y, sp, site)[0] for sp in splits]
        comb = [oof(kind, np.column_stack([X, (img[r] - 0.5) * 4]), y, sp, site)[0] for r, sp in enumerate(splits)]
        b, c = np.mean(base, axis=0), np.mean(comb, axis=0)
        d = tp.paired_delta_auc(y, c, b, n=NB)
        row[f"ref_{kind}"] = float(np.mean([roc_auc_score(y, s) for s in base]))
        row[f"inc_{kind}"], (row[f"inc_lo_{kind}"], row[f"inc_hi_{kind}"]) = d["delta"], d["ci95"]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def classify(auc, ref, lo, hi):
    if np.isnan(hi) or np.isnan(ref):
        return "not computable"
    if auc - ref <= 0.02 and hi < 0.03:
        return "phenotype explains"
    if lo > 0.02:
        return "beyond phenotype"
    return "indeterminate"


def titan(jobs, only=""):
    ref = pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv")
    tgt = ref[ref.significant]
    if only:
        c, g = only.split(":"); tgt = tgt[(tgt.cancer == c) & (tgt.gene == g)]
    v5 = __import__("pancancer_phenotypes_v5")
    E = tp.titan_patients()
    entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = tp.v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}
    rows = []
    for code, sub in tgt.groupby("cancer"):
        t0 = time.time()
        pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = v5.phenotypes(code)
        seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        Xa = tp.v2.design(ph, sets["ext_plus"])
        Xp = pd.concat([pd.get_dummies(ph[c], prefix=c, dtype=float) for c in sets["ext_plus"]], axis=1).values
        mutated = {}
        for f in (tp.v2.DATA / pc / "mutations.json", tp.v2.DATA / "kather_extra" / f"{pc}_mutations.json",
                  tp.v2.DATA / "chief_extra" / f"{pc}_mutations.json"):
            if f.exists():
                for m in json.loads(f.read_text()):
                    if m["mutationType"] not in tp.SKIP_MUT:
                        mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        jobs_ = [(r.gene, ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int),
                  {"cancer": code, "gene": r.gene}) for _, r in sub.iterrows()]
        rows += Parallel(n_jobs=jobs)(delayed(titan_pair)(code, g, y, Xi, Xa, Xp, site, m) for g, y, m in jobs_)
        print(f"{code:5s} pairs={len(jobs_):3d} {time.time() - t0:6.0f} s", flush=True)
    t = pd.DataFrame(rows).merge(ref[["cancer", "gene", "n", "pos", "auc", "auc_lo", "auc_hi", "ceil_ext_plus", "inc",
                                     "inc_lo", "inc_hi", "class", "hypermutator_cancer"]], on=["cancer", "gene"])
    t["rerun_a_matches"] = (t.inc_a - t.inc).abs() < 1e-9
    for k in "abc":
        t[f"class_{k}"] = [classify(a, r, lo, hi) for a, r, lo, hi in
                           zip(t.auc, t[f"ref_{k}"], t[f"inc_lo_{k}"], t[f"inc_hi_{k}"])]
    t.to_csv(OUT / ("flexref_titan_pairs" + ("_" + only.replace(":", "_") if only else "") + ".csv"), index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["breast", "titan"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = breast(a.jobs) if a.part == "breast" else titan(a.jobs, a.only)
    pd.set_option("display.width", 220)
    print(t.drop(columns=[c for c in t.columns if c.startswith("hyper")], errors="ignore").head(30).to_string())


if __name__ == "__main__":
    main()
