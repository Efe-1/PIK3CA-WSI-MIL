"""Request #20: LUAD EGFR - does the MLP image signal (#18: AUC 0.744, increment +0.068) survive in subgroups?

Setup identical to #18 (titan_mlp.py) and the linear TITAN run (titan_pancancer.py --pheno v5):
TITAN patient embedding; linear L2 LR C = 0.1 and MLP (256, ReLU, alpha 1e-3, early stopping 15 %, max_iter 300,
3 seeds, main value = mean of single-seed values); hospital-grouped StratifiedGroupKFold(5) x 3 repeats; v5 ceiling
without TMB (ext_plus); same incremental contribution and classification rule (titan_pancancer.classify).

Subgroups (a)-(c): the whole pipeline (folds, image model, ceiling, increment) is REFIT inside the subgroup, as in
titan_luad_sensitivity.py (#5):
  a) expression subtype known (TCGA 2014 marker paper)
  b) never smokers only
  c) ever smokers only (former + current)
  "insufficient sample" if fewer than 20 mutants (numbers still reported).
(d) within-group AUC, pair-weighted over smoking x expression-subtype groups. Decided before running:
  the scores are the full-cohort OOF scores (the #18 models, all LUAD patients); the main version uses the patients
  with known expression subtype and known smoking status (strata = smoking (never/former/current) x subtype);
  a supplementary version uses all patients with "NA" kept as its own level in both variables.
  CI: patient bootstrap (1,000) stratified by mutation status, of the seed-mean within-group AUC.
Pre-stated rule (request #20):
  "beyond phenotype for EGFR": (a) MLP increment lower CI > 0.02 AND (d) MLP within-group AUC lower CI > 0.5
  "phenotype explains": (a) MLP increment upper CI < 0.03; otherwise "indeterminate".
Also: smoking, expression subtype and histologic pattern (histology2) of the top 20 % MLP-scored patients
(full-cohort scores) vs the whole cohort.
Outputs: reports/titan_mlp/luad_egfr_subgroups.csv, luad_egfr_within.csv, luad_egfr_top20.csv
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pancancer_ceiling_v2 as v2  # noqa: E402
import pancancer_phenotypes_v5 as p5  # noqa: E402
import titan_mlp as tm  # noqa: E402
import titan_pancancer as tp  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "titan_mlp"
MIN_MUT = 20


def load():
    E = tp.titan_patients()
    code, pc = "LUAD", "luad_tcga_pan_can_atlas_2018"
    ph, sets = p5.phenotypes(code)
    seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
    ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
    entrez = json.loads((v2.DATA / "entrez.json").read_text())
    mutated = set()
    for f in (v2.DATA / pc / "mutations.json", v2.DATA / "kather_extra" / f"{pc}_mutations.json"):
        if f.exists():
            for m in json.loads(f.read_text()):
                if m["mutationType"] not in tp.SKIP_MUT and m["entrezGeneId"] == entrez["EGFR"]:
                    mutated.add(m["patientId"])
    y = pd.Series(ph.index.isin(mutated).astype(int), index=ph.index)
    return E, ph, sets, y


def run_subset(name, E, ph, sets, y):
    Xi = E.loc[ph.index].values
    site = np.array([p[5:7] for p in ph.index])
    X = {lv: v2.design(ph, v) for lv, v in sets.items()}
    yy = y.loc[ph.index].values
    meta = {"cancer": "LUAD", "gene": "EGFR", "subset": name}
    rows = []
    lin = tp.one_pair("LUAD", "EGFR", yy, Xi, X, site, None, {}, {**meta, "model": "linear"})
    mlp = tm.one_pair_mlp("LUAD", "EGFR", yy, Xi, X, site, None, {}, {**meta, "model": "MLP"})
    for r in (lin, mlp):
        r["insufficient_sample"] = bool(yy.sum() < MIN_MUT)
        r["class"] = tp.classify(pd.Series(r))
        rows.append(r)
    return rows


def full_scores(E, ph, y):
    """full-cohort OOF scores (#18 setup): linear repeat-averaged; MLP repeat-averaged per seed"""
    Xi = E.loc[ph.index].values
    site = np.array([p[5:7] for p in ph.index])
    yy = y.loc[ph.index].values
    splits = tp.folds_for(yy, site)
    lin = np.mean([tp.oof(tp.img_model, Xi, yy, sp) for sp in splits], axis=0)
    mlp = [np.mean([tp.oof(tm.mlp_model(s), Xi, yy, sp) for sp in splits], axis=0) for s in tm.SEEDS]
    return yy, lin, mlp


def within(y, scores, strata, label, n_boot=1000):
    rng = np.random.default_rng(0)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    point = np.mean([tp.stratified_auc(y, s, strata) for s in scores])
    bs = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        bs.append(np.mean([tp.stratified_auc(y[b], s[b], strata[b]) for s in scores]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    groups = pd.Series(strata)
    informative = [g for g in groups.unique() if 0 < y[groups == g].sum() < (groups == g).sum()]
    return {"version": label, "n": len(y), "n_mut": int(y.sum()), "groups": groups.nunique(),
            "informative_groups": len(informative), "auc_within": point, "ci_lo": lo, "ci_hi": hi}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    E, ph, sets, y = load()
    subsets = {"all patients (reference, = #18)": ph,
               "a) expression subtype known": ph[ph.expr_subtype != "NA"],
               "b) never smokers": ph[ph.smoking == "never"],
               "c) ever smokers (former + current)": ph[ph.smoking.isin(["former", "current"])]}
    for k, s in subsets.items():
        print(f"{k}: n={len(s)}, EGFR mutants={int(y.loc[s.index].sum())}", flush=True)
    res = Parallel(n_jobs=4)(delayed(run_subset)(k, E, s, sets, y) for k, s in subsets.items())
    T = pd.DataFrame([r for rr in res for r in rr])
    T["gap_no_tmb"] = T.auc - T.ceil_ext_plus
    cols = ["subset", "model", "n", "pos", "insufficient_sample", "auc", "auc_lo", "auc_hi", "auc_seeds",
            "ceil_ext_plus", "gap_no_tmb", "inc", "inc_lo", "inc_hi", "class", "auc_lin", "mlp_minus_lin",
            "mlp_minus_lin_lo", "mlp_minus_lin_hi", "vars"]
    T["vars"] = "+".join(sets["ext_plus"])
    T = T[[c for c in cols if c in T]]
    T.to_csv(OUT / "luad_egfr_subgroups.csv", index=False)

    # (d) within smoking x expression subtype, full-cohort scores
    yy, lin, mlp = full_scores(E, ph, y)
    sm, ex = ph.smoking.values, ph.expr_subtype.values
    W = []
    k = (ex != "NA") & (sm != "NA")
    st = np.char.add(np.char.add(sm[k].astype(str), "|"), ex[k].astype(str))
    for model, sc in (("linear", [lin]), ("MLP", mlp)):
        W.append({"model": model, **within(yy[k], [s[k] for s in sc], st, "main: subtype and smoking known")})
        st_all = np.char.add(np.char.add(sm.astype(str), "|"), ex.astype(str))
        W.append({"model": model, **within(yy, sc, st_all, "supplementary: all patients, NA as a level")})
    W = pd.DataFrame(W)
    W["full_cohort_auc"] = [tm.fast_auc(yy, lin) if m == "linear" else np.mean([tm.fast_auc(yy, s) for s in mlp])
                            for m in W.model]
    W.to_csv(OUT / "luad_egfr_within.csv", index=False)

    # top 20 % MLP score (seed mean of full-cohort OOF)
    score = np.mean(mlp, axis=0)
    top = score >= np.quantile(score, 0.8)
    rows = []
    for var in ("smoking", "expr_subtype", "histology2"):
        for lv in sorted(ph[var].unique()):
            v = (ph[var] == lv).values
            rows.append({"variable": var, "level": lv, "top20_n": int((top & v).sum()),
                         "top20_share": (top & v).sum() / top.sum(), "cohort_share": v.mean(),
                         "egfr_mut_share_in_level": yy[v].mean() if v.sum() else np.nan})
    rows.append({"variable": "EGFR mutant", "level": "yes", "top20_n": int(yy[top].sum()),
                 "top20_share": yy[top].mean(), "cohort_share": yy.mean(), "egfr_mut_share_in_level": np.nan})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "luad_egfr_top20.csv", index=False)

    # pre-stated rule
    a = T[(T.subset.str.startswith("a)")) & (T.model == "MLP")].iloc[0]
    d = W[(W.model == "MLP") & W.version.str.startswith("main")].iloc[0]
    if a.inc_lo > 0.02 and d.ci_lo > 0.5:
        verdict = "beyond phenotype for EGFR"
    elif a.inc_hi < 0.03:
        verdict = "phenotype explains"
    else:
        verdict = "indeterminate"
    pd.set_option("display.width", 260)
    print(T.drop(columns=["vars"]).round(3).to_string(index=False))
    print(W.round(3).to_string(index=False))
    print(P.round(3).to_string(index=False))
    print(f"\nRULE: (a) MLP inc {a.inc:.3f} ({a.inc_lo:.3f}; {a.inc_hi:.3f}); (d) MLP within {d.auc_within:.3f} "
          f"({d.ci_lo:.3f}; {d.ci_hi:.3f}) -> {verdict}")
    (OUT / "luad_egfr_verdict.txt").write_text(verdict, encoding="utf-8")


if __name__ == "__main__":
    main()
