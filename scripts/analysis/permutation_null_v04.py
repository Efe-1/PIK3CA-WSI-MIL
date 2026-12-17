"""IP4 (CODE_MESAJI_v04): permutation null of the pre-stated decision rule. No image model is retrained.

Rule under test (unchanged): explains = image - ceiling <= 0.02 and increment upper CI < 0.03;
beyond = increment lower CI > 0.02; else indeterminate.
Calibration criterion (written before results, CODE_MESAJI_v04, 2026-12-16): the rule is called calibrated if the
false "beyond phenotype" rate does not exceed 5 %.

Design (fixed before results, 2026-12-16):
  - pairs: the 108 image-significant TITAN pairs in non-hypermutator cancers (reports/titan/titan_pancancer_updated.csv)
  - the OOF TITAN image score of every repeat is computed ONCE with the true labels and then held fixed
  - the mutation label is permuted within v5 phenotype cells (the full cross of the ext_plus variables, "NA" a level);
    cells with fewer than 10 patients are pooled into one "rare" cell per cancer
  - for every permutation the published chain is rerun on the permuted label with the same folds: image AUC against
    the permuted label, ceiling (L2 LR, C 0.3), increment (combined vs ceiling, paired bootstrap 1000), class
    (the bootstrap is computed vectorised, same random stream and statistic as metrics.paired_delta_auc; --selftest)
  - 200 permutations per pair (numpy default_rng(seed = 1000 + pair index))
Run: python scripts/analysis/permutation_null_v04.py [--perms 200] [--jobs 8]
Out: reports/v04/permutation_null_pairs.csv (one row per pair), permutation_null_summary.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import titan_pancancer as tp  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = tp.ROOT
OUT = ROOT / "reports" / "v04"
MIN_CELL = 10


def _auc_rows(y, s):
    """AUC per row of (y, s) matrices via midranks (= sklearn roc_auc_score, ties averaged)."""
    from scipy.stats import rankdata
    r = rankdata(s, axis=1)
    npos = y.sum(1)
    nneg = y.shape[1] - npos
    return (np.where(y == 1, r, 0).sum(1) - npos * (npos + 1) / 2) / (npos * nneg)


def fast_paired_delta(y, a, b, n=1000, seed=0):
    """Same statistic and random stream as pik3ca_wsi_mil.metrics.paired_delta_auc (resamples with one class skipped,
    percentile 95% CI), vectorised. Checked against it in --selftest."""
    y, a, b = np.asarray(y), np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    Y = y[idx]
    ok = (Y.min(1) != Y.max(1))
    Y, idx = Y[ok], idx[ok]
    d = _auc_rows(Y, a[idx]) - _auc_rows(Y, b[idx])
    return {"delta": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def chain(y, img, X, splits):
    auc = float(np.mean([roc_auc_score(y, s) for s in img]))
    o = [tp.oof(tp.ph_model, X, y, sp) for sp in splits]
    ceil = float(np.mean([roc_auc_score(y, s) for s in o]))
    comb = [tp.oof(tp.ph_model, np.column_stack([X, (img[r] - 0.5) * 4]), y, sp) for r, sp in enumerate(splits)]
    d = fast_paired_delta(y, np.mean(comb, axis=0), np.mean(o, axis=0), n=1000)
    r = pd.Series(dict(auc=auc, ceil_ext_plus=ceil, inc=d["delta"], inc_lo=d["ci95"][0], inc_hi=d["ci95"][1]))
    return tp.classify(r)


def one_pair(i, meta, y, Xi, X, site, cells, perms):
    t0 = time.time()
    splits = tp.folds_for(y, site)
    img = [tp.oof(tp.img_model, Xi, y, sp) for sp in splits]
    observed = chain(y, img, X, splits)
    rng = np.random.default_rng(1000 + i)
    cls = []
    for _ in range(perms):
        yp = y.copy()
        for c in np.unique(cells):
            k = np.where(cells == c)[0]
            yp[k] = rng.permutation(y[k])
        cls.append(chain(yp, img, X, splits))
    cls = pd.Series(cls)
    return {**meta, "observed_class_rerun": observed, "perms": perms,
            "false_beyond": float((cls == "beyond phenotype").mean()),
            "explains": float((cls == "phenotype explains").mean()),
            "indeterminate": float((cls == "indeterminate").mean()),
            "n_cells": int(len(np.unique(cells))), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        rng = np.random.default_rng(5)
        for n in (80, 400, 1023):
            y = (rng.random(n) < 0.2).astype(int); s1 = rng.random(n) + 0.3 * y; s2 = rng.random(n)
            s2[:20] = 0.5  # ties
            ref, new = tp.paired_delta_auc(y, s1, s2, n=1000), fast_paired_delta(y, s1, s2, n=1000)
            print(n, ref["delta"], new["delta"], ref["ci95"], new["ci95"])
            assert np.allclose(ref["ci95"], new["ci95"]) and np.isclose(ref["delta"], new["delta"])
        print("selftest ok"); return
    OUT.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv")
    tgt = ref[ref.significant & ~ref.hypermutator_cancer].reset_index(drop=True)
    v5 = __import__("pancancer_phenotypes_v5")
    E = tp.titan_patients()
    entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = tp.v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}
    jobs = []
    for code, sub in tgt.groupby("cancer"):
        pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = v5.phenotypes(code)
        seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        X = tp.v2.design(ph, sets["ext_plus"])
        cell = ph[sets["ext_plus"]].astype(str).agg("|".join, axis=1)
        n = cell.map(cell.value_counts())
        cells = np.where(n < MIN_CELL, "rare", cell).astype(str)
        mutated = {}
        for f in (tp.v2.DATA / pc / "mutations.json", tp.v2.DATA / "kather_extra" / f"{pc}_mutations.json",
                  tp.v2.DATA / "chief_extra" / f"{pc}_mutations.json"):
            if f.exists():
                for m in json.loads(f.read_text()):
                    if m["mutationType"] not in tp.SKIP_MUT:
                        mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        for i, r in sub.iterrows():
            y = ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int)
            jobs.append((i, {"cancer": code, "gene": r.gene, "n": len(y), "pos": int(y.sum()), "observed_class": r["class"]},
                         y, Xi, X, site, cells))
    t0 = time.time()
    rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_pair)(i, m, y, Xi, X, s, c, a.perms) for i, m, y, Xi, X, s, c in jobs)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "permutation_null_pairs.csv", index=False)
    s = pd.DataFrame([dict(pairs=len(t), perms_per_pair=a.perms,
                           false_beyond_overall=t.false_beyond.mean(),
                           false_beyond_pairs_above_5pct=int((t.false_beyond > 0.05).sum()),
                           false_beyond_max=t.false_beyond.max(),
                           explains_overall=t.explains.mean(), indeterminate_overall=t.indeterminate.mean(),
                           calibrated=bool(t.false_beyond.mean() <= 0.05), minutes=round((time.time() - t0) / 60, 1))])
    s.to_csv(OUT / "permutation_null_summary.csv", index=False)
    print(s.T.to_string())


if __name__ == "__main__":
    main()
