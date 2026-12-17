"""IP1 (CODE_MESAJI_v04): leakage audit of the breast MIL and TITAN pipelines. No training of MIL models.

Part A, data checks (fast):
  - MIL: one fold per patient, one fold per hospital, OOF rows = patients x seeds, bag = all slides of a patient,
    OOF target = labels.csv target, labels.csv vs an independent PIK3CA call from the PanCancer Atlas MAF.
  - TITAN: one embedding row per patient (slides averaged), one fold per patient and per hospital in every repeat,
    BRCA PIK3CA labels of the TITAN chain vs labels.csv.
Part B, the stacking check of the incremental contribution (TITAN linear probe):
  the combined model (phenotype + OOF image score) is fitted on the training patients of an outer fold, but their OOF
  image scores came from image models that were trained on the OTHER outer folds, which include the test fold.
  So the test patients' labels reach the combined model indirectly. Nested version: inside every outer training
  fold the training patients get inner OOF image scores (same StratifiedGroupKFold by hospital, inside the training
  fold only); the test patients get the score of an image model fitted on the whole training fold (as before).
  Recomputed for the image-significant, non-hypermutator pairs (+ BRCA PIK3CA), compared with the published chain and
  re-classified with the unchanged pre-stated rule.
Run:  python scripts/analysis/leakage_audit_v04.py [--jobs 8] [--layer nonhm|sig]
Out:  reports/v04/leakage_*.csv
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
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import titan_pancancer as tp  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = tp.ROOT
OUT = ROOT / "reports" / "v04"
RUN = ROOT / "runs/tcga/sitecv10/20261209-235043_tcga_hoptimus"


# ---------------------------------------------------------------- part A
def mil_checks() -> list[dict]:
    rec = []
    sp = pd.read_csv(ROOT / "data/tcga_brca/split_allsitecv10.csv")
    lab = pd.read_csv(ROOT / "data/tcga_brca/labels.csv")
    lab = lab[lab.eligible == "yes"]
    oof = pd.read_csv(RUN / "oof_predictions.csv")
    rec.append(dict(check="MIL: patient in more than one fold (split file)",
                    result=int((sp.groupby("patient_id").partition.nunique() > 1).sum())))
    s = sp.assign(site=sp.patient_id.str[5:7])
    rec.append(dict(check="MIL: hospital (TSS) in more than one fold", result=int((s.groupby("site").partition.nunique() > 1).sum())))
    g = oof.groupby(["seed", "patient_id"]).size()
    rec.append(dict(check="MIL: OOF rows per (seed, patient) != 1", result=int((g != 1).sum())))
    rec.append(dict(check="MIL: OOF patients x seeds", result=f"{oof.patient_id.nunique()} x {oof.seed.nunique()} = {len(oof)} rows"))
    f = oof.groupby("patient_id").fold.nunique()
    rec.append(dict(check="MIL: patient with different folds across seeds", result=int((f > 1).sum())))
    m = oof.drop_duplicates("patient_id").merge(sp, on="patient_id", how="left")
    rec.append(dict(check="MIL: OOF fold != split-file fold", result=int((m.fold != m.partition).sum())))
    slides = lab.slides.fillna("").str.split(";")
    owner = {sl[:12]: pid for pid, ss in zip(lab.patient_id, slides) for sl in ss if sl}
    bad = sum(1 for pid, ss in zip(lab.patient_id, slides) for sl in ss if sl and sl[:12] != pid)
    rec.append(dict(check="MIL: slide whose barcode belongs to another patient", result=bad))
    rec.append(dict(check="MIL: bag = row-wise concatenation of all slides of the patient",
                    result="src/pik3ca_wsi_mil/data.py:9 (docstring), load_labels data.py:70-75 (slides per patient)"))
    t = oof.drop_duplicates("patient_id").merge(lab[["patient_id", "target"]], on="patient_id", suffixes=("", "_lab"))
    rec.append(dict(check="MIL: OOF target != labels.csv target", result=int((t.target != t.target_lab).sum())))
    # independent PIK3CA call from the PanCancer Atlas MAF (cBioPortal brca_tcga_pan_can_atlas_2018)
    pc = tp.v2.DATA / "brca_tcga_pan_can_atlas_2018"
    mut = {m["patientId"] for m in json.loads((pc / "mutations.json").read_text())
           if m["entrezGeneId"] == 5290 and m["mutationType"] not in tp.SKIP_MUT}
    seq = {x[:12] for x in json.loads((pc / "sequenced.json").read_text())}
    q = lab[lab.patient_id.isin(seq)]
    ind = q.patient_id.isin(mut).astype(int)
    rec.append(dict(check="MIL: labels.csv PIK3CA vs PanCancer Atlas MAF (same patients)",
                    result=f"{int((ind.values == q.target.values).sum())}/{len(q)} agree; "
                           f"labels mutant {int(q.target.sum())}, MAF mutant {int(ind.sum())}"))
    return rec


def titan_checks() -> list[dict]:
    rec = []
    E = tp.titan_patients()
    rec.append(dict(check="TITAN: rows per patient", result=f"{int(E.index.duplicated().sum())} duplicated of {len(E)} "
                    "(slides averaged per patient, titan_pancancer.py:59-64; normal slides '11' dropped)"))
    lab = pd.read_csv(ROOT / "data/tcga_brca/labels.csv")
    lab = lab[lab.eligible == "yes"].set_index("patient_id").target
    ph, sets = tp.v2.phenotypes("BRCA")
    pc = tp.v2.DATA / "brca_tcga_pan_can_atlas_2018"
    seq = {s[:12] for s in json.loads((pc / "sequenced.json").read_text())}
    ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
    mut = {m["patientId"] for m in json.loads((pc / "mutations.json").read_text())
           if m["entrezGeneId"] == 5290 and m["mutationType"] not in tp.SKIP_MUT}
    y = pd.Series(ph.index.isin(mut).astype(int), index=ph.index)
    common = y.index.intersection(lab.index)
    rec.append(dict(check="TITAN: BRCA PIK3CA label vs MIL labels.csv (common patients)",
                    result=f"{int((y[common] == lab[common]).sum())}/{len(common)} agree"))
    site = np.array([p[5:7] for p in ph.index])
    bad_p = bad_s = 0
    for sp in tp.folds_for(y.values, site):
        fold = np.full(len(y), -1)
        for k, (tr, te) in enumerate(sp):
            bad_p += int((fold[te] >= 0).sum()); fold[te] = k
            bad_p += int(len(np.intersect1d(tr, te)))
        bad_s += int((pd.Series(fold).groupby(site).nunique() > 1).sum())
    rec.append(dict(check="TITAN (BRCA PIK3CA folds): patient in >1 test fold or in train and test", result=bad_p))
    rec.append(dict(check="TITAN (BRCA PIK3CA folds): hospital in >1 fold, summed over 3 repeats", result=bad_s))
    return rec


# ---------------------------------------------------------------- part B
def nested_increment(y, Xi, Xph, site, splits):
    comb = []
    for r, sp in enumerate(splits):
        s = np.zeros(len(y))
        for tr, te in sp:
            inner = np.zeros(len(tr))
            k = tp.n_folds(site[tr])
            for itr, ite in StratifiedGroupKFold(k, shuffle=True, random_state=r).split(Xi[tr], y[tr], site[tr]):
                inner[ite] = tp.img_model().fit(Xi[tr][itr], y[tr][itr]).predict_proba(Xi[tr][ite])[:, 1]
            te_img = tp.img_model().fit(Xi[tr], y[tr]).predict_proba(Xi[te])[:, 1]
            m = tp.ph_model().fit(np.column_stack([Xph[tr], (inner - 0.5) * 4]), y[tr])
            s[te] = m.predict_proba(np.column_stack([Xph[te], (te_img - 0.5) * 4]))[:, 1]
        comb.append(s)
    ph = np.mean([tp.oof(tp.ph_model, Xph, y, sp) for sp in splits], axis=0)
    d = tp.paired_delta_auc(y, np.mean(comb, axis=0), ph, n=1000)
    return d["delta"], d["ci95"]


def one(code, gene, y, Xi, X, site, meta):
    t0 = time.time()
    splits = tp.folds_for(y, site)
    img = [tp.oof(tp.img_model, Xi, y, sp) for sp in splits]
    ph = np.mean([tp.oof(tp.ph_model, X["ext_plus"], y, sp) for sp in splits], axis=0)
    comb = [tp.oof(tp.ph_model, np.column_stack([X["ext_plus"], (img[r] - 0.5) * 4]), y, sp) for r, sp in enumerate(splits)]
    d = tp.paired_delta_auc(y, np.mean(comb, axis=0), ph, n=1000)
    try:
        n_inc, (n_lo, n_hi) = nested_increment(y, Xi, X["ext_plus"], site, splits)
    except ValueError as e:  # an inner training fold without both classes
        n_inc = n_lo = n_hi = np.nan; meta = {**meta, "note": str(e)[:80]}
    return {**meta, "inc_rerun": d["delta"], "inc_rerun_lo": d["ci95"][0], "inc_rerun_hi": d["ci95"][1],
            "inc_nested": n_inc, "inc_nested_lo": n_lo, "inc_nested_hi": n_hi, "seconds": round(time.time() - t0, 1)}


def stacking(layer: str, jobs: int) -> pd.DataFrame:
    ref = pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv")
    tgt = ref[ref.significant & (~ref.hypermutator_cancer if layer == "nonhm" else True)]
    tgt = pd.concat([tgt, ref[(ref.cancer == "BRCA") & (ref.gene == "PIK3CA")]]).drop_duplicates(["cancer", "gene"])
    v5 = __import__("pancancer_phenotypes_v5")
    E = tp.titan_patients()
    entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = tp.v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}
    rows = []
    for code, sub in tgt.groupby("cancer"):
        pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = v5.phenotypes(code)
        seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        X = {lv: tp.v2.design(ph, v) for lv, v in sets.items()}
        mutated = {}
        for f in (tp.v2.DATA / pc / "mutations.json", tp.v2.DATA / "kather_extra" / f"{pc}_mutations.json",
                  tp.v2.DATA / "chief_extra" / f"{pc}_mutations.json"):
            if f.exists():
                for m in json.loads(f.read_text()):
                    if m["mutationType"] not in tp.SKIP_MUT:
                        mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        jobs_ = []
        for _, r in sub.iterrows():
            y = ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int)
            jobs_.append((r.gene, y, {"cancer": code, "gene": r.gene}))
        rows += Parallel(n_jobs=jobs)(delayed(one)(code, g, y, Xi, X, site, m) for g, y, m in jobs_)
        print(f"{code:5s} pairs={len(jobs_):3d}", flush=True)
    t = pd.DataFrame(rows).merge(ref, on=["cancer", "gene"], suffixes=("", "_ref"))
    nest = t.assign(inc=t.inc_nested, inc_lo=t.inc_nested_lo, inc_hi=t.inc_nested_hi)
    t["class_nested"] = nest.apply(tp.classify, axis=1)
    t["rerun_matches_published"] = (t.inc_rerun - t.inc).abs() < 1e-9
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--layer", default="nonhm", choices=["nonhm", "sig"])
    ap.add_argument("--skip-b", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    chk = pd.DataFrame(mil_checks() + titan_checks())
    chk.to_csv(OUT / "leakage_checks.csv", index=False)
    print(chk.to_string(index=False))
    if a.skip_b:
        return
    t = stacking(a.layer, a.jobs)
    t.to_csv(OUT / f"leakage_stacking_{a.layer}.csv", index=False)
    d = t.inc_nested - t.inc
    print(f"pairs {len(t)}; rerun == published: {int(t.rerun_matches_published.sum())}/{len(t)}")
    print(f"nested - published increment: mean {d.mean():+.4f}, median {d.median():+.4f}, min {d.min():+.4f}, max {d.max():+.4f}")
    print(pd.crosstab(t["class"], t.class_nested, margins=True))


if __name__ == "__main__":
    main()
