"""Tests of the user's hypothesis: the PIK3CA model is a phenotype (luminal A / lobular) detector.
T1 proxy test   : a model trained WITHOUT PIK3CA labels (on LumA / ER / lobular) - how well does it rank PIK3CA?
T2 phenocopies  : among PIK3CA-WT, do high-score tumours carry other PI3K alterations (PTEN/AKT1)?
T3 silent mutants: where are the mutants the model misses?
T4 site shift   : does PIK3CA lose more than phenotype targets when hospitals are held out?
T5 ceiling      : phenotype-only AUC (perfect subtype x histology detector)
"""
import json, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "data" / "tcga_brca" / "cbioportal"  # cBioPortal BRCA mutations (PanCancer Atlas)
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc
from clinical_fusion import clinical_table
warnings.filterwarnings("ignore")

clin = clinical_table(ROOT / "data" / "tcga_brca")
P = pd.DataFrame(json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json").read_text(encoding="utf-8"))
                 ).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
pam = P["SUBTYPE"].str.replace("BRCA_", "")
run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
o = pd.read_csv(run / "oof_predictions.csv").groupby("patient_id").agg(t=("target", "first"), p=("probability", "mean"), fold=("fold", "first"), site=("site", "first"))
F = np.load(ROOT / "data/tcga_brca/meanpool_hoptimus.npz")
ids = [i for i in o.index if i in F.files]
o = o.loc[ids]
X = np.stack([F[i] for i in ids]); t = o.t.values; folds = o.fold.values
sub = pam.reindex(ids); hist = clin.histology.reindex(ids); er = clin.ER.reindex(ids)
mil = o.p.values

def model():
    return make_pipeline(StandardScaler(), PCA(128, random_state=0), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))

def oof_scores(y, fold_vec):
    """train on patients with a known y inside training folds, score EVERY patient of the held-out fold"""
    y = pd.Series(y, index=ids); s = np.full(len(ids), np.nan)
    for f in np.unique(fold_vec):
        te = fold_vec == f; tr = (~te) & y.notna().values
        m = model().fit(X[tr], y.values[tr].astype(int)); s[te] = m.predict_proba(X[te])[:, 1]
    return s

def ci(y, s):
    a = roc_auc_score(y, s); lo, hi = bootstrap_auc_ci(y, s); return f"{a:.3f} ({lo:.3f}-{hi:.3f})"

print(f"n={len(ids)}  PIK3CA MUT={t.sum()}")
print("\n=== T1 PROXY TEST: models that never saw a PIK3CA label, scored on PIK3CA ===")
proxies = {
    "trained on PIK3CA (reference, mean-pool)": t.astype(float),
    "trained on LumA vs rest (PAM50)": sub.map(lambda v: np.nan if pd.isna(v) else float(v == "LumA")).values,
    "trained on ER+ vs ER-": er.map({"Positive": 1.0, "Negative": 0.0}).values,
    "trained on lobular vs ductal": hist.map({"lobular": 1.0, "ductal": 0.0}).values,
    "trained on Basal vs rest (sign flipped)": sub.map(lambda v: np.nan if pd.isna(v) else float(v != "Basal")).values,
}
S = {}
for k, y in proxies.items():
    S[k] = oof_scores(y, folds); print(f"   {k:42s} PIK3CA AUC {ci(t, S[k])}")
comb = (pd.Series(S["trained on LumA vs rest (PAM50)"]).rank().values + pd.Series(S["trained on lobular vs ductal"]).rank().values)
print(f"   {'LumA-proxy + lobular-proxy (rank mean)':42s} PIK3CA AUC {ci(t, comb)}")
print(f"   {'attention-MIL trained on PIK3CA':42s} PIK3CA AUC {ci(t, mil)}")
print("   MIL vs LumA-proxy:", paired_delta_auc(t, mil, S["trained on LumA vs rest (PAM50)"]))
print("   corr(MIL PIK3CA score, LumA-proxy score) spearman:", round(pd.Series(mil).corr(pd.Series(S["trained on LumA vs rest (PAM50)"]), method="spearman"), 3))

print("\n=== T2 PHENOCOPIES: PIK3CA wild-types with other PI3K alterations ===")
mut = json.loads((DL / "muts_pc.json").read_text()); seq = {s[:12] for s in json.loads((DL / "seq_pc.json").read_text())["sampleIds"]}
alt = {g: {m["patientId"] for m in mut if m["entrezGeneId"] == e and m["mutationType"] != "Silent"} for e, g in [(5728, "PTEN"), (207, "AKT1")]}
other = np.array([(p in alt["PTEN"]) or (p in alt["AKT1"]) for p in ids])
wt = (t == 0) & np.array([p in seq for p in ids])
print(f"   PIK3CA-WT with PTEN/AKT1 mutation: {(wt & other).sum()} / {wt.sum()}")
print(f"   MIL score, WT+PTEN/AKT1 vs WT-none: AUC {roc_auc_score(other[wt], mil[wt]):.3f}   (0.5 = no difference)")
for g in ["LumA", "LumB", "Her2", "Basal"]:
    k = wt & (sub == g).values
    if (k & other).sum() >= 3:
        print(f"      inside {g}: n_other={(k & other).sum()}  AUC {roc_auc_score(other[k], mil[k]):.3f}")
print("   PTEN/AKT1 mutants by subtype:", pd.Series(sub.values[wt & other]).value_counts().to_dict())
q = np.quantile(mil[wt], 0.8)
hi = wt & (mil >= q)
print(f"   top-20% scored WT tumours: LumA {np.mean(sub.values[hi]=='LumA'):.0%}, lobular {np.mean(hist.values[hi]=='lobular'):.0%}, PTEN/AKT1 {other[hi].mean():.0%}  (all WT: LumA {np.mean(sub.values[wt]=='LumA'):.0%}, lobular {np.mean(hist.values[wt]=='lobular'):.0%}, PTEN/AKT1 {other[wt].mean():.0%})")

print("\n=== T3 'SILENT' MUTANTS: where are the mutants the model misses? ===")
m_ = t == 1; lo = m_ & (mil <= np.quantile(mil[m_], 0.25)); hi_ = m_ & (mil >= np.quantile(mil[m_], 0.75))
for nm, k in [("all mutants", m_), ("lowest-scored 25% of mutants", lo), ("highest-scored 25% of mutants", hi_)]:
    vc = pd.Series(sub.values[k]).value_counts(normalize=True)
    print(f"   {nm:30s} LumA {vc.get('LumA',0):.0%} LumB {vc.get('LumB',0):.0%} Her2 {vc.get('Her2',0):.0%} Basal {vc.get('Basal',0):.0%} | lobular {np.mean(hist.values[k]=='lobular'):.0%}")

print("\n=== T4 SITE SHIFT: random 10-fold vs hospital-grouped 10-fold (same mean-pool model) ===")
rnd = np.array(["r%d" % i for i in np.zeros(len(ids), int)], dtype=object)
targets = {"PIK3CA": t.astype(float), "ER": proxies["trained on ER+ vs ER-"], "LumA": proxies["trained on LumA vs rest (PAM50)"],
           "lobular": proxies["trained on lobular vs ductal"]}
for k, y in targets.items():
    ok = ~np.isnan(y); yy = y[ok].astype(int)
    r = np.full(len(ids), "", dtype=object)
    for i, (_, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(X[ok], yy)):
        r[np.where(ok)[0][te]] = f"r{i}"
    s_site = oof_scores(y, folds); s_rnd = oof_scores(y, r)
    a1, a2 = roc_auc_score(yy, s_rnd[ok]), roc_auc_score(yy, s_site[ok])
    # per-site AUC spread (sites with >=5 per class)
    per = []
    for st in np.unique(o.site.values[ok]):
        kk = o.site.values[ok] == st
        if yy[kk].sum() >= 5 and (1 - yy[kk]).sum() >= 5:
            per.append(roc_auc_score(yy[kk], s_site[ok][kk]))
    print(f"   {k:8s} random {a1:.3f}  site-grouped {a2:.3f}  drop {a1-a2:+.3f}  | per-site AUC min {min(per):.2f} median {np.median(per):.2f} max {max(per):.2f} ({len(per)} sites)")

print("\n=== T5 PHENOTYPE-ONLY CEILING (in-sample; perfect knowledge of the stratum) ===")
for nm, strata in [("PAM50", sub.fillna("NA").values), ("PAM50 x histology", (sub.fillna("NA") + "|" + hist.fillna("NA")).values),
                   ("PAM50 x histology x ER", (sub.fillna("NA") + "|" + hist.fillna("NA") + "|" + er.fillna("NA")).values)]:
    prev = pd.Series(t).groupby(strata).transform("mean").values
    print(f"   score = PIK3CA rate of the patient's {nm:24s} -> AUC {roc_auc_score(t, prev):.3f}")
