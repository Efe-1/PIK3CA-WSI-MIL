"""(A) What does the PIK3CA model learn?  (B) Which targets are visible on H&E ("signal = X")?"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "data" / "tcga_brca" / "cbioportal"  # cBioPortal BRCA mutations (PanCancer Atlas)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from pik3ca_wsi_mil.metrics import paired_delta_auc, bootstrap_auc_ci
from clinical_fusion import clinical_table, design

warnings.filterwarnings("ignore")
clin = clinical_table(ROOT / "data" / "tcga_brca")
pc = json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json").read_text(encoding="utf-8"))
pcs = json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_SAMPLE.json").read_text(encoding="utf-8"))
P = pd.DataFrame(pc).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
S = pd.DataFrame(pcs).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
pam = P["SUBTYPE"].str.replace("BRCA_", "")

# OOF of the H-optimus MIL model (site-grouped 10-fold)
run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
o = pd.read_csv(run / "oof_predictions.csv").groupby("patient_id").agg(
    t=("target", "first"), p=("probability", "mean"), fold=("fold", "first"))
ids = o.index
t = o.t.values
img = np.log(o.p / (1 - o.p)).values
c = clin.reindex(ids)
sub = pam.reindex(ids).fillna("missing")
hist = c["histology"].fillna("missing")


def onehot(s, ref_levels):
    return np.stack([(s == lv).to_numpy() for lv in ref_levels], 1).astype(float)


def cv_logit(X, y, folds, C=0.5):
    out = np.full(len(y), np.nan)
    for f in np.unique(folds):
        te = folds == f
        tr = ~te
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1]
    return out


folds = o.fold.values
Xpam = onehot(sub, ["LumA", "LumB", "Her2", "Basal", "Normal"])
Xhist = onehot(hist, ["lobular", "ductal", "mixed"])
Xclin = design(clin, list(ids), c)
print("========== (A) WHAT DOES THE PIK3CA MODEL LEARN?  n =", len(t), " MUT =", t.sum())
print(f"image (H-optimus MIL)         AUC {roc_auc_score(t, img):.3f}")
res = {}
for name, X in {"PAM50 only": Xpam, "histology only": Xhist, "PAM50+histology": np.hstack([Xpam, Xhist]),
                "routine clinical (ER/PR/HER2,hist,pT,age)": Xclin,
                "all known (clinical+PAM50)": np.hstack([Xclin, Xpam])}.items():
    res[name] = cv_logit(X, t, folds)
    print(f"{name:40s} AUC {roc_auc_score(t, res[name]):.3f}")
known = np.hstack([Xclin, Xpam])
res["known+image"] = cv_logit(np.hstack([known, img[:, None]]), t, folds)
print(f"{'all known + image':40s} AUC {roc_auc_score(t, res['known+image']):.3f}",
      paired_delta_auc(t, res["known+image"], res["all known (clinical+PAM50)"]))

print("\n-- does the PIK3CA score recognise the subtype/histology? (AUC of the image score)")
for lab, mask in {"LumA vs rest": sub == "LumA", "Basal vs rest (inverse)": sub == "Basal",
                  "lobular vs ductal": hist == "lobular", "ER+ vs ER-": c.ER == "Positive"}.items():
    keep = (hist.isin(["lobular", "ductal"])).values if "lobular" in lab else (sub != "missing").values if "Lum" in lab or "Basal" in lab else c.ER.isin(["Positive", "Negative"]).values
    y = mask.values[keep].astype(int)
    print(f"   {lab:26s} AUC {roc_auc_score(y, img[keep]):.3f}")

print("\n-- PIK3CA rate and image AUC inside each group")
for g in ["LumA", "LumB", "Her2", "Basal", "Normal"]:
    k = (sub == g).values
    a = roc_auc_score(t[k], img[k]) if 0 < t[k].sum() < k.sum() else float("nan")
    print(f"   PAM50 {g:7s} n={k.sum():4d} MUT%={t[k].mean():.2f}  image AUC {a:.3f}  CI {bootstrap_auc_ci(t[k], img[k]) if k.sum()>30 else ''}")
for g in ["ductal", "lobular"]:
    k = (hist == g).values
    print(f"   {g:13s} n={k.sum():4d} MUT%={t[k].mean():.2f}  image AUC {roc_auc_score(t[k], img[k]):.3f}")
k = ((sub == "LumA") & (hist == "ductal")).values
print(f"   LumA & ductal n={k.sum()} MUT%={t[k].mean():.2f} image AUC {roc_auc_score(t[k], img[k]):.3f}")
# pooled within-stratum AUC (pairs only compared inside the same PAM50 x histology stratum)
num = den = 0.0
strata = (sub + "|" + hist).values
for s_ in np.unique(strata):
    k = strata == s_
    pos, neg = img[k][t[k] == 1], img[k][t[k] == 0]
    if len(pos) and len(neg):
        num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        den += len(pos) * len(neg)
print(f"   stratified AUC (within PAM50 x histology) = {num/den:.3f}")
print(f"   stratified AUC of the 'all known' model     = ", end="")
num = den = 0.0
for s_ in np.unique(strata):
    k = strata == s_
    pos, neg = res['all known (clinical+PAM50)'][k][t[k] == 1], res['all known (clinical+PAM50)'][k][t[k] == 0]
    if len(pos) and len(neg):
        num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum(); den += len(pos) * len(neg)
print(f"{num/den:.3f}")

# ---------------- (B) signal = X scan with mean-pooled H-optimus features ----------------
print("\n========== (B) WHICH TARGETS ARE VISIBLE?  (mean-pooled H-optimus + logistic regression, same site-grouped folds)")
F = np.load(ROOT / "data/tcga_brca/meanpool_hoptimus.npz")
fids = [i for i in ids if i in F.files]
X = np.stack([F[i] for i in fids])
fold_of = o.fold.reindex(fids).values
cc = clin.reindex(fids)
ss = pam.reindex(fids)
mut = json.loads((DL / "muts_pc.json").read_text())
seq = {s[:12] for s in json.loads((DL / "seq_pc.json").read_text())["sampleIds"]}
genes = {7157: "TP53", 999: "CDH1", 2625: "GATA3", 4214: "MAP3K1", 207: "AKT1", 5728: "PTEN", 58508: "KMT2C", 6416: "MAP2K4", 5290: "PIK3CA(pancan)"}
M = {g: {m["patientId"] for m in mut if m["entrezGeneId"] == e and m["mutationType"] != "Silent"} for e, g in genes.items()}


def num(col, src):
    return pd.to_numeric(src[col].reindex(fids), errors="coerce")


targets = {}
targets["ER status (IHC)"] = cc.ER.map({"Positive": 1, "Negative": 0})
targets["PR status (IHC)"] = cc.PR.map({"Positive": 1, "Negative": 0})
targets["HER2 status (IHC)"] = cc.HER2.map({"Positive": 1, "Negative": 0})
targets["Lobular vs ductal"] = cc.histology.map({"lobular": 1, "ductal": 0})
targets["PAM50 Basal vs rest"] = ss.map(lambda v: np.nan if pd.isna(v) else int(v == "Basal"))
targets["PAM50 LumA vs rest"] = ss.map(lambda v: np.nan if pd.isna(v) else int(v == "LumA"))
targets["PAM50 LumA vs LumB"] = ss.map({"LumA": 0, "LumB": 1})
targets["PAM50 Her2-enriched vs rest"] = ss.map(lambda v: np.nan if pd.isna(v) else int(v == "Her2"))
for g in ["TP53", "CDH1", "GATA3", "MAP3K1", "PTEN", "KMT2C", "MAP2K4", "PIK3CA(pancan)"]:
    targets[f"{g} mutation"] = pd.Series([int(p in M[g]) if p in seq else np.nan for p in fids], index=fids)
comp = pd.Series([int(p in M["PIK3CA(pancan)"] or p in M["AKT1"] or p in M["PTEN"]) if p in seq else np.nan for p in fids], index=fids)
targets["PI3K composite (PIK3CA|AKT1|PTEN)"] = comp
for col, src, nm in [("FRACTION_GENOME_ALTERED", S, "Genome instability (FGA) high"), ("ANEUPLOIDY_SCORE", S, "Aneuploidy high"),
                     ("TMB_NONSYNONYMOUS", S, "Mutation burden (TMB) high"), ("BUFFA_HYPOXIA_SCORE", P, "Hypoxia score high")]:
    v = num(col, src)
    targets[nm] = (v > v.median()).astype(float).where(v.notna())
targets["Lymph node positive (N+)"] = P["PATH_N_STAGE"].reindex(fids).map(lambda v: np.nan if pd.isna(v) or "NX" in str(v) else int(not str(v).startswith("N0")))
targets["Tumour size T3-4 vs T1-2"] = P["PATH_T_STAGE"].reindex(fids).map(lambda v: np.nan if pd.isna(v) or "TX" in str(v) else int(str(v)[:2] in ("T3", "T4")))

rows = []
for name, y in targets.items():
    y = y.reindex(fids)
    k = y.notna().values
    yy = y.values[k].astype(int)
    if yy.sum() < 15 or (len(yy) - yy.sum()) < 15:
        print(f"   skip {name}: n_pos={yy.sum()}")
        continue
    p = np.full(k.sum(), np.nan)
    Xk, fk = X[k], fold_of[k]
    for f in np.unique(fk):
        te = fk == f
        m = make_pipeline(StandardScaler(), PCA(128, random_state=0), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")).fit(Xk[~te], yy[~te])
        p[te] = m.predict_proba(Xk[te])[:, 1]
    a = roc_auc_score(yy, p)
    lo, hi = bootstrap_auc_ci(yy, p)
    rows.append((name, k.sum(), int(yy.sum()), a, lo, hi))
rows.sort(key=lambda r: -r[3])
print(f"   {'target':38s} {'n':>5s} {'pos':>5s}  AUC   95% CI")
for r in rows:
    print(f"   {r[0]:38s} {r[1]:5d} {r[2]:5d}  {r[3]:.3f} ({r[4]:.3f}-{r[5]:.3f})")
pd.DataFrame(rows, columns=["target", "n", "pos", "auc", "lo", "hi"]).to_csv(ROOT / "reports" / "signal_scan.csv", index=False)
