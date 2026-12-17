"""Request #19A: part (A) of what_model_learns.py with SINGLE-SEED MIL scores instead of the 3-seed ensemble.

Same model run (runs/tcga/sitecv10/*_tcga_hoptimus, hospital-grouped 10 folds), same phenotype variables, same
logistic models (C = 0.5, standardized, the same 10 folds). Each seed's OOF logit is analysed on its own; the main
value is the mean of the three single-seed values; the ensemble (mean probability, as in what_model_learns.py) is
the last column, for the supplement only.
CIs: patient bootstrap (2,000) of the seed-mean value (within-group AUCs: bootstrap inside the group).
Output: reports/what_model_learns_seeds.csv -> paper/01_bulgular/tek_tohum_skor_analizi.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from clinical_fusion import clinical_table, design  # noqa: E402
from what_model_learns_helpers import cv_logit, onehot  # noqa: E402

warnings.filterwarnings("ignore")
NB = 2000
rng = np.random.default_rng(0)

clin = clinical_table(ROOT / "data" / "tcga_brca")
pc = json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json").read_text(encoding="utf-8"))
P = pd.DataFrame(pc).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
pam = P["SUBTYPE"].str.replace("BRCA_", "")
run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
O = pd.read_csv(run / "oof_predictions.csv")
prob = O.pivot_table(index="patient_id", columns="seed", values="probability")
meta = O.groupby("patient_id").agg(t=("target", "first"), fold=("fold", "first"))
ids = prob.index
t = meta.t.reindex(ids).values
folds = meta.fold.reindex(ids).values
scores = {str(s): np.log(prob[s] / (1 - prob[s])).values for s in prob.columns}
pe = prob.mean(1)
ens = np.log(pe / (1 - pe)).values
seeds = list(scores)
c = clin.reindex(ids)
sub = pam.reindex(ids).fillna("missing")
hist = c["histology"].fillna("missing")
known = np.hstack([design(clin, list(ids), c), onehot(sub, ["LumA", "LumB", "Her2", "Basal", "Normal"])])
known_oof = cv_logit(known, t, folds)


def auc_task(y, s, keep):
    return roc_auc_score(y[keep], s[keep])


tasks = {}
tasks["PIK3CA (whole cohort)"] = (t, np.ones(len(t), bool))
keep = (sub != "missing").values
tasks["Luminal A vs rest"] = ((sub == "LumA").values.astype(int), keep)
tasks["ER+ vs ER-"] = ((c.ER == "Positive").values.astype(int), c.ER.isin(["Positive", "Negative"]).values)
tasks["lobular vs ductal"] = ((hist == "lobular").values.astype(int), hist.isin(["lobular", "ductal"]).values)
tasks["PIK3CA within Luminal A"] = (t, (sub == "LumA").values)
tasks["PIK3CA within lobular"] = (t, (hist == "lobular").values)
tasks["PIK3CA within ductal"] = (t, (hist == "ductal").values)
tasks["PIK3CA within Luminal A x ductal"] = (t, ((sub == "LumA") & (hist == "ductal")).values)
strata = (sub + "|" + hist).values


def strat_auc(y, s, idx):
    num = den = 0.0
    for v in np.unique(strata[idx]):
        k = idx[strata[idx] == v]
        pos, neg = s[k][y[k] == 1], s[k][y[k] == 0]
        if len(pos) and len(neg):
            num += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
            den += len(pos) * len(neg)
    return num / den


rows = []
for name, (y, k) in tasks.items():
    idx = np.where(k)[0]
    per = [roc_auc_score(y[idx], scores[s][idx]) for s in seeds]
    bs = []
    for _ in range(NB):
        b = rng.choice(idx, len(idx))
        if 0 < y[b].sum() < len(b):
            bs.append(np.mean([roc_auc_score(y[b], scores[s][b]) for s in seeds]))
    rows.append({"quantity": name, "n": len(idx), "n_pos": int(y[idx].sum()), "seed_mean": np.mean(per),
                 "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                 "seeds": " / ".join(f"{v:.3f}" for v in per), "ensemble": roc_auc_score(y[idx], ens[idx])})
idx = np.arange(len(t))
per = [strat_auc(t, scores[s], idx) for s in seeds]
bs = [np.mean([strat_auc(t, scores[s], b) for s in seeds]) for b in (rng.choice(idx, len(idx)) for _ in range(NB))]
rows.append({"quantity": "PIK3CA within PAM50 x histology (pair-weighted)", "n": len(t), "n_pos": int(t.sum()),
             "seed_mean": np.mean(per), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
             "seeds": " / ".join(f"{v:.3f}" for v in per), "ensemble": strat_auc(t, ens, idx)})
# clinical + PAM50 ("all known") with and without the image score
comb = {s: cv_logit(np.hstack([known, scores[s][:, None]]), t, folds) for s in seeds}
comb_e = cv_logit(np.hstack([known, ens[:, None]]), t, folds)
per = [roc_auc_score(t, comb[s]) - roc_auc_score(t, known_oof) for s in seeds]
bs = []
for _ in range(NB):
    b = rng.choice(idx, len(idx))
    base = roc_auc_score(t[b], known_oof[b])
    bs.append(np.mean([roc_auc_score(t[b], comb[s][b]) for s in seeds]) - base)
bs = np.array(bs)
rows.append({"quantity": "clinical + PAM50: AUC without image", "n": len(t), "n_pos": int(t.sum()),
             "seed_mean": roc_auc_score(t, known_oof), "ci_lo": np.nan, "ci_hi": np.nan, "seeds": "",
             "ensemble": roc_auc_score(t, known_oof)})
rows.append({"quantity": "clinical + PAM50: AUC added by the image score", "n": len(t), "n_pos": int(t.sum()),
             "seed_mean": np.mean(per), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
             "seeds": " / ".join(f"{v:+.3f}" for v in per), "ensemble": roc_auc_score(t, comb_e) - roc_auc_score(t, known_oof),
             "p_one_sided_le0": float((bs <= 0).mean())})
T = pd.DataFrame(rows)
T.to_csv(ROOT / "reports" / "what_model_learns_seeds.csv", index=False)
pd.set_option("display.width", 200)
print(f"run {run.name}; seeds {seeds}")
print(T.round(3).to_string(index=False))
