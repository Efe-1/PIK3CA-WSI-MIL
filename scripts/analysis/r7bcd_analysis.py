"""Request #7, parts b-d (PIK3CA "double stitch"). No training: reads the finished runs.

7b  MIL trained and tested only inside Luminal A (424) and Luminal A x ductal (279), hospital-grouped 10 folds,
    3 seeds. Output: within-group PIK3CA AUC; main value = mean of the 3 single-seed AUCs, CI = patient bootstrap
    (2,000) of the seed mean (researcher decision: no ensemble in the main text; ensemble AUC in its own column).
7c  Proxy MILs trained on "Luminal A?", "lobular?" and "ER+?" (same folds, 3 seeds). Their OOF scores are scored
    on the real PIK3CA label (patients with a PIK3CA label in the main cohort).
7d  (i) Incremental value: OOF real-MIL logit + phenotype (PAM50, histology ductal/lobular/other, ER, age,
    AJCC stage) in a logistic regression vs phenotype only, same 10 folds (C = 0.5, standardized), per seed;
    paired bootstrap of the seed-mean delta AUC.
    (ii) TOST equivalence of the real MIL vs the Luminal A proxy MIL on PIK3CA AUC, margin +-0.03: equivalent if
    the 90% paired-bootstrap CI of (real - proxy) lies inside (-0.03, +0.03). Same patients, seed means.
Both feature extractors (H-optimus-0, Phikon). Pre-stated rule (ANALIZ_ISTEKLERI #7): "residual signal small" if
7a difference <= 0.03 AND 7d delta-AUC upper CI < 0.05; 7b: if Luminal A lower CI > 0.55 -> "measurable but small
signal within the subtype".
Outputs: reports/r7/r7bcd_*.csv -> paper/01_bulgular/pik3ca_ciftdikis_r7b.csv, _r7c.csv, _r7d.csv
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
from clinical_fusion import clinical_table  # noqa: E402
from what_model_learns_helpers import cv_logit, onehot  # noqa: E402

warnings.filterwarnings("ignore")
NB = 2000
OUT = ROOT / "reports" / "r7"
REAL = {"hoptimus": "runs/tcga/sitecv10/20261209-235043_tcga_hoptimus",
        "phikon": "runs/tcga/sitecv10/20261208-210722_tcga_phikon"}


def run_dir(group, name):
    c = [p for p in (ROOT / "runs/tcga" / group).glob(f"*_{name}") if "INCOMPLETE" not in p.name]
    return sorted(c)[-1]


def load(path):
    o = pd.read_csv(ROOT / path / "oof_predictions.csv") if isinstance(path, str) else pd.read_csv(path / "oof_predictions.csv")
    prob = o.pivot_table(index="patient_id", columns="seed", values="probability")
    meta = o.groupby("patient_id").agg(t=("target", "first"), fold=("fold", "first"))
    return prob, meta


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def seed_auc(y, prob, rng):
    """seed-mean AUC, its bootstrap CI, per-seed values, ensemble AUC"""
    per = [roc_auc_score(y, prob[s]) for s in prob.columns]
    idx = np.arange(len(y))
    bs = []
    for _ in range(NB):
        b = rng.choice(idx, len(idx))
        if 0 < y[b].sum() < len(b):
            bs.append(np.mean([roc_auc_score(y[b], prob[s].values[b]) for s in prob.columns]))
    return {"auc_seed_mean": np.mean(per), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
            "seeds": " / ".join(f"{v:.3f}" for v in per), "auc_ensemble": roc_auc_score(y, prob.mean(1))}


def phenotype(ids):
    pc = json.loads((ROOT / "data/tcga_brca/clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json").read_text(encoding="utf-8"))
    P = pd.DataFrame(pc).pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    clin = clinical_table(ROOT / "data" / "tcga_brca").reindex(ids)
    pam = P["SUBTYPE"].str.replace("BRCA_", "").reindex(ids).fillna("missing")
    hist = clin["histology"].fillna("missing")
    hist3 = hist.where(hist.isin(["ductal", "lobular"]), "other")
    er = clin["ER"].fillna("missing")
    stage = P["AJCC_PATHOLOGIC_TUMOR_STAGE"].reindex(ids).fillna("missing").str.extract(r"STAGE (IV|III|II|I|X)")[0].fillna("missing")
    age = pd.to_numeric(P["AGE"].reindex(ids), errors="coerce")
    age = age.fillna(age.median()).to_numpy()[:, None]
    X = np.hstack([age, onehot(pam, ["LumB", "Her2", "Basal", "Normal", "missing"]),
                   onehot(hist3, ["lobular", "other"]), onehot(er, ["Negative", "missing", "Indeterminate"]),
                   onehot(stage, ["II", "III", "IV", "X", "missing"])])
    return X[:, X.std(0) > 0], pam, hist3


def main():
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    R7B, R7C, R7D = [], [], []
    for model, real_path in REAL.items():
        prob, meta = load(real_path)
        ids = prob.index
        y = meta.t.reindex(ids).values
        folds = meta.fold.reindex(ids).values
        # --- 7b
        for sub in ("luma", "luma_duct"):
            p, m = load(run_dir("r7b_subgroup", f"r7b_{sub}_{model}"))
            yy = m.t.reindex(p.index).values
            # real whole-cohort model restricted to the same patients, for comparison
            pr = prob.reindex(p.index)
            R7B.append({"model": model, "subgroup": {"luma": "Luminal A", "luma_duct": "Luminal A x ductal"}[sub],
                        "n": len(yy), "n_mut": int(yy.sum()), "trained_inside": "yes", **seed_auc(yy, p, rng),
                        "whole_cohort_model_same_patients": np.mean([roc_auc_score(yy, pr[s]) for s in pr.columns])})
        # --- 7c
        proxies = {}
        for px in ("luma", "lobular", "er"):
            p, m = load(run_dir("r7c_proxy", f"r7c_{px}_{model}"))
            common = p.index.intersection(ids)
            yy = meta.t.reindex(common).values
            own = m.t.reindex(p.index).values
            proxies[px] = p
            R7C.append({"model": model, "proxy": {"luma": "Luminal A", "lobular": "lobular", "er": "ER+"}[px],
                        "n_pik3ca": len(common), "n_mut": int(yy.sum()),
                        "proxy_auc_on_own_target": np.mean([roc_auc_score(own, p[s]) for s in p.columns]),
                        **{f"pik3ca_{k}": v for k, v in seed_auc(yy, p.reindex(common), rng).items()},
                        "real_mil_same_patients": np.mean([roc_auc_score(yy, prob.reindex(common)[s]) for s in prob.columns])})
        # --- 7d (i): increment over phenotype
        X, pam, hist3 = phenotype(ids)
        base = cv_logit(X, y, folds)
        seeds = list(prob.columns)
        comb = {s: cv_logit(np.hstack([X, logit(prob[s].values)[:, None]]), y, folds) for s in seeds}
        comb_e = cv_logit(np.hstack([X, logit(prob.mean(1).values)[:, None]]), y, folds)
        per = [roc_auc_score(y, comb[s]) - roc_auc_score(y, base) for s in seeds]
        idx = np.arange(len(y))
        bs = []
        for _ in range(NB):
            b = rng.choice(idx, len(idx))
            bs.append(np.mean([roc_auc_score(y[b], comb[s][b]) for s in seeds]) - roc_auc_score(y[b], base[b]))
        bs = np.array(bs)
        R7D.append({"model": model, "test": "increment over phenotype (PAM50, histology, ER, age, stage)", "n": len(y),
                    "phenotype_only_auc": roc_auc_score(y, base),
                    "phenotype_plus_image_auc": np.mean([roc_auc_score(y, comb[s]) for s in seeds]),
                    "estimate": np.mean(per), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                    "ci90_lo": np.nan, "ci90_hi": np.nan, "p_one_sided_le0": float((bs <= 0).mean()),
                    "seeds": " / ".join(f"{v:+.3f}" for v in per),
                    "ensemble": roc_auc_score(y, comb_e) - roc_auc_score(y, base)})
        # --- 7d (ii): TOST real MIL vs Luminal A proxy MIL on PIK3CA
        lp = proxies["luma"].reindex(ids)
        k = lp.notna().all(1).values
        yk, rk, lk = y[k], prob.values[k], lp.values[k]
        d0 = np.mean([roc_auc_score(yk, rk[:, i]) for i in range(rk.shape[1])]) - np.mean([roc_auc_score(yk, lk[:, i]) for i in range(lk.shape[1])])
        idx = np.arange(len(yk))
        bs = []
        for _ in range(NB):
            b = rng.choice(idx, len(idx))
            bs.append(np.mean([roc_auc_score(yk[b], rk[b, i]) for i in range(rk.shape[1])])
                      - np.mean([roc_auc_score(yk[b], lk[b, i]) for i in range(lk.shape[1])]))
        bs = np.array(bs)
        lo90, hi90 = np.percentile(bs, [5, 95])
        R7D.append({"model": model, "test": "TOST: real MIL - Luminal A proxy MIL (PIK3CA AUC), margin 0.03", "n": int(k.sum()),
                    "estimate": d0, "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                    "ci90_lo": lo90, "ci90_hi": hi90, "equivalent_within_0.03": bool(lo90 > -0.03 and hi90 < 0.03),
                    "p_tost": float(max((bs <= -0.03).mean(), (bs >= 0.03).mean()))})
    B, C, D = pd.DataFrame(R7B), pd.DataFrame(R7C), pd.DataFrame(R7D)
    B["rule_7b_lower_ci_gt_0.55"] = B.ci_lo > 0.55
    B.to_csv(OUT / "r7bcd_7b.csv", index=False)
    C.to_csv(OUT / "r7bcd_7c.csv", index=False)
    D.to_csv(OUT / "r7bcd_7d.csv", index=False)
    pd.set_option("display.width", 250)
    for n, T in (("7b", B), ("7c", C), ("7d", D)):
        print(f"\n== {n}\n", T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
