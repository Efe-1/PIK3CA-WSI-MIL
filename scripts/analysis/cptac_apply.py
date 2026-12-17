"""CODE_MESAJI_v02b A4-A7: external test of the saved TCGA H-optimus MIL models on CPTAC-BRCA (no retraining).

Models: real PIK3CA MIL (runs/tcga/sitecv10/..._tcga_hoptimus) and Luminal A proxy MIL (#7c, runs/tcga/r7c_proxy/
..._r7c_luma_hoptimus); every saved member (10 folds x 3 seeds) is applied to each CPTAC patient's bag (all patches
of all its slides) and averaged (main value). The single-seed mean AUC (mean over seeds of the AUC of that seed's
10-fold average) is also reported.
Labels: PIK3CA from Patho-Bench cptac_brca/PIK3CA_mutation; PAM50 from cBioPortal brca_cptac_2020; histology from
GDC CPTAC-2 diagnoses.primary_diagnosis, mapped to the TCGA categories (map below).
Ceiling: L2 LR (C=0.3) on PAM50 x histology (one-hot + full cell) fitted on all 943 TCGA patients, applied to CPTAC.
Increment: standardised LR (C=0.5) on phenotype + MIL logit fitted on TCGA (OOF logit of the 3-seed mean), applied to
CPTAC: AUC(phenotype + score) - AUC(phenotype).
CIs: CPTAC patient bootstrap 2,000 (paired). Rule (pre-specified, CODE_MESAJI_v02 2.3): proxy - real CI contains 0
or the difference favours the proxy -> "kestirme dis kohortta da suruyor"; otherwise report as is.
Output: reports/cptac/cptac_external.csv, cptac_patients.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from breast_ceiling_oof import load_cohort  # noqa: E402
from pik3ca_wsi_mil.ensemble import RunEnsemble  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "cptac"
OUT.mkdir(parents=True, exist_ok=True)
NB = 2000
RUNS = {"real": ROOT / "runs/tcga/sitecv10/20261209-235043_tcga_hoptimus",
        "proxy_LumA": ROOT / "runs/tcga/r7c_proxy/20261214-024452_r7c_luma_hoptimus"}
HIST = {"Infiltrating duct carcinoma, NOS": "ductal", "Infiltrating lobular carcinoma, NOS": "lobular",
        "Infiltrating duct and lobular carcinoma": "mixed", "Mucinous carcinoma": "Mucinous Carcinoma",
        "Infiltrating duct and mucinous carcinoma": "Other, specify",
        "Intraductal papillary carcinoma": "Other, specify", "Adenocarcinoma, NOS": "Infiltrating Carcinoma NOS"}


def cptac_table():
    lab = pd.read_csv(ROOT / "data/external/pathobench/cptac_brca/PIK3CA_mutation/k=all.tsv", sep="\t")
    y = lab.groupby("case_id").PIK3CA_mutation.first()
    S = pd.DataFrame(json.loads((ROOT / "data/external/cptac_brca_cbio/SAMPLE.json").read_text(encoding="utf-8")))
    pam = S[S.clinicalAttributeId == "PAM50"].groupby("patientId").value.first().replace({"Normal-like": "Normal"})
    pam.index = [i[1:] if i.startswith("X") else i for i in pam.index]  # cBioPortal prefixes ids starting with a digit by "X"
    dx = pd.read_csv(ROOT / "data/external/cptac_brca_cbio/gdc_diagnoses.csv").set_index("case_id").dx
    t = pd.DataFrame({"t": y, "pam50": pam.reindex(y.index).fillna("NA"),
                      "histology": dx.reindex(y.index).map(HIST).fillna("NA")})
    return t


def bags(case_ids):
    info = pd.read_csv(ROOT / "data/external/cptac_brca_lib/slide_info.csv")
    fdir = ROOT / "data/external/cptac_brca_lib/features/hoptimus"
    out = {}
    for c in case_ids:
        parts = [np.load(fdir / f"{s}.npy").astype(np.float32) for s in info[info.case_id == c].slide_id
                 if (fdir / f"{s}.npy").exists()]
        if parts:
            out[c] = np.concatenate(parts)
    return out


def predict(run, B):
    ens = RunEnsemble(run)
    names = sorted(p.stem for p in (run / "models").glob("seed*_fold_*.pth"))
    rows = {}
    for c, x in B.items():
        _, _, probs = ens.predict(x)
        rows[c] = dict(zip(names, probs))
    P = pd.DataFrame(rows).T
    seeds = sorted({n.split("_")[0] for n in P.columns})
    return P.mean(1), {s: P[[n for n in P.columns if n.startswith(s + "_")]].mean(1) for s in seeds}


def design(df, cols):
    parts = [pd.get_dummies(df[c], prefix=c, dtype=float) for c in cols]
    parts.append(pd.get_dummies(df[cols].agg("|".join, axis=1), prefix="cell", dtype=float))
    return pd.concat(parts, axis=1)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    C = cptac_table()
    B = bags(C.index)
    C = C.loc[list(B)]
    print(f"CPTAC patients with features: {len(C)}, PIK3CA mutant {int(C.t.sum())}; "
          f"histology {C.histology.value_counts().to_dict()}; PAM50 {C.pam50.value_counts().to_dict()}")
    sc, seed_sc = {}, {}
    for k, run in RUNS.items():
        sc[k], seed_sc[k] = predict(run, B)
    # TCGA side: phenotype + OOF score of the real model
    T, _, _ = load_cohort()
    both = pd.concat([T[["pam50", "histology"]].assign(src="tcga"), C[["pam50", "histology"]].assign(src="cptac")])
    X = design(both, ["pam50", "histology"])
    Xt, Xc = X[both.src.values == "tcga"].values, X[both.src.values == "cptac"].values
    yt, yc = T.t.values.astype(int), C.t.values.astype(int)
    ceil_c = LogisticRegression(C=0.3, max_iter=3000).fit(Xt, yt).predict_proba(Xc)[:, 1]
    st = np.c_[Xt, logit(T.p.values)]
    sc_c = np.c_[Xc, logit(sc["real"].reindex(C.index).values)]
    base_m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(Xt, yt)
    comb_m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(st, yt)
    base_c, comb_c = base_m.predict_proba(Xc)[:, 1], comb_m.predict_proba(sc_c)[:, 1]
    real, prox = sc["real"].reindex(C.index).values, sc["proxy_LumA"].reindex(C.index).values
    luma = (C.pam50 == "LumA").values

    def stats(idx):
        r = {"real": roc_auc_score(yc[idx], real[idx]), "proxy": roc_auc_score(yc[idx], prox[idx]),
             "ceiling": roc_auc_score(yc[idx], ceil_c[idx]),
             "increment": roc_auc_score(yc[idx], comb_c[idx]) - roc_auc_score(yc[idx], base_c[idx])}
        r["proxy_minus_real"] = r["proxy"] - r["real"]
        r["real_minus_ceiling"] = r["real"] - r["ceiling"]
        lm = idx[luma[idx]]
        r["real_in_LumA"] = roc_auc_score(yc[lm], real[lm]) if 0 < yc[lm].sum() < len(lm) else np.nan
        r["proxy_in_LumA"] = roc_auc_score(yc[lm], prox[lm]) if 0 < yc[lm].sum() < len(lm) else np.nan
        return r

    idx = np.arange(len(yc))
    est = stats(idx)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(NB):
        b = rng.choice(idx, len(idx))
        if yc[b].min() == yc[b].max() or yc[b[luma[b]]].min() == yc[b[luma[b]]].max():
            continue
        bs.append(stats(b))
    bs = pd.DataFrame(bs)
    rows = [{"quantity": k, "estimate": v, "ci_lo": bs[k].quantile(0.025), "ci_hi": bs[k].quantile(0.975),
             "n": len(yc) if "LumA" not in k else int(luma.sum()),
             "n_mut": int(yc.sum()) if "LumA" not in k else int(yc[luma].sum())} for k, v in est.items()]
    for k in seed_sc:  # single-seed mean AUC
        per = [roc_auc_score(yc, seed_sc[k][s].reindex(C.index).values) for s in seed_sc[k]]
        rows.append({"quantity": f"{'real' if k == 'real' else 'proxy'}_single_seed_mean", "estimate": np.mean(per),
                     "ci_lo": np.nan, "ci_hi": np.nan, "n": len(yc), "n_mut": int(yc.sum()),
                     "seeds": " / ".join(f"{v:.3f}" for v in per)})
    R = pd.DataFrame(rows)
    pmr = R.set_index("quantity").loc["proxy_minus_real"]
    verdict = ("kestirme dis kohortta da suruyor" if (pmr.ci_lo <= 0 <= pmr.ci_hi) or pmr.estimate > 0
               else "kural saglanmadi: gercek model vekilden anlamli iyi")
    R["verdict"] = verdict
    R.to_csv(OUT / "cptac_external.csv", index=False)
    pd.DataFrame({"t": yc, "pam50": C.pam50, "histology": C.histology, "real": real, "proxy_LumA": prox,
                  "ceiling": ceil_c, "phen": base_c, "phen_plus_score": comb_c}, index=C.index
                 ).to_csv(OUT / "cptac_patients.csv")
    print(R.round(3).to_string(index=False))
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
