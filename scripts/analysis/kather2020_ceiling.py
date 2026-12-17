"""Request #4: Kather et al. 2020 (Nature Cancer) published image AUCs vs the v4 phenotype-only ceiling.

    .venv\\Scripts\\python.exe scripts/analysis/kather2020_ceiling.py

Input : data/external/kather2020/MOESM4.xlsx = "Source Data Fig. 2" (s43018-020-0087-6): per TCGA project and gene,
        "any mutation" AUROC (mean of 3-fold patient-level CV) with 95% CI and FDR-corrected p.
        Projects: BRCA, CESC, CRC (= COAD+READ), HNSC, KICH, KIRC, KIRP, LIHC, LUAD, LUSC, PAAD, PRAD,
        SKCM01 (primary), SKCM06 (metastasis), STAD.
Method: identical to v4 (pancancer_ceiling_v4.py): same phenotype variables, L2 logistic regression C=0.3,
        mutation = any non-silent coding mutation (PanCancer Atlas), >= 20 mutants, circular pairs removed,
        hospital-grouped StratifiedGroupKFold(3) x 5 (main) and random StratifiedKFold(3) x 5.
        "Did not pass" = image AUC <= ceiling + 0.02.
        CRC uses COAD's circular rules; SKCM01/06 = patients whose sequenced sample is -01 / -06.
Layers: all pairs / Kather-significant (FDR p < 0.05) / significant and outside hypermutator cancers (CRC, STAD).
Output: reports/kather2020/kather2020_table.csv, kather2020_summary.csv, kather2020_significant.csv
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import pancancer_ceiling_v2 as v2
from pancancer_ceiling_v4 import CIRCULAR, ceiling, hm_tumours

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "external" / "kather2020" / "MOESM4.xlsx"
OUT = ROOT / "reports" / "kather2020"
v2.STUDY["CRC"] = "coadread"          # phenotypes("CRC") = COAD + READ together
HYPERMUT = {"CRC", "STAD"}           # hypermutator cancers present in Kather 2020 (no UCEC)
CIRC = dict(CIRCULAR)
for g in ("POLE", "MLH1", "MSH2", "MSH3", "MSH6", "PMS1", "PMS2"):
    if ("COAD", g) in CIRC:
        CIRC[("CRC", g)] = CIRC[("COAD", g)]
SKIP_MUT = ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA")
LEVELS = (("morph", "H&E morphology only"), ("ext", "+ molecular subtype, MSI"),
          ("ext_plus", "+ hypoxia, aneuploidy (no TMB)"), ("with_tmb", "+ TMB"))


def load_kather() -> pd.DataFrame:
    k = pd.read_excel(SRC)
    k = k[k["Target Level Name"] == "MUT"].copy()
    k["project"] = k["TCGA Project"].str.replace("TCGA-", "").str.replace("-DX", "")
    k["gene"] = k["Target Variable Name"].str.replace("_anymut", "")
    return k.rename(columns={"AUROC_avg": "auc", "AUROC_low": "auc_lo", "AUROC_hig": "auc_hi",
                             "Number Patients": "n_mut_kather", "FDR corrected p-Value": "p_fdr",
                             "uncorrected p Value": "p_raw"})[
        ["project", "gene", "auc", "auc_lo", "auc_hi", "n_mut_kather", "p_raw", "p_fdr"]]


def cohort(project: str):
    code = "SKCM" if project.startswith("SKCM") else project
    pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
    ph, sets = v2.phenotypes(code)
    seq = json.loads((v2.DATA / pc / "sequenced.json").read_text())
    if project.startswith("SKCM"):
        seq = [s for s in seq if s.endswith("-" + project[-2:])]
    seq = {s[:12] for s in seq}
    ph = ph[ph.index.isin(seq)]
    mutated = {}
    extra = v2.DATA / "kather_extra" / f"{pc}_mutations.json"   # Kather genes missing from the v4 files
    for m in json.loads((v2.DATA / pc / "mutations.json").read_text()) + json.loads(extra.read_text()):
        if m["mutationType"] not in SKIP_MUT:
            mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
    return code, ph, sets, mutated


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k = load_kather()
    entrez = json.loads((v2.DATA / "kather_extra" / "entrez.json").read_text())   # kather2020_fetch.py
    rows = []
    for project, sub in k.groupby("project"):
        code, ph, sets, mutated = cohort(project)
        site = np.array([p[5:7] for p in ph.index])
        hm = hm_tumours(code, ph)
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        for _, r in sub.iterrows():
            e = entrez.get(r.gene)
            y = ph.index.isin(mutated.get(e, set())).astype(int) if e is not None else np.zeros(len(ph), int)
            row = {**r.to_dict(), "cancer_code": code, "n_tcga": len(ph), "pos_tcga": int(y.sum()),
                   "gene_found": e is not None,
                   "circular": (project, r.gene) in CIRC or (code, r.gene) in CIRC,
                   "circular_reason": CIRC.get((project, r.gene), CIRC.get((code, r.gene), "")),
                   "hypermutator_cancer": project in HYPERMUT,
                   "mut_share_in_msi_pole": float(hm[y == 1].mean()) if y.sum() else np.nan,
                   **{f"vars_{lv}": "+".join(v) for lv, v in sets.items()}}
            row["hm_associated"] = bool(project in HYPERMUT and row["mut_share_in_msi_pole"] > 0.5)
            for lv in sets:
                ok = X[lv] is not None and y.sum() >= v2.MIN_POS and (len(y) - y.sum()) >= v2.MIN_POS
                row["ceil_" + lv] = ceiling(X[lv], y) if ok else np.nan
                row["ceilsite_" + lv] = ceiling(X[lv], y, site) if ok else np.nan
            rows.append(row)
        print(f"{project:7s} genes={len(sub):3d}  >=20 mutants: {sum(r['pos_tcga'] >= 20 for r in rows if r['project'] == project)}", flush=True)
    t = pd.DataFrame(rows)
    t["gap_site_no_tmb"] = t.auc - t.ceilsite_ext_plus
    t["gap_site_tmb"] = t.auc - t.ceilsite_with_tmb
    t.to_csv(OUT / "kather2020_table.csv", index=False)

    t["detectable"] = (t.p_fdr < 0.05) & (t.auc > 0.5)        # significant AND above chance
    t["significant_inverse"] = (t.p_fdr < 0.05) & (t.auc < 0.5)
    t.to_csv(OUT / "kather2020_table.csv", index=False)
    base = t[~t.circular]
    layers = {"all pairs": base, "Kather detectable (FDR<0.05, AUC>0.5)": base[base.detectable],
              "detectable, non-hypermutator (no CRC/STAD)": base[base.detectable & ~base.hypermutator_cancer]}
    recs = []
    for lname, q in layers.items():
        for lv, lab in LEVELS:
            for fold, pre in (("site", "ceilsite_"), ("random", "ceil_")):
                qq = q.dropna(subset=[pre + lv])
                gap = qq.auc - qq[pre + lv]
                recs.append({"layer": lname, "ceiling": lab, "folds": fold, "pairs": len(qq),
                             "median_image": qq.auc.median(), "median_ceiling": qq[pre + lv].median(),
                             "did_not_pass": (gap <= 0.02).mean(), "pairs_ge50": int((qq.pos_tcga >= 50).sum()),
                             "did_not_pass_ge50": (gap[qq.pos_tcga >= 50] <= 0.02).mean() if (qq.pos_tcga >= 50).any() else np.nan})
    S = pd.DataFrame(recs)
    S.to_csv(OUT / "kather2020_summary.csv", index=False)
    print(S[S.folds == "site"].round(3).to_string(index=False))
    sig = t[t.p_fdr < 0.05].sort_values(["project", "auc"], ascending=[True, False])
    sig[["project", "gene", "auc", "auc_lo", "auc_hi", "p_fdr", "n_mut_kather", "pos_tcga", "gene_found", "detectable",
         "significant_inverse", "circular", "hm_associated", "hypermutator_cancer",
         "ceilsite_morph", "ceilsite_ext", "ceilsite_ext_plus", "ceilsite_with_tmb", "ceil_ext_plus", "ceil_with_tmb",
         "gap_site_no_tmb", "gap_site_tmb"]].to_csv(OUT / "kather2020_significant.csv", index=False)
    print("\nKather-significant pairs:")
    print(sig[["project", "gene", "auc", "p_fdr", "pos_tcga", "circular", "ceilsite_ext_plus", "ceilsite_with_tmb",
               "gap_site_no_tmb", "gap_site_tmb"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
