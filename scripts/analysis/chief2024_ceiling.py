"""Request #12: CHIEF (Wang et al., Nature 2024) mutation AUROCs vs the v4 phenotype-only ceiling;
Prov-GigaPath (Xu et al., Nature 2024) LUAD genes: ceiling only (no tabulated image AUROC was published).

    .venv\\Scripts\\python.exe scripts/analysis/chief2024_ceiling.py

Input : data/external/chief2024/MOESM4.xlsx = Source Data Fig. 3 (s41586-024-07894-z), sheets
        "Pancancer gene mutation" (126 gene x cancer) and "Targeted therapy genes" (60): mean AUROC +- 95% CI
        (TCGA, internal cross-validation). MOESM9.xlsx = Source Data Extended Data Fig. 4: internal and external
        AUROC for a subset (merged as auc_external).
        Mutations: data/pancancer (v4) + kather_extra + chief_extra (scripts/analysis/*_fetch.py).
Method: identical to v4 / Kather (#4): same phenotype variables, L2 logistic regression C=0.3, >= 20 mutants,
        circular pairs removed (v4 rules; COADREAD uses the COAD rules), hospital-grouped StratifiedGroupKFold(3)x5
        (main) and random StratifiedKFold(3)x5. "Did not pass" = image AUC <= ceiling + 0.02.
        "Significant" = lower 95% CI bound > 0.5 (CHIEF gives no p values).
        Hypermutator cancers: UCEC, COADREAD, STAD.
Output: reports/chief2024/chief2024_table.csv, chief2024_summary.csv, chief2024_focus.csv
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import pancancer_ceiling_v2 as v2
from pancancer_ceiling_v4 import CIRCULAR, ceiling, hm_tumours

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external" / "chief2024"
OUT = ROOT / "reports" / "chief2024"
v2.STUDY["COADREAD"] = "coadread"
HYPERMUT = {"UCEC", "COADREAD", "STAD"}
CIRC = dict(CIRCULAR)
for (c, g), why in CIRCULAR.items():
    if c == "COAD":
        CIRC[("COADREAD", g)] = why
SKIP_MUT = ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA")
FUSION_TARGETS = {"NTRK1", "NTRK2", "NTRK3", "ALK", "RET", "ROS1"}   # actionable mainly as fusions, not mutations
LEVELS = (("morph", "H&E morphology only"), ("ext", "+ molecular subtype, MSI"),
          ("ext_plus", "+ hypoxia, aneuploidy (no TMB)"), ("with_tmb", "+ TMB"))
FOCUS = [("CHIEF", "TP53", "LGG"), ("CHIEF", "TP53", "UCEC"), ("CHIEF", "TP53", "ACC"), ("CHIEF", "BRAF", "COADREAD"),
         ("CHIEF", "ESR1", "BRCA"), ("CHIEF", "PIK3CA", "BRCA")] + \
        [("GigaPath", g, "LUAD") for g in ("EGFR", "FAT1", "KRAS", "TP53", "LRP1B")]


def parse(v):
    m = re.findall(r"\d*\.?\d+", str(v))
    return (float(m[0]), float(m[1])) if len(m) >= 2 else (np.nan, np.nan)


def load_tables() -> pd.DataFrame:
    rows = []
    for sheet, tag in (("Pancancer gene mutation", "pancancer"), ("Targeted therapy genes", "targeted")):
        k = pd.read_excel(EXT / "MOESM4.xlsx", sheet_name=sheet)
        ext = pd.read_excel(EXT / "MOESM9.xlsx", sheet_name=sheet)
        extm = {(r.iloc[0], r.iloc[1]): parse(r.iloc[3])[0] for _, r in ext.iterrows()}
        for _, r in k.iterrows():
            a, h = parse(r.iloc[2])
            rows.append({"study": "CHIEF", "sheet": tag, "gene": r.iloc[0], "cancer": str(r.iloc[1]).upper(),
                         "auc": a, "auc_lo": a - h, "auc_hi": a + h,
                         "auc_external": extm.get((r.iloc[0], r.iloc[1]), np.nan)})
    for g in ("EGFR", "FAT1", "KRAS", "TP53", "LRP1B"):
        rows.append({"study": "GigaPath", "sheet": "LUAD 5-gene", "gene": g, "cancer": "LUAD", "auc": np.nan,
                     "auc_lo": np.nan, "auc_hi": np.nan, "auc_external": np.nan})
    return pd.DataFrame(rows)


def entrez_map() -> dict:
    e = {}
    for f in (v2.DATA / "entrez.json", v2.DATA / "kather_extra" / "entrez.json", v2.DATA / "chief_extra" / "entrez.json"):
        if f.exists():
            e.update(json.loads(f.read_text()))
    return e


def cohort(code: str):
    pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
    ph, sets = v2.phenotypes(code)
    seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
    ph = ph[ph.index.isin(seq)]
    mutated = {}
    files = [v2.DATA / pc / "mutations.json", v2.DATA / "kather_extra" / f"{pc}_mutations.json",
             v2.DATA / "chief_extra" / f"{pc}_mutations.json"]
    seen = set()
    for f in files:
        if not f.exists():
            continue
        for m in json.loads(f.read_text()):
            key = (m["entrezGeneId"], m["patientId"], m.get("startPosition"), m.get("variantAllele"))
            if key in seen:
                continue
            seen.add(key)
            if m["mutationType"] not in SKIP_MUT:
                mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
    return ph, sets, mutated


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k = load_tables()
    entrez = entrez_map()
    rows = []
    for code, sub in k.groupby("cancer"):
        ph, sets, mutated = cohort(code)
        site = np.array([p[5:7] for p in ph.index])
        hm = hm_tumours(code, ph)
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        for _, r in sub.iterrows():
            e = entrez.get(r.gene)
            y = ph.index.isin(mutated.get(e, set())).astype(int) if e is not None else np.zeros(len(ph), int)
            row = {**r.to_dict(), "n_tcga": len(ph), "pos_tcga": int(y.sum()), "gene_found": e is not None,
                   "fusion_target": r.gene in FUSION_TARGETS,
                   "circular": (code, r.gene) in CIRC, "circular_reason": CIRC.get((code, r.gene), ""),
                   "hypermutator_cancer": code in HYPERMUT,
                   "mut_share_in_msi_pole": float(hm[y == 1].mean()) if y.sum() else np.nan,
                   **{f"vars_{lv}": "+".join(v) for lv, v in sets.items()}}
            row["hm_associated"] = bool(code in HYPERMUT and row["mut_share_in_msi_pole"] > 0.5)
            for lv in sets:
                ok = X[lv] is not None and y.sum() >= v2.MIN_POS and (len(y) - y.sum()) >= v2.MIN_POS
                row["ceil_" + lv] = ceiling(X[lv], y) if ok else np.nan
                row["ceilsite_" + lv] = ceiling(X[lv], y, site) if ok else np.nan
            rows.append(row)
        print(f"{code:9s} rows={len(sub):3d}", flush=True)
    t = pd.DataFrame(rows)
    t["significant"] = t.auc_lo > 0.5
    t["gap_site_no_tmb"] = t.auc - t.ceilsite_ext_plus
    t["gap_site_tmb"] = t.auc - t.ceilsite_with_tmb
    t.to_csv(OUT / "chief2024_table.csv", index=False)

    c = t[(t.study == "CHIEF") & ~t.circular]
    recs = []
    for sheet in ("pancancer", "targeted", "both"):
        q0 = c if sheet == "both" else c[c.sheet == sheet]
        if sheet == "both":   # a gene x cancer in both sheets counts once (pancancer sheet kept)
            q0 = q0.sort_values("sheet").drop_duplicates(["gene", "cancer"])
        layers = {"all pairs": q0, "significant (lower CI > 0.5)": q0[q0.significant],
                  "significant, non-hypermutator": q0[q0.significant & ~q0.hypermutator_cancer]}
        for lname, q in layers.items():
            for lv, lab in LEVELS:
                for fold, pre in (("site", "ceilsite_"), ("random", "ceil_")):
                    qq = q.dropna(subset=[pre + lv])
                    gap = qq.auc - qq[pre + lv]
                    recs.append({"sheet": sheet, "layer": lname, "ceiling": lab, "folds": fold, "pairs": len(qq),
                                 "median_image": qq.auc.median(), "median_ceiling": qq[pre + lv].median(),
                                 "did_not_pass": (gap <= 0.02).mean() if len(qq) else np.nan})
    S = pd.DataFrame(recs)
    S.to_csv(OUT / "chief2024_summary.csv", index=False)
    print(S[(S.folds == "site") & (S.sheet == "both")].round(3).to_string(index=False))

    foc = pd.concat([t[(t.study == s) & (t.gene == g) & (t.cancer == ca)] for s, g, ca in FOCUS])
    cols = ["study", "sheet", "gene", "cancer", "auc", "auc_lo", "auc_hi", "auc_external", "pos_tcga", "n_tcga", "circular",
            "ceilsite_morph", "ceilsite_ext", "ceilsite_ext_plus", "ceilsite_with_tmb", "ceil_ext_plus", "ceil_with_tmb",
            "gap_site_no_tmb", "gap_site_tmb"]
    foc[cols].to_csv(OUT / "chief2024_focus.csv", index=False)
    print("\nFOCUS"); print(foc[cols].round(3).to_string(index=False))
    sig = c[c.significant & c.ceilsite_with_tmb.notna()]
    print("\nsignificant CHIEF pairs passing the TMB ceiling (site):")
    print(sig[sig.gap_site_tmb > 0.02][["sheet", "gene", "cancer", "auc", "auc_external", "pos_tcga", "ceilsite_ext_plus",
                                        "ceilsite_with_tmb", "gap_site_tmb"]].round(3).to_string(index=False))
    print("\nnot computable (<20 mutants or gene not found):", len(c[c.ceilsite_with_tmb.isna()]),
          c[~c.gene_found][["gene", "cancer"]].values.tolist())


if __name__ == "__main__":
    main()
