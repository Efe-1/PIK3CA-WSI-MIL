"""Request #8: pan-cancer phenotype ceiling v4 (replaces v3).

    .venv\\Scripts\\python.exe scripts/analysis/pancancer_ceiling_v4.py

Changes from v3 (pancancer_ceiling_v2.py, same phenotype variables and model):
  1. Circular pairs removed: the gene itself defines a subtype used by the ceiling. Rules (fixed before results):
       LGG, GBM          IDH1, IDH2   (IDHmut/IDHwt subtypes, G-CIMP)
       UCEC, COAD, READ,
       STAD, ESCA        POLE         (POLE / HM-SNV subtype)
                         MLH1, MSH2, MSH3, MSH6, PMS1, PMS2  (MSI subtype and MSI status variable)
     Not definitional but flagged ("hm_associated"): in UCEC/COAD/READ/STAD, pairs where >50% of the mutants are
     in an MSI-H or POLE tumour. Results are given with and without them.
  2. Ceiling also with hospital-grouped folds: TCGA tissue-source site (barcode chars 6-7) as group,
     StratifiedGroupKFold(3) x 5 repeats, in addition to the random StratifiedKFold(3) x 5 of v3.
  3. Three layers: all pairs / pairs where the image is significant (Arslan p_adj < 0.05) / those outside the
     hypermutator cancers (UCEC, COAD, READ, STAD). Each with and without TMB in the ceiling.
"Image did not pass" = image AUC <= ceiling + 0.02 (as in v3).
Output: reports/pancancer_ceiling/v4_table.csv, v4_circular_pairs.csv, v4_summary.md
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from pancancer_ceiling_v2 import DATA, MIN_POS, OUT, STUDY, design, phenotypes

warnings.filterwarnings("ignore")
HYPERMUT = {"UCEC", "COAD", "READ", "STAD"}
MMR = {"MLH1", "MSH2", "MSH3", "MSH6", "PMS1", "PMS2"}
CIRCULAR = {**{(c, g): "IDH subtype (IDHmut/IDHwt, G-CIMP) is defined by IDH1/IDH2 mutation" for c in ("LGG", "GBM")
               for g in ("IDH1", "IDH2")},
            **{(c, "POLE"): "POLE / HM-SNV subtype is defined by POLE mutation" for c in ("UCEC", "COAD", "READ", "STAD", "ESCA")},
            **{(c, g): "MSI subtype / MSI status is caused by mismatch-repair gene loss" for c in ("UCEC", "COAD", "READ", "STAD", "ESCA")
               for g in MMR}}
LEVELS = (("morph", "H&E morphology only"), ("ext", "+ molecular subtype, MSI"),
          ("ext_plus", "+ hypoxia, aneuploidy (no TMB)"), ("with_tmb", "+ TMB"))


def ceiling(X, y, groups=None, repeats=5, k=3):
    aucs = []
    for r in range(repeats):
        s = np.zeros(len(y))
        split = (StratifiedKFold(k, shuffle=True, random_state=r).split(X, y) if groups is None
                 else StratifiedGroupKFold(k, shuffle=True, random_state=r).split(X, y, groups))
        for tr, te in split:
            s[te] = LogisticRegression(C=0.3, max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, s))
    return float(np.mean(aucs))


def hm_tumours(code: str, ph: pd.DataFrame) -> np.ndarray:
    hm = np.zeros(len(ph), bool)
    if "subtype" in ph:
        hm |= ph["subtype"].str.contains("MSI|POLE|HM", regex=True).values
    if "msi" in ph:
        hm |= (ph["msi"] == "MSI-H").values
    return hm


def main() -> None:
    ar = pd.read_csv(DATA / "arslan_genes.csv")
    entrez = json.loads((DATA / "entrez.json").read_text())
    rows = []
    for code, sub in ar.groupby("cancer"):
        pc = STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        if not (DATA / pc / "mutations.json").exists():
            continue
        ph, sets = phenotypes(code)
        seq = {s[:12] for s in json.loads((DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq)]
        site = np.array([p[5:7] for p in ph.index])
        hm = hm_tumours(code, ph)
        mutated = {}
        for m in json.loads((DATA / pc / "mutations.json").read_text()):
            if m["mutationType"] not in ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA"):
                mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        X = {k: design(ph, v) for k, v in sets.items()}
        for _, r in sub[sub.n_pos >= MIN_POS].iterrows():
            e = entrez.get(r.gene)
            if e is None:
                continue
            y = ph.index.isin(mutated.get(e, set())).astype(int)
            row = {**r.to_dict(), "pos_tcga": int(y.sum()), "n_sites": len(set(site)),
                   "circular": (code, r.gene) in CIRCULAR, "circular_reason": CIRCULAR.get((code, r.gene), ""),
                   "hypermutator_cancer": code in HYPERMUT,
                   "mut_share_in_msi_pole": float(hm[y == 1].mean()) if y.sum() else np.nan,
                   **{f"vars_{k}": "+".join(v) for k, v in sets.items()}}
            row["hm_associated"] = bool(code in HYPERMUT and row["mut_share_in_msi_pole"] > 0.5)
            for k in sets:
                ok = X[k] is not None and y.sum() >= MIN_POS
                row["ceil_" + k] = ceiling(X[k], y) if ok else np.nan
                row["ceilsite_" + k] = ceiling(X[k], y, site) if ok else np.nan
            rows.append(row)
        print(f"{code:5s} pairs={len(sub[sub.n_pos >= MIN_POS])}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "v4_table.csv", index=False)
    t[t.circular][["cancer", "gene", "n_pos", "auc", "ceil_with_tmb", "circular_reason"]].to_csv(
        OUT / "v4_circular_pairs.csv", index=False)

    # ---------------- summary
    base = t[~t.circular]
    layers = {"all pairs (circular removed)": base,
              "image significant (p_adj<0.05)": base[base.p_adj < 0.05],
              "image significant, non-hypermutator cancers": base[(base.p_adj < 0.05) & ~base.hypermutator_cancer]}
    lines = ["# Pan-cancer phenotype ceiling v4", "",
             f"Circular pairs removed: {int(t.circular.sum())} (list: `v4_circular_pairs.csv`). "
             f"Flagged hypermutation-associated pairs (>50% of mutants MSI-H/POLE, not removed): {int(base.hm_associated.sum())}.",
             "", "\"Did not pass\" = image AUC <= ceiling + 0.02. Ceiling folds: random = StratifiedKFold(3)x5 (as v3); "
             "site = hospital-grouped StratifiedGroupKFold(3)x5.", ""]
    recs = []
    for lname, q0 in layers.items():
        for drop_hm in (False, True):
            q = q0[~q0.hm_associated] if drop_hm else q0
            lab = lname + (" — hm-associated removed" if drop_hm else "")
            for k, klab in LEVELS:
                for fold, pre in (("random", "ceil_"), ("site", "ceilsite_")):
                    qq = q.dropna(subset=[pre + k])
                    gap = qq.auc - qq[pre + k]
                    big = qq.n_pos >= 50
                    recs.append({"layer": lab, "ceiling": klab, "folds": fold, "pairs": len(qq),
                                 "median_image": qq.auc.median(), "median_ceiling": qq[pre + k].median(),
                                 "did_not_pass": (gap <= 0.02).mean(), "pairs_ge50": int(big.sum()),
                                 "did_not_pass_ge50": (gap[big] <= 0.02).mean() if big.any() else np.nan})
    S = pd.DataFrame(recs)
    S.to_csv(OUT / "v4_summary.csv", index=False)
    for lab in S.layer.unique():
        lines += [f"## {lab}", "", "| Ceiling knows | Folds | Pairs | Median image | Median ceiling | Did not pass | ≥50 mutants |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in S[S.layer == lab].iterrows():
            lines.append(f"| {r.ceiling} | {r.folds} | {r.pairs} | {r.median_image:.3f} | {r.median_ceiling:.3f} | "
                         f"{r.did_not_pass:.0%} | {r.did_not_pass_ge50:.0%} ({r.pairs_ge50}) |")
        lines.append("")
    (OUT / "v4_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
