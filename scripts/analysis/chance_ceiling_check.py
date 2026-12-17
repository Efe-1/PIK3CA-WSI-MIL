"""Request #19B: sensitivity to sub-chance phenotype ceilings in the TITAN table.

When the phenotype model's OOF AUC is below 0.5 (it learned the wrong direction out of fold), the incremental
contribution AUC(phenotype + image) - AUC(phenotype) is measured against a sub-chance baseline and can exceed
the image's own margin above chance. Two additions, the classification rule is NOT changed:
  margin_vs_max = image AUC - max(ceiling without TMB, 0.5)
  ceiling_below_chance = ceiling without TMB < 0.5
Reported for the 866 pairs (titan_pankanser_guncel.csv) and separately for the positive controls
(THCA BRAF, LIHC CTNNB1, UVM GNA11 from the same table; MSI from msi_pozitif_kontrol.csv; THCA RET fusion
from chief_fuzyon_titan.csv).
Output: reports/titan/chance_ceiling_pairs.csv, chance_ceiling_summary.csv -> paper/01_bulgular/sans_alti_tavan*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT.parent / "paper" / "01_bulgular"
OUT = ROOT / "reports" / "titan"


def add_cols(t):
    t = t.copy()
    t["ceiling_below_chance"] = t.ceil_ext_plus < 0.5
    t["margin_vs_max"] = t.auc - np.maximum(t.ceil_ext_plus, 0.5)
    t["gap_no_tmb"] = t.auc - t.ceil_ext_plus
    return t


def main():
    t = add_cols(pd.read_csv(B / "titan_pankanser_guncel.csv"))
    rows = []
    for lname, q in {"all pairs": t, "image significant": t[t.significant],
                     "significant, non-hypermutator": t[t.significant & ~t.hypermutator_cancer]}.items():
        for cls in ["all", "phenotype explains", "indeterminate", "beyond phenotype"]:
            qq = q if cls == "all" else q[q["class"] == cls]
            rows.append({"layer": lname, "class": cls, "pairs": len(qq),
                         "ceiling_below_chance": int(qq.ceiling_below_chance.sum()),
                         "share_below_chance": qq.ceiling_below_chance.mean() if len(qq) else np.nan,
                         "median_margin_vs_max": qq.margin_vs_max.median(),
                         "margin_vs_max_le_0.02": int((qq.margin_vs_max <= 0.02).sum())})
    S = pd.DataFrame(rows)
    keep = ["cancer", "gene", "n", "pos", "auc", "auc_lo", "ceil_ext_plus", "ceiling_below_chance", "gap_no_tmb",
            "margin_vs_max", "inc", "inc_lo", "inc_hi", "class"]
    pc = t[t.set_index(["cancer", "gene"]).index.isin([("THCA", "BRAF"), ("LIHC", "CTNNB1"), ("UVM", "GNA11")])]
    msi = add_cols(pd.read_csv(B / "msi_pozitif_kontrol.csv").dropna(subset=["auc"]))
    ret = pd.read_csv(B / "chief_fuzyon_titan.csv")
    ret = add_cols(ret[(ret.cancer == "THCA") & ret.gene.astype(str).str.startswith("RET")])
    ctrl = pd.concat([pc.assign(control="known morphology"), msi.assign(control="MSI-H vs MSS"),
                      ret.assign(control="fusion")], ignore_index=True)[["control"] + keep]
    beyond = t[t.significant & (t["class"] == "beyond phenotype")][keep]
    OUT.mkdir(parents=True, exist_ok=True)
    t[keep + ["significant", "hypermutator_cancer"]].to_csv(OUT / "chance_ceiling_pairs.csv", index=False)
    S.to_csv(OUT / "chance_ceiling_summary.csv", index=False)
    ctrl.to_csv(OUT / "chance_ceiling_controls.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))
    print("\nbeyond-phenotype significant pairs:\n", beyond.round(3).to_string(index=False))
    print("\npositive controls:\n", ctrl.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
