"""Request #19D: CHIEF internal vs external "not above the ceiling" shares with the v5 ceilings.

Inputs (paper/01_bulgular): chief_gigapath_tavan.csv (CHIEF internal AUC, external AUC from Extended Data Fig. 4,
v4 hospital-grouped ceilings) and v5_yayimlanmis_ciftler.csv (the same pairs with v5 ceilings:
+ smoking + TCGA expression subtypes, rerun_ceilings_v5.py). The v4 numbers of chief_gigapath_tavan.md are
reproduced first (check), then recomputed with v5. Rule unchanged: "not above" = AUC <= ceiling + 0.02.
Pairs: CHIEF pairs with an external AUC and a computable ceiling (one row per cancer x gene).
Output: reports/chief2024/chief_external_v5.csv (+ _pairs.csv) -> paper/01_bulgular/chief_ic_dis_v5*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT.parent / "paper" / "01_bulgular"
OUT = ROOT / "reports" / "chief2024"


def main():
    c = pd.read_csv(B / "chief_gigapath_tavan.csv")
    c = c[(c.study == "CHIEF") & c.auc_external.notna() & c.ceilsite_ext_plus.notna()]
    c = c.drop_duplicates(["cancer", "gene"])
    v = pd.read_csv(B / "v5_yayimlanmis_ciftler.csv")
    v = v[v.source.str.startswith("CHIEF")].drop_duplicates(["cancer_", "gene"]).rename(columns={"cancer_": "cancer"})
    j = c.merge(v[["cancer", "gene", "ceilsite_ext_plus_v5", "ceilsite_with_tmb_v5"]], on=["cancer", "gene"], how="left")
    rows = []
    for ver, cn, ct in [("v4", "ceilsite_ext_plus", "ceilsite_with_tmb"), ("v5", "ceilsite_ext_plus_v5", "ceilsite_with_tmb_v5")]:
        q = j[j[cn].notna()]
        for which in ("auc", "auc_external"):
            rows.append({"ceiling": ver, "auc_used": "internal (TCGA)" if which == "auc" else "external",
                         "pairs": len(q),
                         "not_above_no_tmb": float((q[which] <= q[cn] + 0.02).mean()),
                         "not_above_tmb": float((q[which] <= q[ct] + 0.02).mean())})
    S = pd.DataFrame(rows)
    S["median_drop_internal_to_external"] = float((j.auc - j.auc_external).median())
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "chief_external_v5.csv", index=False)
    j[["cancer", "gene", "auc", "auc_external", "ceilsite_ext_plus", "ceilsite_with_tmb", "ceilsite_ext_plus_v5",
       "ceilsite_with_tmb_v5", "hypermutator_cancer"]].to_csv(OUT / "chief_external_v5_pairs.csv", index=False)
    print(S.round(3).to_string(index=False))
    ch = j[(j.ceilsite_ext_plus_v5 - j.ceilsite_ext_plus).abs() > 1e-9]
    print("\npairs whose ceiling changed v4 -> v5:\n", ch[["cancer", "gene", "auc", "auc_external", "ceilsite_ext_plus",
                                                          "ceilsite_ext_plus_v5"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
