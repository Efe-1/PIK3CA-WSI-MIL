"""Request #5: TITAN table with v4 vs v5 phenotypes (v5 = + smoking + TCGA expression subtypes).

    .venv\\Scripts\\python.exe scripts/analysis/titan_v5_compare.py

Inputs (titan_pancancer.py): reports/titan/titan_pancancer.csv (v4, all cancers),
titan_pancancer_LUAD_KEAP1.csv (v4, LUAD KEAP1 added), titan_pancancer_v5.csv (v5, LUAD LUSC BLCA HNSC SKCM).
Image folds depend only on the label and the hospital, so the image AUC is identical in v4 and v5 (checked);
only ceilings, increment, proxy and within-group AUC change.
Outputs: reports/titan/titan_v4_v5_pairs.csv (side by side, the five cancers),
         titan_pancancer_updated.csv (all cancers; the five replaced by v5) and titan_updated_summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "reports" / "titan"
CANCERS = ["LUAD", "LUSC", "BLCA", "HNSC", "SKCM", "CESC", "ESCA", "KICH", "KIRC", "KIRP", "PAAD"]  # v5 changes these
KEEP = ["auc", "auc_lo", "ceil_ext", "ceil_ext_plus", "ceil_with_tmb", "inc", "inc_lo", "inc_hi",
        "proxy_best", "proxy_best_auc", "within", "class"]


def summary(t):
    recs = []
    for lname, q in {"all pairs": t, "image significant (AUC lower CI > 0.5)": t[t.significant],
                     "significant, non-hypermutator": t[t.significant & ~t.hypermutator_cancer]}.items():
        for mn in (20, 50):
            qq = q[q.pos >= mn]
            cl = qq["class"].value_counts(normalize=True)
            recs.append({"layer": lname, "min_mutants": mn, "pairs": len(qq),
                         "phenotype_explains": cl.get("phenotype explains", 0),
                         "beyond_phenotype": cl.get("beyond phenotype", 0), "indeterminate": cl.get("indeterminate", 0),
                         "did_not_pass_no_tmb": (qq.gap_no_tmb <= 0.02).mean(),
                         "did_not_pass_tmb": (qq.gap_tmb <= 0.02).mean()})
    return pd.DataFrame(recs)


def main():
    v4 = pd.concat([pd.read_csv(T / "titan_pancancer.csv"), pd.read_csv(T / "titan_pancancer_LUAD_KEAP1.csv")])
    v5 = pd.read_csv(T / "titan_pancancer_v5.csv")
    a = v4[v4.cancer.isin(CANCERS)].set_index(["cancer", "gene"])
    b = v5.set_index(["cancer", "gene"])
    j = a[["pos", "significant"] + KEEP].join(b[KEEP], how="inner", lsuffix="_v4", rsuffix="_v5")
    assert np.allclose(j.auc_v4, j.auc_v5), "image AUC should not change"
    j["ceil_change_no_tmb"] = j.ceil_ext_plus_v5 - j.ceil_ext_plus_v4
    j["class_changed"] = j.class_v4 != j.class_v5
    j.reset_index().to_csv(T / "titan_v4_v5_pairs.csv", index=False)

    upd = pd.concat([pd.read_csv(T / "titan_pancancer.csv").query("cancer not in @CANCERS"), v5], ignore_index=True)
    upd.to_csv(T / "titan_pancancer_updated.csv", index=False)
    S = pd.concat([summary(pd.read_csv(T / "titan_pancancer.csv")).assign(version="v4 (all cancers)"),
                   summary(upd).assign(version="updated: v5 where variables were added"),
                   summary(a.reset_index()).assign(version="v5 cancers, v4"),
                   summary(v5).assign(version="v5 cancers, v5")])
    S.to_csv(T / "titan_updated_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))
    print("\nclass transitions (v5 cancers):")
    print(pd.crosstab(j.class_v4, j.class_v5, margins=True))
    sig = j[j.significant]
    print("\nsignificant pairs: class transitions"); print(pd.crosstab(sig.class_v4, sig.class_v5, margins=True))
    print("\nmedian ceiling change (no TMB) by cancer:", j.groupby(level=0).ceil_change_no_tmb.median().round(3).to_dict())
    cols = ["pos", "auc_v4", "auc_lo_v4", "ceil_ext_plus_v4", "ceil_ext_plus_v5", "ceil_with_tmb_v4", "ceil_with_tmb_v5",
            "inc_v4", "inc_lo_v4", "inc_hi_v4", "inc_v5", "inc_lo_v5", "inc_hi_v5", "class_v4", "class_v5",
            "proxy_best_v5", "proxy_best_auc_v5"]
    focus = [("LUAD", g) for g in ("EGFR", "STK11", "KEAP1", "KRAS", "TP53")] + [
        ("HNSC", "NSD1"), ("SKCM", "BRCA2"), ("SKCM", "PTPRK"), ("BLCA", "PIK3CA"), ("BLCA", "FGFR3"), ("BLCA", "KDM6A")]
    print("\nFOCUS"); print(j.reindex(focus)[cols].round(3).to_string())
    print("\nsignificant pairs that are 'beyond phenotype' in v5:")
    print(sig[sig.class_v5 == "beyond phenotype"][cols[:2] + ["ceil_ext_plus_v5", "inc_v5", "inc_lo_v5", "inc_hi_v5"]].round(3).to_string())


if __name__ == "__main__":
    main()
