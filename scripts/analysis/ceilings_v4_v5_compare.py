"""Request #5 follow-up: published-AUC tables (Arslan = v4 pan-cancer, Kather 2020, CHIEF 2024) with v4 vs v5 phenotypes.

    .venv\\Scripts\\python.exe scripts/analysis/ceilings_v4_v5_compare.py

v4 tables: reports/pancancer_ceiling/v4_table.csv, reports/kather2020/kather2020_table.csv,
reports/chief2024/chief2024_table.csv. v5 tables: same names under reports/v5/<arslan|kather2020|chief2024>/
(rerun_ceilings_v5.py). Hospital-grouped ceilings (ceilsite_*), "did not pass" = image <= ceiling + 0.02, layers as in
the original analyses (significant = Arslan p_adj < 0.05; Kather detectable; CHIEF lower CI > 0.5).
Outputs: reports/v5/ceilings_v4_v5_summary.csv, ceilings_v4_v5_pairs.csv, printed focus rows.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"
SPEC = {  # name: (v4 file, v5 file, key columns, significant mask)
    "Arslan 2024": (R / "pancancer_ceiling/v4_table.csv", R / "v5/arslan/v4_table.csv", ["cancer", "gene"],
                    lambda t: t.p_adj < 0.05),
    "Kather 2020": (R / "kather2020/kather2020_table.csv", R / "v5/kather2020/kather2020_table.csv", ["project", "gene"],
                    lambda t: t.detectable.astype(bool)),
    "CHIEF 2024": (R / "chief2024/chief2024_table.csv", R / "v5/chief2024/chief2024_table.csv",
                   ["study", "sheet", "cancer", "gene"], lambda t: t.significant.astype(bool)),
}
FOCUS = [("LUAD", "EGFR"), ("LUAD", "STK11"), ("LUAD", "KEAP1"), ("LUAD", "KRAS"), ("BRCA", "PIK3CA")]


def main():
    recs, pairs = [], []
    for name, (f4, f5, key, sigf) in SPEC.items():
        a, b = pd.read_csv(f4), pd.read_csv(f5)
        if name == "CHIEF 2024":
            a, b = a[a.study == "CHIEF"], b[b.study == "CHIEF"]
        cols = ["ceilsite_ext_plus", "ceilsite_with_tmb"]
        j = a.merge(b[key + cols], on=key, suffixes=("_v4", "_v5"))
        j = j[~j.circular & j.ceilsite_with_tmb_v4.notna()]
        if name == "CHIEF 2024":   # a gene x cancer in both sheets counts once (as in the original summary)
            j = j.sort_values("sheet").drop_duplicates(["gene", "cancer"])
        j["sig"] = sigf(j)
        j["source"] = name
        j["cancer_"] = j["project"] if "project" in j else j["cancer"]
        pairs.append(j)
        layers = {"all pairs": j, "significant": j[j.sig], "significant, non-hypermutator": j[j.sig & ~j.hypermutator_cancer]}
        for lname, q in layers.items():
            r = {"source": name, "layer": lname, "pairs": len(q)}
            for v in ("v4", "v5"):
                r[f"not_pass_no_tmb_{v}"] = (q.auc <= q[f"ceilsite_ext_plus_{v}"] + 0.02).mean()
                r[f"not_pass_tmb_{v}"] = (q.auc <= q[f"ceilsite_with_tmb_{v}"] + 0.02).mean()
            recs.append(r)
    S = pd.DataFrame(recs)
    P = pd.concat(pairs, ignore_index=True)
    P["ceil_change_no_tmb"] = P.ceilsite_ext_plus_v5 - P.ceilsite_ext_plus_v4
    out = R / "v5"
    S.to_csv(out / "ceilings_v4_v5_summary.csv", index=False)
    keep = ["source", "cancer_", "gene", "auc", "sig", "hypermutator_cancer", "ceilsite_ext_plus_v4", "ceilsite_ext_plus_v5",
            "ceilsite_with_tmb_v4", "ceilsite_with_tmb_v5", "ceil_change_no_tmb"]
    P[keep + [c for c in ("sheet", "pos_tcga", "n_pos") if c in P]].to_csv(out / "ceilings_v4_v5_pairs.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(index=False))
    f = P[[(c, g) in FOCUS for c, g in zip(P.cancer_, P.gene)]]
    print("\nFOCUS"); print(f[keep].round(3).to_string(index=False))
    print("\nmedian no-TMB ceiling change by source x cancer (changed cancers):")
    m = P.groupby(["source", "cancer_"]).ceil_change_no_tmb.median().round(3)
    print(m[m.abs() > 0.0005].to_string())


if __name__ == "__main__":
    main()
