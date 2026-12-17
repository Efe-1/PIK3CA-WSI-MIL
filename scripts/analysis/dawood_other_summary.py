"""Summary of dawood_other_cancers.csv (request #9, colon / UCEC / LUAD).

    .venv\\Scripts\\python.exe scripts/analysis/dawood_other_summary.py
Per cancer x model: pairs, share meeting the pre-stated rule and each of its two parts, share of pairs where the
image does not beat the phenotype ceiling (+0.02), both for all pairs and for pairs where their AUC is
significant (bootstrap lower CI > 0.5). Circular pairs (v4 rules) excluded. Prints markdown.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
t = pd.read_csv(ROOT / "reports" / "dawood" / "dawood_other_cancers.csv")
t = t[~t.circular]
t["sig"] = t.auc_lo > 0.5
t["within_ok"] = t.within <= 0.58
t["inc_ok"] = t.inc_no_tmb_hi < 0.05
t["np_no_tmb"] = t.auc <= t.ceiling_no_tmb + 0.02
t["np_tmb"] = t.auc <= t.ceiling_tmb + 0.02
t["np_no_tmb_site"] = t.auc <= t.ceiling_no_tmb_site + 0.02
t["np_tmb_site"] = t.auc <= t.ceiling_tmb_site + 0.02


def agg(q):
    return pd.Series({"pairs": len(q), "rule_met": q.rule_same_picture.mean(), "within<=0.58": q.within_ok.mean(),
                      "inc_hi<0.05": q.inc_ok.mean(), "not_pass_noTMB": q.np_no_tmb.mean(), "not_pass_TMB": q.np_tmb.mean(),
                      "not_pass_noTMB_site": q.np_no_tmb_site.mean(), "not_pass_TMB_site": q.np_tmb_site.mean(),
                      "median_auc": q.auc.median(), "median_within": q.within.median(), "median_inc": q.inc_no_tmb.median()})


out = []
for lab, q in (("all pairs", t), ("their AUC significant (lower CI > 0.5)", t[t.sig])):
    s = q.groupby(["cancer", "model"]).apply(agg).reset_index()
    s.insert(0, "layer", lab)
    out.append(s)
    tot = agg(q)
    print(f"\n### {lab}: {int(tot.pairs)} pairs; rule met {tot.rule_met:.0%}; within<=0.58 {tot['within<=0.58']:.0%}; "
          f"increment upper CI<0.05 {tot['inc_hi<0.05']:.0%}; did not pass ceiling: no TMB {tot.not_pass_noTMB:.0%} / TMB {tot.not_pass_TMB:.0%} "
          f"(hospital-grouped {tot.not_pass_noTMB_site:.0%} / {tot.not_pass_TMB_site:.0%})")
    print(s.drop(columns="layer").round(3).to_string(index=False))
S = pd.concat(out)
S.to_csv(ROOT / "reports" / "dawood" / "dawood_other_summary.csv", index=False)
print("\n### PIK3CA rows")
print(t[t.gene == "PIK3CA"][["cancer", "model", "n_mut", "auc", "auc_lo", "auc_hi", "ceiling_no_tmb", "ceiling_tmb", "within",
                             "inc_no_tmb", "inc_no_tmb_lo", "inc_no_tmb_hi", "rule_same_picture"]].round(3).to_string(index=False))
print("\n### significant pairs where the image beats the TMB ceiling by > 0.02 (their folds)")
b = t[t.sig & ~t.np_tmb]
print(b[["cancer", "model", "gene", "n_mut", "auc", "ceiling_tmb", "ceiling_tmb_site", "within", "inc_tmb", "inc_tmb_lo", "inc_tmb_hi"]]
      .round(3).to_string(index=False))
