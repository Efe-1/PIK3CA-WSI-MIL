"""IP3 (CODE_MESAJI_v04): table of the seven "beyond phenotype" TITAN pairs outside hypermutation-prone cancers,
plus the four pairs the MLP probe adds (11 under the conservative "either model" reading). No model is fitted here.

    .venv\\Scripts\\python.exe scripts/analysis/seven_pairs_v04.py

Inputs
  reports/titan/titan_pancancer_updated.csv     linear TITAN table (v5 phenotypes; published chain)
  reports/titan_mlp/titan_pancancer_v5.csv      MLP TITAN table
  reports/v04/flexref_titan_pairs.csv           IP2 flexible references (a L2, b elastic net, c HGB)
  reports/v04/leakage_stacking_nonhm.csv        IP1 nested (leakage-free) increment, 108 non-hypermutator pairs
Definitions
  combined AUC   = reference AUC + increment (the increment is AUC(reference + image) - AUC(reference), same OOF)
  BH q           = Benjamini-Hochberg over all 866 pairs of the one-sided normal p of image AUC > 0.5, SE from the
                   bootstrap CI (as in v02_short_analyses.py part b)
  below chance   = reference (ceiling) AUC < 0.5
  kept in IP2    = the pair is "beyond phenotype" under all three IP2 references (a, b, c)
Output: reports/v04/seven_pairs.csv (+ .md)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "v04"
BEYOND = "beyond phenotype"


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out


def with_q(t):
    t = t.copy()
    se = (t.auc_hi - t.auc_lo) / (2 * 1.96)
    t["p_norm"] = np.nan_to_num(norm.sf(((t.auc - 0.5) / se.replace(0, np.nan)).values), nan=1.0)
    t["q_bh"] = bh(t.p_norm)
    return t


def main():
    lin = with_q(pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv"))
    mlp = with_q(pd.read_csv(ROOT / "reports/titan_mlp/titan_pancancer_v5.csv"))
    fp = OUT / "flexref_titan_pairs.csv"
    flex = pd.read_csv(fp) if fp.exists() else pd.DataFrame(columns=["cancer", "gene"])
    nest = pd.read_csv(OUT / "leakage_stacking_nonhm.csv")
    key = ["cancer", "gene"]
    nh = lambda t: ~t.hypermutator_cancer.astype(bool)
    sig = lambda t: t.significant.astype(bool)

    seven = lin[nh(lin) & sig(lin) & (lin["class"] == BEYOND)][key]
    m = mlp.merge(lin[key + ["class"]].rename(columns={"class": "class_lin"}), on=key)
    added = m[nh(m) & sig(m) & (m["class"] == BEYOND) & (m.class_lin != BEYOND)][key]

    rows = []
    for src, pairs in (("linear (7)", seven), ("MLP-added (4)", added)):
        for _, k in pairs.iterrows():
            L = lin.set_index(key).loc[(k.cancer, k.gene)]
            M = mlp.set_index(key).loc[(k.cancer, k.gene)]
            F = flex.set_index(key).loc[(k.cancer, k.gene)] if (k.cancer, k.gene) in flex.set_index(key).index else None
            N = nest.set_index(key).loc[(k.cancer, k.gene)] if (k.cancer, k.gene) in nest.set_index(key).index else None
            P = L if src.startswith("linear") else M  # the probe that called the pair "beyond"
            r = {"set": src, "probe": "linear" if src.startswith("linear") else "MLP",
                 "cancer": k.cancer, "gene": k.gene, "n": int(L.n), "mutants": int(L.pos),
                 "image_auc": P.auc, "image_auc_lo": P.auc_lo, "image_auc_hi": P.auc_hi,
                 "ref_auc_L2": L.ceil_ext_plus,
                 "combined_auc_L2": P.ceil_ext_plus + P.inc,
                 "delta_auc": P.inc, "delta_lo": P.inc_lo, "delta_hi": P.inc_hi,
                 "bh_q": P.q_bh, "below_chance_ceiling": bool(L.ceil_ext_plus < 0.5),
                 "image_minus_max_ceiling_0.5": P.auc - max(L.ceil_ext_plus, 0.5),
                 "class_linear": L["class"], "class_mlp": M["class"]}
            if N is not None:
                r.update(inc_nested=N.inc_nested, inc_nested_lo=N.inc_nested_lo, class_nested=N.class_nested)
            if F is not None:
                for c in "abc":
                    r[f"ref_auc_{c}"] = F[f"ref_{c}"]
                    r[f"inc_{c}"], r[f"inc_lo_{c}"] = F[f"inc_{c}"], F[f"inc_lo_{c}"]
                    r[f"class_{c}"] = F[f"class_{c}"]
                r["ref_auc_HGB"] = F.ref_c
                r["combined_auc_HGB"] = F.ref_c + F.inc_c
                r["kept_in_IP2"] = "yes" if all(F[f"class_{c}"] == BEYOND for c in "abc") else "no"
            else:
                r["kept_in_IP2"] = "not computed"
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "seven_pairs.csv", index=False)
    f = lambda x: f"{x:.3f}" if pd.notna(x) else "—"
    lines = ["| set | gene | cancer | N | mutants | image AUC | ref L2 | ref HGB | combined (L2) | ΔAUC (95% CI) | BH q | ceiling < 0.5 | nested ΔAUC | kept in IP2 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        lines.append(f"| {r.set} | {r.gene} | {r.cancer} | {r.n} | {r.mutants} | {f(r.image_auc)} | {f(r.ref_auc_L2)} | "
                     f"{f(r.get('ref_auc_HGB'))} | {f(r.combined_auc_L2)} | {f(r.delta_auc)} ({f(r.delta_lo)}; {f(r.delta_hi)}) | "
                     f"{r.bh_q:.1e} | {'yes' if r.below_chance_ceiling else 'no'} | {f(r.get('inc_nested'))} | {r.kept_in_IP2} |")
    (OUT / "seven_pairs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
