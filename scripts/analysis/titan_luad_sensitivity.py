"""Request #5, sensitivity: LUAD restricted to patients whose TCGA expression subtype is KNOWN (2014 marker paper),
so that the "unknown subtype" level (cohort membership) cannot act as a proxy.

    .venv\\Scripts\\python.exe scripts/analysis/titan_luad_sensitivity.py

Same method as titan_pancancer.py --pheno v5 (same functions: TITAN mean embedding, hospital-grouped
StratifiedGroupKFold(5) x 3, image L2 LR C=0.1, v5 phenotype ceiling C=0.3, increment, proxies, classification),
on the subset only. Also reports the full-cohort v5 values for the same genes for comparison.
Output: reports/titan/titan_luad_sensitivity.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pancancer_ceiling_v2 as v2
import pancancer_phenotypes_v5 as p5
import titan_pancancer as tp

ROOT = Path(__file__).resolve().parents[2]
GENES = ["EGFR", "STK11", "KEAP1", "KRAS"]


def main():
    E = tp.titan_patients()
    code, pc = "LUAD", "luad_tcga_pan_can_atlas_2018"
    ph, sets = p5.phenotypes(code)
    seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
    ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
    full_n = len(ph)
    ph = ph[ph.expr_subtype != "NA"]
    print(f"LUAD TITAN cohort {full_n} -> known expression subtype {len(ph)}:", ph.expr_subtype.value_counts().to_dict())
    Xi = E.loc[ph.index].values
    site = np.array([p[5:7] for p in ph.index])
    X = {lv: v2.design(ph, v) for lv, v in sets.items()}
    strata = ph[["expr_subtype"]].astype(str).agg("|".join, axis=1).values
    entrez = json.loads((v2.DATA / "entrez.json").read_text())
    entrez = {**json.loads((v2.DATA / "kather_extra" / "entrez.json").read_text()), **entrez}
    mutated = {}
    for f in (v2.DATA / pc / "mutations.json", v2.DATA / "kather_extra" / f"{pc}_mutations.json"):
        for m in json.loads(f.read_text()):
            if m["mutationType"] not in tp.SKIP_MUT:
                mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
    prox = tp.proxies(ph, sets, Xi, site)
    rows = []
    for g in GENES:
        y = ph.index.isin(mutated.get(entrez[g], set())).astype(int)
        meta = {"cancer": code, "gene": g, "subset": "known expression subtype", "hypermutator_cancer": False,
                "vars_ext_plus": "+".join(sets["ext_plus"])}
        if y.sum() < v2.MIN_POS:
            print(f"{g}: only {y.sum()} mutants (< {v2.MIN_POS}), still computed but flagged")
        r = tp.one_pair(code, g, y, Xi, X, site, strata, prox, meta)
        r["below_min_mutants"] = bool(y.sum() < v2.MIN_POS)
        rows.append(r)
    t = pd.DataFrame(rows)
    t["significant"] = t.auc_lo > 0.5
    t["gap_no_tmb"] = t.auc - t.ceil_ext_plus
    t["class"] = t.apply(tp.classify, axis=1)
    full = pd.read_csv(ROOT / "reports/titan/titan_pancancer_v5.csv").query("cancer == 'LUAD' and gene in @GENES")
    full = full.assign(subset="all patients (v5)")
    out = pd.concat([full, t], ignore_index=True)
    out.to_csv(ROOT / "reports/titan/titan_luad_sensitivity.csv", index=False)
    cols = ["gene", "subset", "n", "pos", "auc", "auc_lo", "auc_hi", "ceil_ext_plus", "ceil_with_tmb", "inc", "inc_lo",
            "inc_hi", "class", "proxy_best", "proxy_best_auc", "within"]
    pd.set_option("display.width", 250)
    print(out.sort_values(["gene", "subset"])[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
