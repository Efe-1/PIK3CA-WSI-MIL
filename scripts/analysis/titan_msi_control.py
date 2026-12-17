"""MSI positive control (researcher request 2026-12-14): can the same TITAN + logistic-regression pipeline detect
MSI-H vs MSS beyond the phenotype-only ceiling, in COAD, READ, STAD, UCEC?

    .venv\\Scripts\\python.exe scripts/analysis/titan_msi_control.py

Label : MSI-H = MSIsensor score > 10, MSS = <= 10 (the same definition as the "msi" phenotype variable of v2);
        patients without a score are left out. Sequenced PanCancer patients with a TITAN embedding.
Pipeline: identical functions to titan_pancancer.py (tp.one_pair: hospital-grouped StratifiedGroupKFold(5) x 3,
        image = standardised TITAN mean embedding + L2 LR C=0.1, ceiling L2 LR C=0.3, increment, proxies, classes).
Ceiling (fixed before results, circular-variable rule of v4): every variable defined by MSI is removed:
        the "msi" variable itself and the molecular "subtype" (contains MSI / HM-SNV / POLE classes).
        Main ceiling = morphology + hypoxia + aneuploidy (+ v5 additions, none for these cancers).
        The "+TMB" ceiling is reported but flagged as partly circular (MSI-H tumours are hypermutated).
Expectation (written before results): the image passes the no-TMB ceiling and is classified "beyond phenotype".
Output: reports/titan/titan_msi_control.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pancancer_ceiling_v2 as v2
import pancancer_phenotypes_v5 as p5
import titan_pancancer as tp

ROOT = Path(__file__).resolve().parents[2]
DROP = {"msi", "subtype"}


def main():
    E = tp.titan_patients()
    rows = []
    for code in ["COAD", "READ", "STAD", "UCEC"]:
        pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = p5.phenotypes(code)
        seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index) & ph.msi.isin(["MSI-H", "MSS"])]
        y = (ph.msi == "MSI-H").astype(int).values
        sets = {k: [c for c in v if c not in DROP] for k, v in sets.items()}
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        strata = ph["histology0"].astype(str).values if "histology0" in ph else None
        prox = tp.proxies(ph, sets, Xi, site)
        meta = {"cancer": code, "gene": "MSI-H vs MSS", "hypermutator_cancer": True,
                "vars_ext_plus": "+".join(sets["ext_plus"]), "vars_with_tmb": "+".join(sets["with_tmb"])}
        print(f"{code}: n={len(y)} MSI-H={y.sum()}  ceiling vars (no TMB): {sets['ext_plus']}", flush=True)
        if y.sum() < v2.MIN_POS:
            rows.append({**meta, "n": len(y), "pos": int(y.sum()), "note": f"< {v2.MIN_POS} MSI-H: insufficient sample"})
            continue
        r = tp.one_pair(code, "MSI", y, Xi, X, site, strata, prox, meta)
        rows.append(r)
    t = pd.DataFrame(rows)
    ok = t.auc.notna() if "auc" in t else pd.Series(False, index=t.index)
    t.loc[ok, "significant"] = t.loc[ok, "auc_lo"] > 0.5
    t.loc[ok, "gap_no_tmb"] = t.loc[ok, "auc"] - t.loc[ok, "ceil_ext_plus"]
    t.loc[ok, "gap_tmb"] = t.loc[ok, "auc"] - t.loc[ok, "ceil_with_tmb"]
    t.loc[ok, "passes_no_tmb"] = t.loc[ok, "gap_no_tmb"] > 0.02
    t.loc[ok, "class"] = t[ok].apply(tp.classify, axis=1)
    t.to_csv(ROOT / "reports/titan/titan_msi_control.csv", index=False)
    cols = [c for c in ["cancer", "n", "pos", "auc", "auc_lo", "auc_hi", "ceil_morph", "ceil_ext_plus", "ceil_with_tmb",
                        "inc", "inc_lo", "inc_hi", "passes_no_tmb", "class", "proxy_best", "proxy_best_auc", "within",
                        "vars_ext_plus", "note"] if c in t]
    pd.set_option("display.width", 250)
    print(t[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
