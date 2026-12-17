"""Request #18, positive controls: the MLP version (titan_mlp.one_pair_mlp) of the MSI control
(titan_msi_control.py: COAD, READ, STAD, UCEC; MSI-H = MSIsensor > 10; msi and subtype removed from the ceiling)
and of the THCA RET fusion (chief_fusion.py: PanCancer Atlas fusion calls, RNA-seq patients).
Targets, phenotypes and folds are built exactly as in those scripts. Output: reports/titan_mlp/titan_mlp_controls.csv
Usage: .venv\\Scripts\\python.exe scripts/analysis/titan_mlp_controls.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pancancer_ceiling_v2 as v2  # noqa: E402
import pancancer_phenotypes_v5 as p5  # noqa: E402
import titan_pancancer as tp  # noqa: E402
import titan_msi_control as mc  # noqa: E402
import chief_fusion as cf  # noqa: E402
from titan_mlp import one_pair_mlp  # noqa: E402


def main():
    E = tp.titan_patients()
    rows = []
    for code in ["COAD", "READ", "STAD", "UCEC"]:
        pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = p5.phenotypes(code)
        seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index) & ph.msi.isin(["MSI-H", "MSS"])]
        y = (ph.msi == "MSI-H").astype(int).values
        if y.sum() < v2.MIN_POS:
            rows.append({"cancer": code, "gene": "MSI-H vs MSS", "n": len(y), "pos": int(y.sum()),
                         "note": "insufficient sample"}); continue
        sets = {k: [c for c in v if c not in mc.DROP] for k, v in sets.items()}
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        strata = ph["histology0"].astype(str).values if "histology0" in ph else None
        rows.append(one_pair_mlp(code, "MSI", y, E.loc[ph.index].values, X, np.array([p[5:7] for p in ph.index]),
                                 strata, {}, {"cancer": code, "gene": "MSI-H vs MSS"}))
    fus = cf.fusion_calls()
    sub = fus[(fus.cancer == "THCA") & (fus.gene == "RET")]
    ph, sets = p5.phenotypes("THCA")
    ph = ph[ph.index.isin(cf.rna_patients(sub.study.iloc[0])) & ph.index.isin(E.index)]
    y = ph.index.isin(set(sub.patient)).astype(int)
    hcol = next((h for h in ("histology1", "histology0", "histology2") if h in ph), None)
    X = {lv: v2.design(ph, v) for lv, v in sets.items()}
    rows.append(one_pair_mlp("THCA", "RET", y, E.loc[ph.index].values, X, np.array([p[5:7] for p in ph.index]),
                             ph[hcol].astype(str).values if hcol else None, {}, {"cancer": "THCA", "gene": "RET fusion"}))
    t = pd.DataFrame(rows)
    ok = t.auc.notna()
    t.loc[ok, "significant"] = t.loc[ok, "auc_lo"] > 0.5
    t.loc[ok, "gap_no_tmb"] = t.loc[ok, "auc"] - t.loc[ok, "ceil_ext_plus"]
    t.loc[ok, "class"] = t[ok].apply(tp.classify, axis=1)
    out = tp.ROOT / "reports" / "titan_mlp"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "titan_mlp_controls.csv", index=False)
    print(t[["cancer", "gene", "n", "pos", "auc", "auc_lin", "ceil_ext_plus", "inc", "inc_lo", "inc_hi", "class"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
