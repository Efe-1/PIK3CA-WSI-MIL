"""Compute strictly leak-free nested increments for all 6 positive controls
(confirmatory: COAD/STAD/UCEC MSI-H vs MSS and THCA RET fusion;
 exploratory: LIHC CTNNB1 and THCA BRAF pulled from titan_nested_bh_445.csv).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import chief_fusion as cf
import pancancer_ceiling_v2 as v2
import pancancer_phenotypes_v5 as p5
import phase2_unified_445 as p2
import titan_pancancer as tp

ROOT = Path(__file__).resolve().parents[2]
PAPER_BULG = ROOT.parent / "paper" / "01_bulgular"
DROP_MSI = {"msi", "subtype"}


def run_confirmatory(code: str, gene: str, ph: pd.DataFrame, sets: dict, Xi: np.ndarray, y: np.ndarray, site: np.ndarray):
    Xa = v2.design(ph, sets["ext_plus"])
    Xp = pd.concat([pd.get_dummies(ph[c], prefix=c, dtype=float) for c in sets["ext_plus"]], axis=1).values
    meta = {"cancer": code, "gene": gene, "n": int(len(y)), "pos": int(y.sum()), "auc": 0.5}
    res = p2.run_pair(code, gene, y, Xi, Xa, Xp, site, meta, timing_detail=True)
    auc_img = float(res["auc_check"])
    ref_l2 = float(res["ref_l2"])
    inc_lo = float(res["inc_lo_l2"])
    inc_hi = float(res["inc_hi_l2"])
    cls_l2 = p2.classify(auc_img, ref_l2, inc_lo, inc_hi)
    cls_best = p2.classify(auc_img, float(res["ref_best"]), float(res["inc_lo_best"]), float(res["inc_hi_best"]))
    return {
        "group": "confirmatory",
        "cancer": code,
        "gene": gene,
        "n": int(len(y)),
        "pos": int(y.sum()),
        "auc": auc_img,
        "ceil": ref_l2,
        "inc_nested": float(res["inc_l2"]),
        "inc_nested_lo": inc_lo,
        "inc_nested_hi": inc_hi,
        "margin_vs_max": auc_img - max(ref_l2, 0.5),
        "class_nested": cls_l2,
        "ref_best": float(res["ref_best"]),
        "inc_best": float(res["inc_best"]),
        "class_best": cls_best,
    }


def main():
    E = tp.titan_patients()
    rows = []

    # 1. Confirmatory MSI-H vs MSS controls (drop msi & subtype from ceiling)
    for code in ["COAD", "STAD", "UCEC"]:
        pc = v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        ph, sets = p5.phenotypes(code)
        seq = {s[:12] for s in json.loads((v2.DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq) & ph.index.isin(E.index) & ph.msi.isin(["MSI-H", "MSS"])]
        y = (ph.msi == "MSI-H").astype(int).values
        sets = {k: [c for c in v if c not in DROP_MSI] for k, v in sets.items()}
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        rows.append(run_confirmatory(code, "MSI-H vs MSS", ph, sets, Xi, y, site))

    # 2. Confirmatory THCA RET fusion control
    fus = cf.fusion_calls()
    sub = fus[(fus.cancer == "THCA") & (fus.gene == "RET")]
    study = sub.study.iloc[0]
    ph, sets = p5.phenotypes("THCA")
    rna = cf.rna_patients(study)
    ph = ph[ph.index.isin(rna) & ph.index.isin(E.index)]
    pos_set = set(sub.patient) & set(ph.index)
    y = ph.index.isin(pos_set).astype(int)
    Xi = E.loc[ph.index].values
    site = np.array([p[5:7] for p in ph.index])
    rows.append(run_confirmatory("THCA", "RET fusion", ph, sets, Xi, y, site))

    # 3. Exploratory controls directly from titan_nested_bh_445.csv
    t445 = pd.read_csv(PAPER_BULG / "titan_nested_bh_445.csv")
    for c, g in [("LIHC", "CTNNB1"), ("THCA", "BRAF")]:
        r = t445[(t445.cancer == c) & (t445.gene == g)].iloc[0]
        rows.append({
            "group": "exploratory",
            "cancer": c,
            "gene": g,
            "n": int(r.n),
            "pos": int(r.pos),
            "auc": float(r.auc),
            "ceil": float(r.ref_l2),
            "inc_nested": float(r.inc_nested),
            "inc_nested_lo": float(r.inc_nested_lo),
            "inc_nested_hi": float(r.inc_nested_hi),
            "margin_vs_max": float(r.auc - max(r.ref_l2, 0.5)),
            "class_nested": str(r.class_nested),
            "ref_best": float(r.ref_best),
            "inc_best": float(r.inc_best),
            "class_best": str(r.class_best),
        })

    df = pd.DataFrame(rows)
    out_code = ROOT / "reports" / "v05_clean" / "positive_controls_nested.csv"
    out_paper = PAPER_BULG / "positive_controls_nested.csv"
    df.to_csv(out_code, index=False)
    df.to_csv(out_paper, index=False)
    cols = ["group", "cancer", "gene", "n", "pos", "auc", "ceil", "inc_nested", "inc_nested_lo", "inc_nested_hi", "margin_vs_max", "class_nested", "class_best"]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
