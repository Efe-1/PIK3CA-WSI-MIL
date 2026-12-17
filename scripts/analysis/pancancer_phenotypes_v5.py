"""Request #5: phenotype variables v5 = v4 (pancancer_ceiling_v2.phenotypes) + smoking + TCGA expression subtypes.

Added (fixed before results; v4 variables unchanged):
  smoking      LUAD, LUSC, BLCA, HNSC (+ CESC, ESCA, KICH, KIRC, KIRP, PAAD from 2026-12-14): never / current / former, from TCGA legacy clinical data
               (cBioPortal <study>_tcga, TOBACCO_SMOKING_HISTORY_INDICATOR; TCGA CDE 2181650:
               1 lifelong non-smoker, 2 current, 3/4/5 reformed smoker). Checked against the LUAD marker paper's
               text field (TCGAbiolinks luad.subtype): codes 1/2/3/4 match 100%.
  packyears    same cancers (dropped where < 30 smokers have a value): "never" for lifelong non-smokers, tertiles of SMOKING_PACK_YEARS among smokers,
               "NA" when unknown.
  expr_subtype TCGA marker-paper mRNA subtypes (TCGAbiolinks 2.42.0, R/sysdata.rda, tables <cancer>.subtype):
                 LUAD expression_subtype (TRU / prox.-inflam / prox.-prolif.; 2014, 230 patients)
                 LUSC Expression.Subtype (classical / basal / secretory / primitive; 2012, 178)
                 BLCA mRNA cluster (luminal-papillary ... neuronal; 2017, 412)
                 HNSC RNA (basal / mesenchymal / atypical / classical; 2015, 279)
                 SKCM RNASEQ.CLUSTER_CONSENHIER (immune / keratin / MITF-low; 2015, 333)
               Patients outside the marker-paper cohort get "NA" (its own category, as in v4).
               NOT used: SKCM MUTATIONSUBTYPES (defined by BRAF/RAS/NF1 mutation = circular), LUAD iCluster.
All added variables go into the "ext" level (with molecular subtype / MSI), so they are part of the main
no-TMB ceiling (ext_plus) and of with_tmb.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import pancancer_ceiling_v2 as v2

ROOT = Path(__file__).resolve().parents[2]
TB = ROOT / "data" / "external" / "tcgabiolinks"
SMOKING = {"LUAD", "LUSC", "BLCA", "HNSC",            # request #5 (2026-12-13)
           "CESC", "ESCA", "KICH", "KIRC", "KIRP", "PAAD"}  # added 2026-12-14 (same field, same coding)
_BASE = v2.phenotypes   # v4 variables; kept so that v2.phenotypes can be replaced by this function
EXPR = {"LUAD": ("luad.subtype.csv", "expression_subtype"), "LUSC": ("lusc.subtype.csv", "Expression.Subtype"),
        "BLCA": ("blca.subtype.csv", "mRNA cluster"), "HNSC": ("hnsc.subtype.csv", "RNA"),
        "SKCM": ("skcm.subtype.csv", "RNASEQ.CLUSTER_CONSENHIER")}
CODE = {"1": "never", "2": "current", "3": "former", "4": "former", "5": "former"}
TEXT = {"Lifelong Non-Smoker": "never", "Current Smoker": "current"}


def _legacy(code: str, attr: str) -> pd.Series:
    d = json.loads((v2.EXTRA / f"{code.lower()}_tcga_patient.json").read_text())
    return pd.Series({r["patientId"]: r["value"] for r in d if r["clinicalAttributeId"] == attr})


def smoking(code: str, idx) -> tuple[pd.Series, pd.Series]:
    raw = _legacy(code, "TOBACCO_SMOKING_HISTORY_INDICATOR")
    st = raw.map(lambda v: CODE.get(v) or TEXT.get(v) or ("former" if str(v).startswith("Current Reformed") else None))
    st = st.reindex(idx).fillna("NA")
    py = pd.to_numeric(_legacy(code, "SMOKING_PACK_YEARS"), errors="coerce").reindex(idx)
    smokers = py.notna() & st.isin(["current", "former"])
    pk = pd.Series("NA", index=idx, dtype=object)
    pk[st == "never"] = "never"
    if smokers.sum() >= 30:
        pk[smokers] = pd.qcut(py[smokers].rank(method="first"), 3, labels=["lo", "mid", "hi"]).astype(str)
    return st, pk


def expr_subtype(code: str, idx) -> pd.Series:
    f, col = EXPR[code]
    t = pd.read_csv(TB / f)
    v = t.set_index(t.columns[0])[col].astype(str).str.strip()
    v = v[~v.isin(["-", "ND", "NA", "nan", "N/A", ""])]
    v = v[~v.index.duplicated()]
    return v2.clean(v, idx)


def phenotypes(code: str):
    ph, sets = _BASE(code)
    add = []
    if code in SMOKING:
        ph["smoking"], ph["packyears"] = smoking(code, ph.index)
        add += ["smoking", "packyears"]
    if code in EXPR:
        ph["expr_subtype"] = expr_subtype(code, ph.index)
        add.append("expr_subtype")
    add = [c for c in add if ph[c][ph[c] != "NA"].nunique() >= 2]
    if add:
        morph, ext = sets["morph"], [c for c in sets["ext"] if c not in sets["morph"]]
        plus = [c for c in sets["ext_plus"] if c not in sets["ext"]]
        ext = ext + add
        sets = {"morph": morph, "ext": morph + ext, "ext_plus": morph + ext + plus,
                "with_tmb": morph + ext + plus + (["tmb"] if "tmb" in ph else [])}
    return ph, sets
