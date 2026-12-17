"""Phenotype ceiling v2: richer phenotype descriptions from legacy TCGA studies.

    python scripts/analysis/pancancer_ceiling_v2.py

Three nested phenotype descriptions (each variable: categories with <10 patients -> "other"):
  morph    : what a pathologist reads on H&E - histological type/variant, grade (or Gleason), primary vs metastasis,
             Clark level (melanoma)
  ext      : morph + molecular/expression subtype (PAM50, GBM expression, IDH/codel, HPV, EBV, MSI ...) + MSI status
  ext_plus : ext + hypoxia score and aneuploidy score tertiles (RNA/DNA-derived phenotypes with a visible correlate:
             necrosis, nuclear pleomorphism)
Output: reports/pancancer_ceiling/v2_table.csv, v2_scatter.png, printed summary.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pancancer_ceiling import pivot  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402


def ceiling_auc(X: np.ndarray, y: np.ndarray, repeats: int = 5, k: int = 3) -> float:
    """Out-of-fold AUC of an L2 logistic regression on one-hot phenotype variables (no image)."""
    aucs = []
    for r in range(repeats):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=r).split(X, y):
            m = LogisticRegression(C=0.3, max_iter=2000).fit(X[tr], y[tr])
            s[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, s))
    return float(np.mean(aucs))


def design(ph: pd.DataFrame, cols: list[str]) -> np.ndarray | None:
    if not cols:
        return None
    parts = [pd.get_dummies(ph[c], prefix=c, dtype=float) for c in cols]
    inter = [c for c in cols if c.startswith("histology")][:1] + [c for c in cols if c in ("subtype", "expr_subtype")][:1]
    if len(inter) == 2:  # subtype x histology interaction (e.g. LumA-lobular)
        parts.append(pd.get_dummies(ph[inter[0]] + "*" + ph[inter[1]], prefix="ix", dtype=float))
    return pd.concat(parts, axis=1).values

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "pancancer"
EXTRA = DATA / "extra"
OUT = ROOT / "reports" / "pancancer_ceiling"
STUDY = {"COAD": "coadread", "READ": "coadread"}
MIN_POS = 20


def load(study: str) -> pd.DataFrame:
    p, s = EXTRA / f"{study}_patient.json", EXTRA / f"{study}_sample.json"
    frames = [pivot(f, "patientId") for f in (p, s) if f.exists() and json.loads(f.read_text())]
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()


def clean(v: pd.Series, idx) -> pd.Series:
    v = v.reindex(idx).astype("object").where(lambda x: x.notna(), "NA").astype(str)
    v = v.where(~v.str.startswith("[") & ~v.isin(["GX", "Unknown", "NA", "nan"]), "NA")
    counts = v.value_counts()
    rare = counts[counts < 10].index
    return v.where(~v.isin(rare) | (v == "NA"), "other")


def tertile(x: pd.Series, idx) -> pd.Series:
    x = pd.to_numeric(x.reindex(idx), errors="coerce")
    q = pd.qcut(x.rank(method="first"), 3, labels=["lo", "mid", "hi"]).astype(str)
    return q.where(x.notna(), "NA")


def phenotypes(code: str) -> tuple[pd.DataFrame, dict]:
    pc = STUDY.get(code, code.lower())
    pan = DATA / f"{pc}_tcga_pan_can_atlas_2018"
    P, S = pivot(pan / "patient.json", "patientId"), pivot(pan / "sample.json", "patientId")
    L = load(pc + "_tcga")
    idx = sorted(set(P.index) | set(S.index))
    if code in ("COAD", "READ"):
        onc = S.get("ONCOTREE_CODE", pd.Series(dtype=str)).reindex(idx).fillna("")
        idx = [i for i, o in zip(idx, onc) if o.startswith("READ") == (code == "READ")]
    col = {}

    def pick(*cands):
        for frame, name in cands:
            if name in frame and frame[name].notna().sum() > 0:
                return frame[name]
        return None

    # morphology
    hist = [x for x in (pick((S, "CANCER_TYPE_DETAILED")), pick((L, "HISTOLOGICAL_DIAGNOSIS")),
                        pick((L, "HISTOLOGICAL_SUBTYPE")) if code in ("BLCA", "SARC") else None) if x is not None]
    if code == "LUAD":
        hist.append(pick((load("luad_tcga_pub"), "HISTOLOGICAL_SUBTYPE")))
    for i, h in enumerate(hist):
        if h is not None:
            col[f"histology{i}"] = clean(h, idx)
    if code == "PRAD":
        g1 = pd.to_numeric(L.get("GLEASON_PATTERN_PRIMARY"), errors="coerce")
        g2 = pd.to_numeric(L.get("GLEASON_PATTERN_SECONDARY"), errors="coerce")
        col["grade"] = clean((g1 + g2).astype("Int64").astype(str).str.replace("<NA>", "NA"), idx)
    else:
        g = pick((P, "GRADE"), (S, "GRADE"), (L, "GRADE"))
        if g is not None:
            col["grade"] = clean(g, idx)
    st = pick((L, "SAMPLE_TYPE"))
    if st is not None:
        col["sample_type"] = clean(st, idx)
    if code == "SKCM":
        col["clark"] = clean(L.get("CLARK_LEVEL_AT_DIAGNOSIS"), idx)
    morph = [k for k, v in col.items() if v[v != "NA"].nunique() >= 2]
    # molecular / expression subtype
    ext = []
    sub = pick((P, "SUBTYPE"))
    if sub is not None:
        col["subtype"] = clean(sub, idx); ext.append("subtype")
    if code == "GBM":
        col["expr_subtype"] = clean(load("gbm_tcga_pub2013").get("EXPRESSION_SUBTYPE"), idx); ext.append("expr_subtype")
    if code == "HNSC":
        col["hpv"] = clean(load("hnsc_tcga_pub").get("HPV_STATUS"), idx); ext.append("hpv")
    msi = pick((S, "MSI_SENSOR_SCORE"))
    if msi is not None:
        m = pd.to_numeric(msi, errors="coerce")
        col["msi"] = clean((m > 10).map({True: "MSI-H", False: "MSS"}).where(m.notna()), idx); ext.append("msi")
    ext = [k for k in ext if col[k][col[k] != "NA"].nunique() >= 2]
    plus = []
    for name, src, key in (("hypoxia", P, "BUFFA_HYPOXIA_SCORE"), ("aneuploidy", S, "ANEUPLOIDY_SCORE")):
        if key in src:
            col[name] = tertile(src[key], idx); plus.append(name)
    if "TMB_NONSYNONYMOUS" in S:
        col["tmb"] = tertile(S["TMB_NONSYNONYMOUS"], idx)
    ph = pd.DataFrame(col, index=idx)
    return ph, {"morph": morph, "ext": morph + ext, "ext_plus": morph + ext + plus,
                "with_tmb": morph + ext + plus + (["tmb"] if "tmb" in col else [])}


def main() -> None:
    ar = pd.read_csv(DATA / "arslan_genes.csv")
    entrez = json.loads((DATA / "entrez.json").read_text())
    rows = []
    for code, sub in ar.groupby("cancer"):
        pc = STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        if not (DATA / pc / "mutations.json").exists():
            continue
        ph, sets = phenotypes(code)
        seq = {s[:12] for s in json.loads((DATA / pc / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq)]
        mutated = {}
        for m in json.loads((DATA / pc / "mutations.json").read_text()):
            if m["mutationType"] not in ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA"):
                mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        strata = {k: design(ph, v) for k, v in sets.items()}
        for _, r in sub[sub.n_pos >= MIN_POS].iterrows():
            e = entrez.get(r.gene)
            if e is None:
                continue
            y = ph.index.isin(mutated.get(e, set())).astype(int)
            row = {**r.to_dict(), "pos_tcga": int(y.sum()), **{f"vars_{k}": "+".join(v) for k, v in sets.items()}}
            for k in sets:
                row["ceil_" + k] = ceiling_auc(strata[k], y) if (strata[k] is not None and y.sum() >= MIN_POS) else np.nan
            rows.append(row)
        print(f"{code:5s} morph={'+'.join(sets['morph']) or '-':45s} +ext={'+'.join(v for v in sets['ext'] if v not in sets['morph']) or '-'}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "v3_table.csv", index=False)
    print(f"\n{len(t)} gene x cancer pairs with >= {MIN_POS} mutants")
    for k, lab in (("morph", "H&E morphology only"), ("ext", "+ molecular subtype, MSI"), ("ext_plus", "+ hypoxia, aneuploidy"), ("with_tmb", "+ mutation burden (TMB)")):
        q = t.dropna(subset=["ceil_" + k]); gap = q.auc - q["ceil_" + k]
        big = q.n_pos >= 50
        print(f"[{lab:28s}] pairs={len(q)}  median image {q.auc.median():.3f}  median ceiling {q['ceil_'+k].median():.3f}  "
              f"image<=ceil+0.02: {(gap <= 0.02).mean():.0%}  (>=50 mutants: {(gap[big] <= 0.02).mean():.0%} of {big.sum()})  "
              f"image>ceil+0.05: {(gap > 0.05).mean():.0%}")
    t["best"] = t[["ceil_morph", "ceil_ext", "ceil_ext_plus"]].max(axis=1)
    t["gap"] = t.auc - t.ceil_ext_plus
    print("\nby cancer (ceiling = ext_plus):")
    print(t.groupby("cancer").agg(pairs=("gene", "size"), image=("auc", "median"), morph=("ceil_morph", "median"),
                                  ext=("ceil_ext", "median"), ext_plus=("ceil_ext_plus", "median"),
                                  share_le=("gap", lambda g: (g <= 0.02).mean())).round(3).to_string())
    print("\npairs where image beats the richest phenotype ceiling by > 0.05 (n_pos >= 30):")
    print(t[(t.gap > 0.05) & (t.n_pos >= 30)].sort_values("gap", ascending=False)[
        ["cancer", "gene", "n_pos", "auc", "ceil_morph", "ceil_ext", "ceil_ext_plus", "gap"]].round(3).to_string(index=False))

    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    for ax, (k, lab) in zip(axs, (("morph", "H&E morphology only\n(histological type, grade, Gleason, sample type)"),
                                  ("ext", "+ molecular subtype & MSI"), ("ext_plus", "+ hypoxia & aneuploidy"))):
        q = t.dropna(subset=["ceil_" + k]); share = ((q.auc - q["ceil_" + k]) <= 0.02).mean()
        ax.scatter(q["ceil_" + k], q.auc, s=6 + q.n_pos / 4, alpha=.4, c="#2a6fb0", edgecolors="none")
        ax.plot([.35, 1], [.35, 1], "k:", lw=1); ax.set_xlim(.35, 1); ax.set_ylim(.35, 1)
        ax.set_title(f"{lab}\n{len(q)} pairs · image ≤ ceiling(+0.02): {share:.0%}", fontsize=10)
        ax.set_xlabel("phenotype-only ceiling (no image)")
    axs[0].set_ylabel("published image AUC (Arslan et al. 2024)")
    fig.suptitle("The more completely the phenotype is described, the less the image adds", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "v3_scatter.png", dpi=200)


if __name__ == "__main__":
    main()
