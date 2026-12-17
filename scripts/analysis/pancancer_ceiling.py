"""Phenotype ceiling vs published image AUC, for every gene x cancer in Arslan et al. 2024.

    python scripts/analysis/pancancer_ceiling.py

Phenotype ceiling = AUC of a model that never looks at the image: every patient gets the mutation rate of
his/her visible-phenotype stratum (molecular subtype x histological type x grade x MSI status), with the rates
estimated on the other folds (3-fold CV like Arslan, 5 repeats, shrunk toward the cancer-wide rate).
If image AUC ~ ceiling, the image model adds nothing beyond knowing the phenotype.
Output: reports/pancancer_ceiling/ (table.csv, scatter.png, summary.md)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "pancancer"
OUT = ROOT / "reports" / "pancancer_ceiling"
STUDY = {"COAD": "coadread", "READ": "coadread"}
MIN_POS = 20


def pivot(path: Path, key: str) -> pd.DataFrame:
    rows = json.loads(path.read_text())
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).pivot_table(index=key, columns="clinicalAttributeId", values="value", aggfunc="first")


def phenotype_table(study: str, code: str) -> pd.DataFrame:
    d = DATA / study
    P, S = pivot(d / "patient.json", "patientId"), pivot(d / "sample.json", "patientId")
    ph = pd.DataFrame(index=sorted(set(P.index) | set(S.index)))
    if code in ("COAD", "READ"):   # keep only the organ Arslan used
        site = S.get("CANCER_TYPE_DETAILED", pd.Series(dtype=str)).reindex(ph.index).fillna("")
        oncotree = S.get("ONCOTREE_CODE", pd.Series(dtype=str)).reindex(ph.index).fillna("")
        keep = oncotree.str.startswith("READ") if code == "READ" else ~oncotree.str.startswith("READ")
        ph = ph[keep.values]
    cols = {}
    if "SUBTYPE" in P:
        cols["subtype"] = P["SUBTYPE"]
    if "CANCER_TYPE_DETAILED" in S:
        cols["histology"] = S["CANCER_TYPE_DETAILED"]
    for src in (P, S):
        if "GRADE" in src and "grade" not in cols:
            cols["grade"] = src["GRADE"]
    if "MSI_SENSOR_SCORE" in S:
        msi = pd.to_numeric(S["MSI_SENSOR_SCORE"], errors="coerce")
        cols["msi"] = (msi > 10).map({True: "MSI-H", False: "MSS"}).where(msi.notna())
    for k, v in cols.items():
        v = v.reindex(ph.index).astype("object").where(lambda s: s.notna(), "NA").astype(str)
        v = v.where(~v.str.startswith("["), "NA")
        if v[v != "NA"].nunique() >= 2:                      # informative only
            ph[k] = v
    return ph


def ceiling_auc(strata: np.ndarray, y: np.ndarray, repeats: int = 5, k: int = 3, shrink: float = 5.0) -> float:
    aucs = []
    for r in range(repeats):
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=r).split(strata, y):
            base = y[tr].mean()
            g = pd.DataFrame({"s": strata[tr], "y": y[tr]}).groupby("s").y.agg(["sum", "count"])
            rate = (g["sum"] + shrink * base) / (g["count"] + shrink)
            s[te] = pd.Series(strata[te]).map(rate).fillna(base).values
        aucs.append(roc_auc_score(y, s))
    return float(np.mean(aucs))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ar = pd.read_csv(DATA / "arslan_genes.csv")
    entrez = json.loads((DATA / "entrez.json").read_text())
    rows = []
    for code, sub in ar.groupby("cancer"):
        study = STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        if not (DATA / study / "mutations.json").exists():
            continue
        ph = phenotype_table(study, code)
        seq = {s[:12] for s in json.loads((DATA / study / "sequenced.json").read_text())}
        ph = ph[ph.index.isin(seq)]
        sets = {"morph": [c for c in ["histology", "grade"] if c in ph],
                "ext": [c for c in ["subtype", "histology", "grade", "msi"] if c in ph]}
        muts = json.loads((DATA / study / "mutations.json").read_text())
        mutated = {}
        for m in muts:
            if m["mutationType"] not in ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA"):
                mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
        strata = {k: (ph[f].agg("|".join, axis=1).values if f else None) for k, f in sets.items()}
        for _, r in sub.iterrows():
            e = entrez.get(r.gene)
            if e is None:
                continue
            y = ph.index.isin(mutated.get(e, set())).astype(int)
            row = {**r.to_dict(), "phen_morph": "+".join(sets["morph"]), "phenotypes": "+".join(sets["ext"]),
                   "n_tcga": len(y), "pos_tcga": int(y.sum())}
            for k in sets:
                row["ceiling_" + k] = ceiling_auc(strata[k], y) if (y.sum() >= MIN_POS and strata[k] is not None) else np.nan
            rows.append(row)
        print(f"{code:5s} morph={'+'.join(sets['morph']) or '-':18s} extended={'+'.join(sets['ext']) or '-':30s} genes={len(sub)}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "table.csv", index=False)
    t["ceiling"] = t["ceiling_ext"]
    for k, lab in (("morph", "histology+grade only"), ("ext", "subtype+histology+grade+MSI")):
        q = t.dropna(subset=["ceiling_" + k]); q = q[q.n_pos >= MIN_POS]
        g = q.auc - q["ceiling_" + k]
        print(f"[{lab}] pairs={len(q)}  median image {q.auc.median():.3f}  median ceiling {q['ceiling_'+k].median():.3f}  "
              f"image <= ceiling+0.02: {(g <= 0.02).mean():.0%}   image > ceiling+0.05: {(g > 0.05).mean():.0%}")
    ok = t.dropna(subset=["ceiling"])
    ok = ok[ok.n_pos >= MIN_POS]
    ok["gap"] = ok.auc - ok.ceiling
    print(f"\ngene x cancer pairs with >= {MIN_POS} mutants and informative phenotypes: {len(ok)}")
    print(ok[["auc", "ceiling", "gap"]].describe().round(3).to_string())
    print("Spearman(image AUC, ceiling) =", round(ok.auc.corr(ok.ceiling, method="spearman"), 3),
          " Pearson =", round(ok.auc.corr(ok.ceiling), 3))
    for thr in (0.70, 0.75, 0.80):
        hi = ok[ok.auc >= thr]
        print(f"image AUC >= {thr}: {len(hi)} pairs, of which ceiling >= {thr - 0.05}: {(hi.ceiling >= thr - 0.05).sum()}")
    print("\nlargest positive gaps (image clearly beyond phenotype):")
    print(ok.sort_values("gap", ascending=False).head(15)[["cancer", "gene", "n_pos", "auc", "ceiling", "gap", "phenotypes"]].round(3).to_string(index=False))
    print("\nby cancer:")
    print(ok.groupby("cancer").agg(pairs=("gene", "size"), image=("auc", "median"), ceiling=("ceiling", "median"),
                                   gap=("gap", "median"), phen=("phenotypes", "first")).round(3).to_string())
    ok.to_csv(OUT / "table_analysed.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    for c, g in ok.groupby("cancer"):
        ax.scatter(g.ceiling, g.auc, s=10 + g.n_pos / 3, alpha=0.6, label=c)
    ax.plot([0.4, 1], [0.4, 1], "k:", lw=1)
    ax.set_xlim(0.4, 1); ax.set_ylim(0.4, 1)
    ax.set_xlabel("phenotype ceiling (no image: subtype x histology x grade x MSI)")
    ax.set_ylabel("published image AUC (Arslan et al. 2024)")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    ax.set_title(f"{len(ok)} gene x cancer pairs, Spearman {ok.auc.corr(ok.ceiling, method='spearman'):.2f}")
    fig.tight_layout(); fig.savefig(OUT / "scatter.png", dpi=200)


if __name__ == "__main__":
    main()
