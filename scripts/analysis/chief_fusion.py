"""Request #16: CHIEF "targeted therapy" fusion genes (ALK, NTRK1/2/3, RET, ROS1) - label definition, TCGA fusion
counts, and the phenotype-only ceiling.

    .venv\\Scripts\\python.exe scripts/analysis/chief_fusion.py

Inputs
- data/external/chief2024/si_table18_training_counts.csv : CHIEF Supplementary Table 18 ("training datasets for
  predicting targeted-therapy-related genetic mutations": slides, mutated, wild-type). Extracted from the text layer of
  MOESM1_SI.pdf (a table, not a figure).
- reports/v5/chief2024/chief2024_table.csv : CHIEF AUCs (Source Data Fig. 3) + our v5 ceilings with the MUTATION label.
- data/pancancer/fusions/<study>_sv.json : TCGA PanCanAtlas fusion calls (chief_fusion_fetch.py).
- Denominator for fusions: patients with RNA-seq (cBioPortal sample list <study>_rna_seq_v2_mrna), since the
  PanCanAtlas fusion calls are RNA-based; fetched here.
Steps (fixed before results)
1. Label definition: CHIEF's "mutated" count vs our mutation count and our fusion count per gene x cancer.
2. Fusion counts per cancer x gene (either partner), and their histology distribution.
3. Mutation-label pairs: CHIEF AUC vs v5 ceilings (no TMB / TMB), the same rule as #12 (did not pass = AUC <= ceiling
   + 0.02). Pairs with < 10 positives flagged "insufficient sample"; ceilings exist only for >= 20 positives (MIN_POS).
4. Fusion-label pairs with >= 20 fusion-positive patients: TITAN image AUC, v5 ceilings and increment with the #6
   pipeline (titan_pancancer.one_pair). Fewer -> "insufficient sample", nothing computed.
Outputs: reports/chief2024/chief_fusion_pairs.csv, chief_fusion_counts.csv, chief_fusion_histology.csv,
         chief_fusion_titan.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import pancancer_ceiling_v2 as v2
import pancancer_phenotypes_v5 as p5
import titan_pancancer as tp
from pancancer_fetch import API, get

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "chief2024"
FUS = ROOT / "data" / "pancancer" / "fusions"
GENES = ["ALK", "NTRK1", "NTRK2", "NTRK3", "RET", "ROS1"]


def rna_patients(study: str) -> set[str]:
    f = FUS / f"{study}_rna_patients.json"
    if not f.exists():
        ids = get(f"{API}/sample-lists/{study}_rna_seq_v2_mrna")["sampleIds"]
        f.write_text(json.dumps(sorted({s[:12] for s in ids})))
    return set(json.loads(f.read_text()))


def fusion_calls() -> pd.DataFrame:
    rows = []
    for f in sorted(FUS.glob("*_sv.json")):
        study = f.name.replace("_sv.json", "")
        for r in json.loads(f.read_text()):
            for g in {r.get("site1HugoSymbol"), r.get("site2HugoSymbol")} & set(GENES):
                rows.append({"study": study, "cancer": study.split("_")[0].upper(), "gene": g,
                             "patient": r["patientId"], "event": r.get("eventInfo")})
    return pd.DataFrame(rows).drop_duplicates(["study", "gene", "patient"])


def main() -> None:
    fus = fusion_calls()
    t18 = pd.read_csv(ROOT / "data/external/chief2024/si_table18_training_counts.csv")
    t18 = t18[t18.gene.isin(GENES)]
    ch = pd.read_csv(ROOT / "reports/v5/chief2024/chief2024_table.csv")
    ch = ch[ch.gene.isin(GENES) & (ch.sheet == "targeted")]

    # 2. fusion counts with RNA denominators
    counts = []
    for study in sorted({f.name.replace("_sv.json", "") for f in FUS.glob("*_sv.json")}):
        rna = rna_patients(study)
        c = study.split("_")[0].upper()
        for g in GENES:
            pts = set(fus[(fus.study == study) & (fus.gene == g)].patient) & rna
            ev = fus[(fus.study == study) & (fus.gene == g) & fus.patient.isin(rna)].event.tolist()
            counts.append({"cancer": c, "gene": g, "rna_patients": len(rna), "fusion_pos": len(pts),
                           "events": "; ".join(sorted(set(e for e in ev if e)))})
    counts = pd.DataFrame(counts)
    counts.to_csv(OUT / "chief_fusion_counts.csv", index=False)

    # 1 + 3. per CHIEF pair
    pairs = ch.merge(t18.rename(columns={"slides": "chief_slides", "mutated": "chief_mutated"})[["cancer", "gene", "chief_slides", "chief_mutated"]],
                     on=["cancer", "gene"], how="left").merge(
        counts[["cancer", "gene", "rna_patients", "fusion_pos"]], on=["cancer", "gene"], how="left")
    pairs["label_size_flag"] = np.where(pairs.pos_tcga < 10, "insufficient sample (<10 mutants)", "")
    pairs["ceil_no_tmb"] = pairs.ceilsite_ext_plus
    pairs["ceil_tmb"] = pairs.ceilsite_with_tmb
    pairs["did_not_pass_no_tmb"] = np.where(pairs.ceil_no_tmb.notna(), pairs.auc <= pairs.ceil_no_tmb + 0.02, np.nan)
    pairs["did_not_pass_tmb"] = np.where(pairs.ceil_tmb.notna(), pairs.auc <= pairs.ceil_tmb + 0.02, np.nan)
    keep = ["cancer", "gene", "auc", "auc_lo", "auc_hi", "auc_external", "chief_slides", "chief_mutated", "n_tcga",
            "pos_tcga", "rna_patients", "fusion_pos", "label_size_flag", "hypermutator_cancer", "mut_share_in_msi_pole",
            "hm_associated", "ceil_no_tmb", "ceil_tmb", "did_not_pass_no_tmb", "did_not_pass_tmb", "significant"]
    pairs = pairs[keep].sort_values(["cancer", "gene"])
    pairs.to_csv(OUT / "chief_fusion_pairs.csv", index=False)

    # 2b. histology of fusion-positive patients + 4. TITAN for fusion labels with >= MIN_POS
    E = tp.titan_patients()
    hist, titan = [], []
    for (c, g), sub in fus.groupby(["cancer", "gene"]):
        study = sub.study.iloc[0]
        code = c if c != "COADREAD" else "COAD"
        try:
            ph, sets = p5.phenotypes(code)
        except Exception as e:  # cancer without a phenotype table
            print(c, "no phenotype table:", e); continue
        rna = rna_patients(study)
        ph = ph[ph.index.isin(rna)]
        pos = set(sub.patient) & set(ph.index)
        hcol = next((h for h in ("histology1", "histology0", "histology2") if h in ph), None)
        if hcol:
            vc = ph.loc[sorted(pos), hcol].value_counts()
            base = ph[hcol].value_counts(normalize=True)
            for h, n in vc.items():
                hist.append({"cancer": c, "gene": g, "histology": h, "fusion_pos": int(n),
                             "share_of_fusions": n / len(pos), "share_in_cancer": base.get(h, np.nan)})
        ph = ph[ph.index.isin(E.index)]
        y = ph.index.isin(pos).astype(int)
        meta = {"cancer": c, "gene": g + " fusion", "vars_ext_plus": "+".join(sets["ext_plus"])}
        if y.sum() < v2.MIN_POS:
            titan.append({**meta, "n": len(y), "pos": int(y.sum()),
                          "note": f"insufficient sample (< {v2.MIN_POS} fusion-positive with TITAN embedding)"})
            continue
        Xi = E.loc[ph.index].values
        site = np.array([p[5:7] for p in ph.index])
        X = {lv: v2.design(ph, v) for lv, v in sets.items()}
        strata = ph[hcol].astype(str).values if hcol else None
        prox = tp.proxies(ph, sets, Xi, site)
        r = tp.one_pair(c, g, y, Xi, X, site, strata, prox, meta)
        r["class"] = tp.classify(pd.Series(r))
        titan.append(r)
        print(f"{c} {g} fusion: n={len(y)} pos={y.sum()} auc={r['auc']:.3f} ceil={r['ceil_ext_plus']:.3f} "
              f"inc={r['inc']:+.3f} ({r['inc_lo']:+.3f};{r['inc_hi']:+.3f}) -> {r['class']}", flush=True)
    pd.DataFrame(hist).to_csv(OUT / "chief_fusion_histology.csv", index=False)
    pd.DataFrame(titan).to_csv(OUT / "chief_fusion_titan.csv", index=False)

    pd.set_option("display.width", 250)
    print(counts[counts.fusion_pos > 0].to_string(index=False))
    print(pairs.drop(columns=["auc_lo", "auc_hi", "mut_share_in_msi_pole"]).round(3).to_string(index=False))
    print(pd.DataFrame(hist).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
