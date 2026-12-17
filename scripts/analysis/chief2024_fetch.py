"""Request #12: public cBioPortal data needed for the CHIEF (Wang et al., Nature 2024) and Prov-GigaPath
(Xu et al., Nature 2024) comparisons.

    .venv\\Scripts\\python.exe scripts/analysis/chief2024_fetch.py

1. PanCancer Atlas studies not yet in data/pancancer (DLBC, THYM): patient.json, sample.json, sequenced.json
   (new folders; the v4 analysis only reads the Arslan cancers, so it is unaffected).
2. Mutations of the CHIEF genes (Source Data Fig. 3, both sheets) and the GigaPath LUAD genes that are in
   neither the v4 file nor kather_extra -> data/pancancer/chief_extra/<study>_mutations.json; gene ids in
   chief_extra/entrez.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pancancer_fetch import API, get

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "pancancer"
OUT = DATA / "chief_extra"
GIGAPATH_LUAD = ["EGFR", "FAT1", "KRAS", "TP53", "LRP1B"]


def wanted() -> pd.DataFrame:
    f = ROOT / "data" / "external" / "chief2024" / "MOESM4.xlsx"
    parts = [pd.read_excel(f, sheet_name=s).iloc[:, :2].set_axis(["gene", "cancer"], axis=1)
             for s in ("Pancancer gene mutation", "Targeted therapy genes")]
    parts.append(pd.DataFrame({"gene": GIGAPATH_LUAD, "cancer": "luad"}))
    return pd.concat(parts).drop_duplicates()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    w = wanted()
    genes = get(f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", sorted(w.gene.unique()))
    entrez = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in genes}
    (OUT / "entrez.json").write_text(json.dumps(entrez))
    print("not resolved:", sorted(set(w.gene) - set(entrez)))
    for cancer, sub in w.groupby("cancer"):
        study = f"{cancer}_tcga_pan_can_atlas_2018"
        d = DATA / study
        if not (d / "patient.json").exists():
            d.mkdir(exist_ok=True)
            (d / "patient.json").write_text(json.dumps(get(f"{API}/studies/{study}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")))
            (d / "sample.json").write_text(json.dumps(get(f"{API}/studies/{study}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")))
            (d / "sequenced.json").write_text(json.dumps(get(f"{API}/sample-lists/{study}_sequenced")["sampleIds"]))
            print(f"{study}: clinical data fetched")
        have = set()
        for f in (d / "mutations.json", DATA / "kather_extra" / f"{study}_mutations.json"):
            if f.exists():
                have |= {m["entrezGeneId"] for m in json.loads(f.read_text())}
        need = sorted({entrez[g] for g in sub.gene if g in entrez} - have)
        new = get(f"{API}/molecular-profiles/{study}_mutations/mutations/fetch?projection=SUMMARY",
                  {"sampleListId": f"{study}_sequenced", "entrezGeneIds": need}) if need else []
        (OUT / f"{study}_mutations.json").write_text(json.dumps(new))
        print(f"{study:38s} genes requested {len(need):3d}  mutation records {len(new)}")


if __name__ == "__main__":
    main()
