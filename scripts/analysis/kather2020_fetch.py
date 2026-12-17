"""Request #4: mutations of the Kather 2020 genes that are not in the Arslan gene lists (public cBioPortal API).

    .venv\\Scripts\\python.exe scripts/analysis/kather2020_fetch.py

data/pancancer/<study>/mutations.json only holds the genes of Arslan et al. 2024 for each cancer. This script
fetches, for each Kather 2020 project, the genes of its Source Data Fig. 2 that are missing there.
Writes data/pancancer/kather_extra/entrez.json and <study>_mutations.json; the v4 files are not touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pancancer_fetch import API, get

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "pancancer"
OUT = DATA / "kather_extra"
STUDY = {"CRC": "coadread", "SKCM01": "skcm", "SKCM06": "skcm"}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    k = pd.read_excel(ROOT / "data" / "external" / "kather2020" / "MOESM4.xlsx")
    k = k[k["Target Level Name"] == "MUT"]
    k["project"] = k["TCGA Project"].str.replace("TCGA-", "").str.replace("-DX", "")
    k["gene"] = k["Target Variable Name"].str.replace("_anymut", "")
    genes = get(f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", sorted(k.gene.unique()))
    entrez = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in genes}
    missing = sorted(set(k.gene) - set(entrez))
    (OUT / "entrez.json").write_text(json.dumps(entrez))
    print(f"{len(entrez)} Kather genes resolved; not found: {missing}")
    k["study"] = k.project.map(lambda p: STUDY.get(p, p.lower())) + "_tcga_pan_can_atlas_2018"
    for study, sub in k.groupby("study"):
        have = {m["entrezGeneId"] for m in json.loads((DATA / study / "mutations.json").read_text())}
        need = sorted({entrez[g] for g in sub.gene if g in entrez} - have)
        new = get(f"{API}/molecular-profiles/{study}_mutations/mutations/fetch?projection=SUMMARY",
                  {"sampleListId": f"{study}_sequenced", "entrezGeneIds": need}) if need else []
        (OUT / f"{study}_mutations.json").write_text(json.dumps(new))
        print(f"{study:38s} genes not in v4 file {len(need):3d}  mutation records fetched {len(new)}")


if __name__ == "__main__":
    main()
