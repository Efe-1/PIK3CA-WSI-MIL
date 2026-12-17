"""Fetch TCGA PanCancer Atlas phenotype + mutation data from the public cBioPortal API.

    python scripts/analysis/pancancer_fetch.py --genes data/pancancer/arslan_genes.csv

Writes data/pancancer/<study>/{patient.json, sample.json, mutations.json, sequenced.json}.
Only public, de-identified TCGA data; no login needed.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://www.cbioportal.org/api"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pancancer"
# Arslan cancer code -> cBioPortal PanCancer Atlas study
STUDY = {"COAD": "coadread", "READ": "coadread"}


def get(url: str, body=None, tries: int = 4):
    for k in range(tries):
        try:
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(url, data, {"Content-Type": "application/json", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except Exception as exc:  # noqa: BLE001
            if k == tries - 1:
                raise
            print("   retry", url[:80], exc)
            time.sleep(5 * (k + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genes", required=True, help="CSV with columns cancer, gene")
    a = ap.parse_args()
    want = pd.read_csv(a.genes)
    symbols = sorted(want.gene.unique())
    genes = get(f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", symbols)
    entrez = {g["hugoGeneSymbol"]: g["entrezGeneId"] for g in genes}
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "entrez.json").write_text(json.dumps(entrez))
    for code, sub in want.groupby("cancer"):
        study = STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
        d = OUT / study
        d.mkdir(exist_ok=True)
        if not (d / "patient.json").exists():
            (d / "patient.json").write_text(json.dumps(get(f"{API}/studies/{study}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")))
            (d / "sample.json").write_text(json.dumps(get(f"{API}/studies/{study}/clinical-data?clinicalDataType=SAMPLE&projection=SUMMARY")))
            (d / "sequenced.json").write_text(json.dumps(get(f"{API}/sample-lists/{study}_sequenced")["sampleIds"]))
        ids = sorted({entrez[g] for g in sub.gene if g in entrez})
        old = json.loads((d / "mutations.json").read_text()) if (d / "mutations.json").exists() else []
        have = {m["entrezGeneId"] for m in old}
        need = [i for i in ids if i not in have]
        if need:
            new = get(f"{API}/molecular-profiles/{study}_mutations/mutations/fetch?projection=SUMMARY",
                      {"sampleListId": f"{study}_sequenced", "entrezGeneIds": need})
            (d / "mutations.json").write_text(json.dumps(old + new))
        print(f"{code:5s} {study:38s} genes {len(ids):4d}  fetched {len(need)}")


if __name__ == "__main__":
    main()
