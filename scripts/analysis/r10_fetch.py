"""#10 data: PI3K-pathway alterations, RPPA and tumour purity for TCGA-BRCA (PanCancer Atlas).

Downloads (public, no login) into data/tcga_brca/r10/:
  mutations_pi3k.json  cBioPortal mutations of PIK3CA, PTEN, AKT1, PIK3R1 (all sequenced samples)
  cna_pten.json        GISTIC discrete copy number of PTEN (-2 = deep deletion)
  rppa.json            RPPA (log2) of PTEN protein and every phospho-protein entry (negative Entrez ids)
  phospho_genes.json   names of the phospho entries
  absolute_mastercalls.txt  ABSOLUTE purity/ploidy (PanCanAtlas publication file; fetched separately, GDC
                       data id 4f277128-f793-4354-a13d-30cc7fe9f6b5)
Usage: .venv\\Scripts\\python.exe scripts/analysis/r10_fetch.py
"""
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "tcga_brca" / "r10"
API = "https://www.cbioportal.org/api"
STUDY = "brca_tcga_pan_can_atlas_2018"
GENES = {"PIK3CA": 5290, "PTEN": 5728, "AKT1": 207, "PIK3R1": 5295}


def call(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Accept": "application/json"},
                                 method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    muts = call(f"/molecular-profiles/{STUDY}_mutations/mutations/fetch?projection=DETAILED",
                {"sampleListId": f"{STUDY}_all", "entrezGeneIds": list(GENES.values())})
    (OUT / "mutations_pi3k.json").write_text(json.dumps(muts), encoding="utf-8")
    cna = call(f"/molecular-profiles/{STUDY}_gistic/molecular-data/fetch",
               {"sampleListId": f"{STUDY}_all", "entrezGeneIds": [GENES["PTEN"]]})
    (OUT / "cna_pten.json").write_text(json.dumps(cna), encoding="utf-8")
    phospho = {}
    for gid in range(-1, -400, -1):
        try:
            g = call(f"/genes/{gid}")
        except Exception:
            continue
        if g.get("type") == "phosphoprotein":
            phospho[gid] = g["hugoGeneSymbol"]
    (OUT / "phospho_genes.json").write_text(json.dumps(phospho, indent=1), encoding="utf-8")
    rppa = call(f"/molecular-profiles/{STUDY}_rppa/molecular-data/fetch",
                {"sampleListId": f"{STUDY}_all", "entrezGeneIds": [GENES["PTEN"], *phospho]})
    (OUT / "rppa.json").write_text(json.dumps(rppa), encoding="utf-8")
    print(f"mutations {len(muts)}, PTEN CNA {len(cna)}, phospho entries {len(phospho)}, RPPA values {len(rppa)}")


if __name__ == "__main__":
    main()
