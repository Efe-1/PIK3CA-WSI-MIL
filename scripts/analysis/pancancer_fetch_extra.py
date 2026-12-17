"""Extra phenotype data (legacy TCGA studies on cBioPortal): detailed histology, grade, Gleason, HPV, expression subtypes.

    python scripts/analysis/pancancer_fetch_extra.py
Writes data/pancancer/extra/<study>_{patient,sample}.json
"""
import json, time, urllib.request
from pathlib import Path
API = "https://www.cbioportal.org/api"
OUT = Path(__file__).resolve().parents[2] / "data" / "pancancer" / "extra"
CODES = ["acc","blca","brca","cesc","coadread","esca","gbm","hnsc","kich","kirc","kirp","lgg","lihc","luad","lusc","meso","ov","paad",
         "pcpg","prad","sarc","skcm","stad","tgct","thca","ucec","ucs","uvm"]
EXTRA = ["luad_tcga_pub", "blca_tcga_pub", "gbm_tcga_pub2013", "hnsc_tcga_pub"]

def get(u):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"Accept": "application/json"}), timeout=300) as r:
                return json.loads(r.read())
        except Exception as e:
            if k == 3: raise
            print("retry", u[:70], e); time.sleep(5 * (k + 1))

OUT.mkdir(parents=True, exist_ok=True)
for s in [c + "_tcga" for c in CODES] + EXTRA:
    for t in ("PATIENT", "SAMPLE"):
        f = OUT / f"{s}_{t.lower()}.json"
        if f.exists(): continue
        try:
            f.write_text(json.dumps(get(f"{API}/studies/{s}/clinical-data?clinicalDataType={t}&projection=SUMMARY")))
        except Exception as e:
            print("skip", s, t, e); f.write_text("[]")
    print("ok", s)
