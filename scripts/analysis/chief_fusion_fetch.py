"""Request #16: TCGA fusion (structural variant) calls for the CHIEF targeted-therapy fusion genes.

    .venv\\Scripts\\python.exe scripts/analysis/chief_fusion_fetch.py

Source: cBioPortal PanCancer Atlas studies, molecular profile <study>_structural_variants (TCGA PanCanAtlas fusion
calls, Gao et al. 2018 Cell Rep). Genes: ALK, NTRK1, NTRK2, NTRK3, RET, ROS1 (either partner).
Output: data/pancancer/fusions/<study>_sv.json (raw records), fusions/profiles.json (which studies have the profile)
"""
from __future__ import annotations

import json
from pathlib import Path

from pancancer_fetch import API, get

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pancancer" / "fusions"
GENES = {"ALK": 238, "NTRK1": 4914, "NTRK2": 4915, "NTRK3": 4916, "RET": 5979, "ROS1": 6098}
CANCERS = ["blca", "brca", "coadread", "esca", "hnsc", "luad", "lusc", "ov", "paad", "prad", "skcm", "stad",
           "thca", "ucec", "dlbc"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prof = {}
    for c in CANCERS:
        study = f"{c}_tcga_pan_can_atlas_2018"
        profiles = [p["molecularProfileId"] for p in get(f"{API}/studies/{study}/molecular-profiles")]
        sv = [p for p in profiles if p.endswith("structural_variants") or p.endswith("_fusion")]
        prof[study] = sv
        recs = []
        if sv:
            recs = get(f"{API}/structural-variant/fetch",
                       {"entrezGeneIds": list(GENES.values()), "molecularProfileIds": sv})
        (OUT / f"{study}_sv.json").write_text(json.dumps(recs))
        print(f"{study:36s} profiles {sv}  records {len(recs)}", flush=True)
    (OUT / "profiles.json").write_text(json.dumps(prof, indent=1))


if __name__ == "__main__":
    main()
