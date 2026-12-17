"""Reference colour for Reinhard stain normalisation: median per-slide CIELAB statistics of the cohort.

    python scripts/stain_reference.py [--slides 300] [--patches 64]

Random slides of the patch library (every hospital, no labels), 64 random patches each; per slide the mean and
std of L*, a*, b* over tissue pixels (extraction/stain.py); the reference = the median over slides.
Output: data/tcga_brca/stain_reference.json (+ per-hospital medians, to show how far each hospital is from it).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.extraction.stain import slide_stats  # noqa: E402
from pik3ca_wsi_mil.library import Library  # noqa: E402
from pik3ca_wsi_mil.tcga import load_catalogue  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", type=int, default=300)
    ap.add_argument("--patches", type=int, default=64)
    args = ap.parse_args()
    lib_root = Path((ROOT / "data" / "library_path.txt").read_text(encoding="utf-8").strip())
    library = Library(lib_root)
    cat = [s for s in load_catalogue(lib_root / "catalogue.csv") if library.zip_path(s).exists()]
    rng = np.random.default_rng(0)
    rows = []
    for n, i in enumerate(rng.choice(len(cat), min(args.slides, len(cat)), replace=False)):
        s = cat[i]
        with zipfile.ZipFile(library.zip_path(s)) as zf:
            names = zf.namelist()
            pick = rng.choice(len(names), min(args.patches, len(names)), replace=False)
            imgs = [np.asarray(Image.open(io.BytesIO(zf.read(names[j]))).convert("RGB")) for j in pick]
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float().div(255)
        rows.append((s.site, slide_stats(x).numpy()))
        if n % 50 == 0:
            print(f"{n} slides", flush=True)
    stats = np.stack([r[1] for r in rows])
    ref = np.median(stats, 0)
    sites = {}
    for site in sorted({r[0] for r in rows}):
        v = np.stack([r[1] for r in rows if r[0] == site])
        sites[site] = {"slides": len(v), "median": [round(float(a), 2) for a in np.median(v, 0)]}
    out = ROOT / "data" / "tcga_brca" / "stain_reference.json"
    out.write_text(json.dumps({"method": "median over slides of per-slide CIELAB mean/std of tissue pixels",
                               "slides": len(rows), "patches_per_slide": args.patches, "seed": 0,
                               "mean_lab": [round(float(a), 4) for a in ref[:3]],
                               "std_lab": [round(float(a), 4) for a in ref[3:]],
                               "per_site_median": sites}, indent=2), encoding="utf-8")
    print(f"reference mean L,a,b {ref[:3].round(2)}  std {ref[3:].round(2)}")
    for site in ("A8", "BH", "E2", "A2"):
        if site in sites:
            print(site, sites[site])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
