"""Retrain every MIL model used in the paper (GPU; ~10-12 h on one RTX 4090). Not part of reproduce.py.

    python scripts/retrain_mil.py            # all groups
    python scripts/retrain_mil.py main r7c   # selected groups

Needs the patch features (data/tcga_brca/features_*, built with 1_Build_Dataset / add_features.py).
Seeds are fixed in the configs (2026-2028; shuffle seeds in configs/sweep_tcga/r7a_*).
After retraining, the run folder names (timestamps) change: update REAL in scripts/analysis/r7bcd_analysis.py
and the run paths in scripts/reproduce.py.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "main": [str(ROOT / "configs/tcga_hoptimus.yaml"), str(ROOT / "configs/tcga_phikon.yaml")],
    "r7a": sorted(str(p) for p in (ROOT / "configs/sweep_tcga").glob("r7a_*.yaml")),
    "r7b": sorted(str(p) for p in (ROOT / "configs/sweep_tcga").glob("r7b_*.yaml")),
    "r7c": sorted(str(p) for p in (ROOT / "configs/sweep_tcga").glob("r7c_*.yaml")),
}

for g in sys.argv[1:] or list(GROUPS):
    cfgs = GROUPS[g]
    print(f"== {g}: {len(cfgs)} configs", flush=True)
    subprocess.run([sys.executable, "scripts/run_sweep.py", *cfgs, "--parallel", "3"], cwd=ROOT, check=False)
