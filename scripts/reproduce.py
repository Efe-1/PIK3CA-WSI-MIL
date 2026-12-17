"""Re-create the paper's numbers and figures from cached features / OOF predictions (no MIL training).

Usage:
    python scripts/reproduce.py --quick     # core breast numbers from cached OOF predictions
    python scripts/reproduce.py             # full pipeline; requires external and gated inputs, several hours

Inputs (not in the repository, see README "Data"): data/tcga_brca/clinical, data/pancancer, data/external
(TITAN, Dawood, Patho-Bench, published supplementary tables) and the MIL OOF files under runs/tcga/.
MIL retraining is separate: scripts/retrain_mil.py. Seeds are fixed inside each script.
Outputs go to reports/; copying to the paper folder is a manual step.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
A = "scripts/analysis/"

QUICK = [A + "breast_ceiling_oof.py", A + "what_model_learns_seeds.py", A + "r7bcd_analysis.py"]

FULL = QUICK + [
    A + "what_model_learns.py", A + "leakage_check.py", A + "r7a_analysis.py", A + "r10_residual.py",
    A + "pancancer_ceiling_v4.py",
    (A + "titan_pancancer.py", "--pheno", "v5"), A + "titan_v5_compare.py",
    (A + "titan_mlp.py", "--pheno", "v5"), A + "titan_mlp_compare.py", A + "titan_mlp_controls.py",
    A + "titan_msi_control.py", A + "titan_luad_sensitivity.py", A + "luad_egfr_subgroups.py",
    A + "group_level_test.py", A + "chance_ceiling_check.py",
    A + "kather2020_ceiling.py", A + "chief2024_ceiling.py", A + "rerun_ceilings_v5.py", A + "ceilings_v4_v5_compare.py",
    A + "chief_external_v5.py", A + "chief_fusion.py",
    A + "dawood_independent_test.py", A + "dawood_other_cancers.py", A + "dawood_other_summary.py",
    A + "benchmark_validity.py", A + "v02_short_analyses.py", A + "phenotype_proxy_tests.py",
    A + "cptac_apply.py",  # needs the CPTAC H-optimus features (cptac_download.py + cptac_extract.py, GPU)
    # CODE_MESAJI_v04 (2026-12-16): leakage audit, flexible reference, permutation null
    A + "leakage_audit_v04.py", (A + "flexible_reference_v04.py", "breast"), (A + "flexible_reference_v04.py", "titan"),
    A + "permutation_null_v04.py",
    "scripts/figures/paper_figures.py", "scripts/figures/paper_figures_v02.py",
]


def check_values():
    run = ROOT / "runs/tcga/sitecv10/20261209-235043_tcga_hoptimus"
    o = pd.read_csv(run / "oof_predictions.csv")
    p = o.pivot_table(index="patient_id", columns="seed", values="probability")
    F = np.load(ROOT / "data/tcga_brca/meanpool_hoptimus.npz")
    p = p.loc[[i for i in p.index if i in F.files]]
    y = o.groupby("patient_id").target.first().reindex(p.index).values
    single = np.mean([roc_auc_score(y, p[s]) for s in p.columns])
    ceil = pd.read_csv(ROOT / "reports/breast_ceiling_oof.csv").set_index("phenotype").loc["PAM50 x histology", "oof_site10"]
    c7 = pd.read_csv(ROOT / "reports/r7/r7bcd_7c.csv")
    proxy = c7[(c7.model == "hoptimus") & (c7.proxy == "Luminal A")].pik3ca_auc_seed_mean.iloc[0]
    print(f"MIL single-seed mean AUC        {single:.3f}  (paper 0.658)")
    print(f"phenotype ceiling PAM50 x hist. {ceil:.3f}  (paper 0.659)")
    print(f"Luminal A proxy MIL on PIK3CA   {proxy:.3f}  (paper 0.666)")


def main():
    steps = QUICK if "--quick" in sys.argv else FULL
    if "--quick" not in sys.argv:
        titan = ROOT / "data/external/titan/TCGA_TITAN_features.pkl"
        if not titan.is_file():
            sys.exit(
                "Full reproduction needs data/external/titan/TCGA_TITAN_features.pkl. "
                "This gated TITAN feature file is not included in the repository; obtain authorized access "
                "from the model provider and place the file at the documented path."
            )
    for s in steps:
        cmd = [PY, *(s if isinstance(s, tuple) else (s,))]
        t0 = time.time()
        print(f"--> {' '.join(cmd[1:])}", flush=True)
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL)
        print(f"    exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
        if r.returncode:
            sys.exit(f"failed: {s}")
    check_values()


if __name__ == "__main__":
    main()
