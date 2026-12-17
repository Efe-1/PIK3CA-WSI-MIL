"""Stain-normalisation chain: Phikon on normalised patches, then H-optimus with the better preprocessing.

    python scripts/run_stain_decision.py

1. run_pipeline.py --config configs/tcga_phikon_rh.yaml        (features phikon_rh, training, figures, comparison)
2. training of configs/cv_mixed/tcga_phikon_rh.yaml            (secondary, hospital-mixed evaluation)
3. DECISION, fixed in advance: H-optimus uses stain-normalised patches unless Phikon_rh has a LOWER
   out-of-fold AUC than Phikon in the main evaluation (10 folds of whole hospitals, runs/tcga/sitecv10).
   (Normalisation is preferred when equal: it removes a known artefact.) Written to logs/stain_decision.json.
4. run_pipeline.py for the chosen H-optimus config, then its hospital-mixed training.
Logs: logs/pipeline.log.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pipeline import PY, log  # noqa: E402


def run(args: list[str]) -> int:
    log(f"chain: {' '.join(args)}")
    return subprocess.call([PY, *args], cwd=ROOT)


def latest_auc(name: str) -> float | None:
    runs = sorted((ROOT / "runs" / "tcga" / "sitecv10").glob(f"*_{name}"))
    for r in reversed(runs):
        m = r / "metrics.json"
        if m.exists():
            return float(json.loads(m.read_text(encoding="utf-8"))["seed_averaged"]["auc"])
    return None


def main() -> None:
    if run(["scripts/run_pipeline.py", "--config", "configs/tcga_phikon_rh.yaml"]) != 0:
        sys.exit("phikon_rh pipeline failed")
    run(["scripts/run_when_ready.py", "configs/cv_mixed/tcga_phikon_rh.yaml"])
    raw, rh = latest_auc("tcga_phikon"), latest_auc("tcga_phikon_rh")
    use_rh = raw is None or rh is None or rh >= raw
    decision = {"phikon_auc": raw, "phikon_rh_auc": rh, "hoptimus": "hoptimus_rh" if use_rh else "hoptimus",
                "rule": "stain-normalised unless phikon_rh AUC < phikon AUC (runs/tcga/sitecv10)"}
    (ROOT / "logs" / "stain_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    log(f"stain decision: {decision}")
    suffix = "_rh" if use_rh else ""
    run(["scripts/run_pipeline.py", "--config", f"configs/tcga_hoptimus{suffix}.yaml"])
    run(["scripts/run_when_ready.py", f"configs/cv_mixed/tcga_hoptimus{suffix}.yaml"])
    log("stain chain finished")


if __name__ == "__main__":
    main()
