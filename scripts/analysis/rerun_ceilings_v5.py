"""Request #5 (follow-up): re-run the published-AUC ceiling tables with v5 phenotypes
(v4 variables + smoking + TCGA expression subtypes, pancancer_phenotypes_v5.py).

    .venv\\Scripts\\python.exe scripts/analysis/rerun_ceilings_v5.py [arslan] [kather] [chief]

Each original script is imported unchanged; only its phenotype function and output folder are replaced, so the
method (folds, model, circular rules, layers) is identical. Outputs: reports/v5/<arslan|kather2020|chief2024>/
with the same file names as the originals.
"""
import sys
from pathlib import Path

import pancancer_ceiling_v2 as v2
import pancancer_phenotypes_v5 as p5

ROOT = Path(__file__).resolve().parents[2]
v2.phenotypes = p5.phenotypes   # p5 keeps its own reference to the v4 function


def run(name, module, out_attr="OUT"):
    out = ROOT / "reports" / "v5" / name
    out.mkdir(parents=True, exist_ok=True)
    m = __import__(module)
    setattr(m, out_attr, out)
    if hasattr(m, "phenotypes"):
        m.phenotypes = p5.phenotypes
    print(f"===== {name} -> {out}", flush=True)
    m.main()


if __name__ == "__main__":
    todo = sys.argv[1:] or ["arslan", "kather", "chief"]
    if "arslan" in todo:
        run("arslan", "pancancer_ceiling_v4")
    if "kather" in todo:
        run("kather2020", "kather2020_ceiling")
    if "chief" in todo:
        run("chief2024", "chief2024_ceiling")
