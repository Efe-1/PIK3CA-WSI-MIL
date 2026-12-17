"""After the dataset build: features -> training -> test evaluation -> figures, unattended.

    python scripts/run_pipeline.py                                    (launcher 9_Features_Train_Test.bat; Phikon)
    python scripts/run_pipeline.py --config configs/tcga_resnet50.yaml
    python scripts/run_pipeline.py --config configs/tcga_hoptimus.yaml

The extractor is read from the config's features_dir (library:<extractor>).
1. scripts/add_features.py --extractor <x> --watch: features for every library slide; keeps waiting while
   1_Build_Dataset is still adding slides and exits once that build has finished.
2. Checks that every eligible patient of data/tcga_brca/labels.csv has features (stops otherwise).
3. scripts/baseline_meanpool.py                           (reference: mean features + logistic regression;
                                                           optional: a failure does not stop the pipeline)
4. scripts/train_cv.py --config <config>                   (5-fold CV x 3 seeds on the development folds)
5. scripts/evaluate_test.py --run <that run>              (only if the split has a held-out test partition;
                                                           the main configs use split_allsitecv: none)
6. scripts/make_figures.py --run <that run>               (figures + statistics table)
7. scripts/attention_tiles.py --run <that run>            (where the model looks; optional)
8. scripts/compare_runs.py tcga/main                      (all extractors side by side, paired ΔAUC; optional)
Data and training plan: docs/VERI_PLANI.md.

Every step writes to logs/pipeline.log; a failed step stops the pipeline (run it again to retry: finished
features are kept, training starts a new run).
"""

from __future__ import annotations

import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.alerts import alert  # noqa: E402

PY = sys.executable
LOG = ROOT / "logs" / "pipeline.log"
CONFIG = "configs/tcga_phikon.yaml"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name: str, args: list[str], required: bool = True) -> None:
    log(f"START {name}: {' '.join(args)}")
    code = subprocess.call([PY, *args], cwd=ROOT)
    if code != 0 and not required:
        log(f"FAILED {name} (exit code {code}); optional step, pipeline continues")
        alert("pipeline", f"optional step '{name}' failed (exit code {code}); pipeline continues")
        return
    if code != 0:
        log(f"FAILED {name} (exit code {code}); pipeline stopped")
        alert("pipeline", f"step '{name}' failed (exit code {code}); see logs/pipeline.log")
        sys.exit(code)
    log(f"DONE {name}")


def missing_features(extractor: str) -> list[str]:
    lib = Path((ROOT / "data" / "library_path.txt").read_text(encoding="utf-8").strip())
    folder = lib / "features" / extractor
    missing = []
    with open(ROOT / "data" / "tcga_brca" / "labels.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["eligible"] != "yes":
                continue
            for slide in r["slides"].split(";"):
                if not (folder / f"{slide.removesuffix('.svs')}.npy").exists():
                    missing.append(slide)
    return missing


def main() -> None:
    import argparse
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--skip-features", action="store_true", help="features already computed")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    extractor = str(cfg["features_dir"]).removeprefix("library:")
    name, group = cfg["name"], cfg.get("run_group", "")
    log(f"pipeline started: {args.config} (extractor {extractor})")
    if not args.skip_features:
        step("features", ["scripts/add_features.py", "--extractor", extractor, "--watch", "--batch-size", "256"])
    missing = missing_features(extractor)
    if missing:
        log(f"STOP: {len(missing)} slide(s) of eligible patients have no features, e.g. {missing[:3]}")
        alert("pipeline", f"{len(missing)} slide(s) of eligible patients have no features, e.g. {missing[:3]}")
        sys.exit(1)
    log("every eligible patient has features")

    # reference model (mean of patch features + logistic regression): same folds, same test partition
    step("reference model", ["scripts/baseline_meanpool.py", "--config", args.config], required=False)

    before = set((ROOT / "runs").rglob(f"*_{name}"))
    step("training", ["scripts/train_cv.py", "--config", args.config])
    new = sorted(set((ROOT / "runs").rglob(f"*_{name}")) - before, key=lambda p: p.name)
    if not new:
        log("STOP: training finished but no new run folder was found")
        sys.exit(1)
    run = new[-1]
    log(f"run folder: {run}")
    split_file = ROOT / cfg["data_dir"] / (f"split_{cfg['split']}.csv" if cfg.get("split") else "split.csv")
    if ",test," in split_file.read_text(encoding="utf-8"):
        step("test evaluation", ["scripts/evaluate_test.py", "--run", str(run)])
    else:
        log("no held-out test partition in this split: every patient is evaluated out-of-fold")
    step("figures", ["scripts/make_figures.py", "--run", str(run)])
    step("attention", ["scripts/attention_tiles.py", "--run", str(run)], required=False)
    step("run comparison", ["scripts/compare_runs.py", group, "--ref", "tcga_phikon"], required=False)
    log(f"pipeline finished: results in {run}")
    alert("pipeline", f"DONE: training, test and figures finished; results in {run}")


if __name__ == "__main__":
    main()
