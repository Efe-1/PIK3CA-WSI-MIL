"""Request #7a: within-stratum label shuffles for retraining (the "only-phenotype" null model).

    .venv\\Scripts\\python.exe scripts/analysis/make_r7a_shuffles.py [--n 10] [--start 1] [--extractor hoptimus]

For each shuffle k, the PIK3CA labels of the 943 cross-validation patients are permuted INSIDE every
PAM50 x histology (ductal / lobular / other) stratum: each stratum keeps its mutant rate, but which patient is
mutant becomes random. A model trained on these labels can only learn the phenotype. Everything else is the
real H-optimus model's setup (tcga_hoptimus.yaml, same hospital-grouped folds), with one seed per shuffle.

Writes  data/tcga_brca_r7a/shuf<k>/  (labels.csv with shuffled label/target, split_allsitecv10.csv, mean-pool cache)
        configs/sweep_tcga/r7a_shuf<k>_<extractor>.yaml       (run_group tcga/r7a_shuffle)
The real labels stay in data/tcga_brca/labels.csv; the evaluation (r7_analysis) scores the OOF
probabilities of these runs against the REAL labels.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from breast_ceiling_oof import load_cohort  # noqa: E402

SRC = ROOT / "data" / "tcga_brca"


def strata_of(o):
    hist = o.histology.where(o.histology.isin(["ductal", "lobular"]), "other")
    return (o.pam50 + "|" + hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--start", type=int, default=1, help="first shuffle number (e.g. 11 to add shuffles 11..n)")
    ap.add_argument("--extractor", default="hoptimus", choices=["hoptimus", "phikon"])
    a = ap.parse_args()
    o, _, _ = load_cohort()
    strata = strata_of(o)
    print(f"{len(o)} patients, {strata.nunique()} strata:", strata.value_counts().to_dict())
    with open(SRC / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    base_cfg = yaml.safe_load((ROOT / "configs" / f"tcga_{a.extractor}.yaml").read_text(encoding="utf-8")) \
        if (ROOT / "configs" / f"tcga_{a.extractor}.yaml").exists() else None
    real_run = sorted((ROOT / "runs/tcga/sitecv10").glob(f"*_tcga_{a.extractor}"))[-1]
    base_cfg = yaml.safe_load((real_run / "config.yaml").read_text(encoding="utf-8"))  # exact config of the real model
    for k in range(a.start, a.n + 1):
        rng = np.random.default_rng(1000 + k)
        new = o.t.copy()
        for s in strata.unique():
            idx = strata.index[strata == s]
            new.loc[idx] = rng.permutation(o.t.loc[idx].values)
        assert all(new.groupby(strata).mean().round(9) == o.t.groupby(strata).mean().round(9))
        d = ROOT / "data" / "tcga_brca_r7a" / f"shuf{k}"
        d.mkdir(parents=True, exist_ok=True)
        out = []
        for r in rows:
            r = dict(r)
            if r["patient_id"] in new.index:
                r["target"] = str(int(new[r["patient_id"]]))
                r["label"] = "MUT" if new[r["patient_id"]] == 1 else "WT"
            out.append(r)
        with open(d / "labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(out)
        shutil.copy2(SRC / "split_allsitecv10.csv", d / "split_allsitecv10.csv")
        cache = SRC / f"meanpool_{a.extractor}.npz"
        if cache.exists():
            shutil.copy2(cache, d / cache.name)
        cfg = dict(base_cfg)
        cfg.update(name=f"r7a_shuf{k}_{a.extractor}", run_group="tcga/r7a_shuffle",
                   data_dir=f"data/tcga_brca_r7a/shuf{k}", seeds=[2026])
        head = (f"# Request #7a: shuffle {k} of the PIK3CA labels inside PAM50 x histology strata "
                f"(scripts/analysis/make_r7a_shuffles.py, rng seed {1000 + k}).\n"
                f"# Identical to {real_run.name}/config.yaml except data_dir (shuffled labels), name, run_group, one seed.\n")
        (ROOT / "configs" / "sweep_tcga" / f"r7a_shuf{k}_{a.extractor}.yaml").write_text(
            head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        changed = int((new != o.t).sum())
        print(f"shuffle {k}: {changed} patients changed label; MUT={int(new.sum())}")


if __name__ == "__main__":
    main()
