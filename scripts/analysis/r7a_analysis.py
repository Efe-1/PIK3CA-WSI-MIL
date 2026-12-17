"""Request #7a: real H-optimus MIL vs models retrained on within-stratum shuffled PIK3CA labels.

    .venv\\Scripts\\python.exe scripts/analysis/r7a_analysis.py [--extractor hoptimus]

Shuffled runs: runs/tcga/r7a_shuffle/*_r7a_shuf<k>_<extractor>/oof_predictions.csv (one seed each), made by
make_r7a_shuffles.py. Every OOF probability is scored against the REAL labels (data/tcga_brca/labels.csv).
Real model: the latest runs/tcga/sitecv10/*_tcga_<extractor> (3 seeds); reported both as the seed-averaged AUC
(the 0.670 of KESIN_SAYILAR) and per seed (a single-seed model is the like-for-like comparison).
Pre-stated rule part 7a: real - mean(shuffled) <= 0.03 -> "residual signal small" (together with 7d).
p = (1 + #shuffles with AUC >= real) / (1 + #shuffles).
Output: reports/r7/r7a_<extractor>.csv (one row per model) and printed summary.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from pik3ca_wsi_mil.data import load_labels  # noqa: E402
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci  # noqa: E402


def oof(run: Path) -> pd.DataFrame:
    return pd.read_csv(run / "oof_predictions.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="hoptimus")
    a = ap.parse_args()
    real_y = pd.Series({p: v["target"] for p, v in load_labels(ROOT / "data" / "tcga_brca").items()})
    real_run = sorted((ROOT / "runs/tcga/sitecv10").glob(f"*_tcga_{a.extractor}"))[-1]
    r = oof(real_run)
    rows = []
    ens = r.groupby("patient_id").probability.mean()
    y = real_y.reindex(ens.index).values
    rows.append({"model": "real, 3-seed mean", "kind": "real", "auc": roc_auc_score(y, ens.values), "run": real_run.name})
    for seed, g in r.groupby("seed"):
        g = g.groupby("patient_id").probability.mean()
        rows.append({"model": f"real, seed {seed}", "kind": "real_seed",
                     "auc": roc_auc_score(real_y.reindex(g.index).values, g.values), "run": real_run.name})
    runs = sorted((ROOT / "runs/tcga/r7a_shuffle").glob(f"*_r7a_shuf*_{a.extractor}"))
    for run in runs:
        if not (run / "oof_predictions.csv").exists():
            print("incomplete:", run.name); continue
        s = oof(run).groupby("patient_id").agg(p=("probability", "mean"), shuffled=("target", "first"))
        yy = real_y.reindex(s.index).values
        rows.append({"model": run.name.split("_", 1)[1], "kind": "shuffled", "auc": roc_auc_score(yy, s.p.values),
                     "auc_on_shuffled_labels": roc_auc_score(s.shuffled.values, s.p.values), "run": run.name})
    t = pd.DataFrame(rows)
    sh = t[t.kind == "shuffled"].auc.values
    real = t[t.kind == "real"].auc.iloc[0]
    seeds = t[t.kind == "real_seed"].auc.values
    lo, hi = bootstrap_auc_ci(y, ens.values)
    out = ROOT / "reports" / "r7"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"r7a_{a.extractor}.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(f"\nshuffled (n={len(sh)}): mean {sh.mean():.3f}  sd {sh.std(ddof=1):.3f}  min {sh.min():.3f}  max {sh.max():.3f}")
    print(f"real 3-seed mean {real:.3f} ({lo:.3f}-{hi:.3f}); real single seeds {np.round(seeds, 3)} (mean {seeds.mean():.3f})")
    for lab, v in (("3-seed mean", real), ("single-seed mean", seeds.mean())):
        p = (1 + (sh >= v).sum()) / (1 + len(sh))
        print(f"real ({lab}) - mean(shuffled) = {v - sh.mean():+.3f}   z = {(v - sh.mean()) / sh.std(ddof=1):.2f}   p = {p:.3f}   "
              f"rule part 7a (<= 0.03): {'met' if v - sh.mean() <= 0.03 else 'NOT met'}")
    print(f"shuffled models on their own shuffled labels: mean AUC {t[t.kind == 'shuffled'].auc_on_shuffled_labels.mean():.3f}")


if __name__ == "__main__":
    main()
