"""Request #15: leakage and fair-comparison check, breast PIK3CA (H-optimus MIL vs phenotype-only ceiling).

    .venv\\Scripts\\python.exe scripts/analysis/leakage_check.py

1. Does the OOF ceiling use the MIL's own patient -> fold assignment?  (compared patient by patient)
2. Main comparison (researcher's decision): mean of the single-seed AUCs vs ceiling (PAM50 x histology,
   hospital-grouped, MIL folds); paired bootstrap of  mean_s AUC(seed s) - AUC(ceiling)  on the same resampled
   patients (2000 resamples), 95% CI and two-sided p. The 3-seed score average ("ensemble") is secondary.
3. Integrity: one fold per patient in every seed; every hospital (site) in one fold only; folds.csv identical
   to data/tcga_brca/split_allsitecv10.csv.
Output: reports/leakage_check.csv and printed summary.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from breast_ceiling_oof import design, load_cohort, oof_grouped  # noqa: E402
from pik3ca_wsi_mil.metrics import paired_delta_auc  # noqa: E402


def main():
    run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
    raw = pd.read_csv(run / "oof_predictions.csv")
    o, _, _ = load_cohort()
    y = o.t.values.astype(int)
    rows = []

    # 1 + 3: folds
    split = pd.read_csv(ROOT / "data/tcga_brca/split_allsitecv10.csv").set_index("patient_id").partition
    per_seed = raw.groupby(["seed", "patient_id"]).fold.nunique().max()
    folds_across_seeds = raw.groupby("patient_id").fold.nunique().max()
    site_folds = raw.groupby("site").fold.nunique().max()
    same_as_split = (raw.drop_duplicates("patient_id").set_index("patient_id").fold
                     == split.reindex(raw.patient_id.unique())).mean()
    ceiling_uses_mil_folds = (o.fold == split.reindex(o.index)).mean()
    dup_rows = raw.groupby(["seed", "patient_id"]).size().max()
    print(f"[1] ceiling folds == MIL folds for {ceiling_uses_mil_folds:.1%} of patients")
    print(f"[3] max folds per patient within a seed: {per_seed}; across seeds: {folds_across_seeds}; "
          f"max folds per hospital: {site_folds}; OOF folds == split file: {same_as_split:.1%}; "
          f"max OOF rows per patient per seed: {dup_rows}; hospitals: {raw.site.nunique()}")

    # 2: main comparison
    X = design(o, ["pam50", "histology"])
    ceil = oof_grouped(X, y, o.fold.values)
    a_ceil = roc_auc_score(y, ceil)
    seeds = {s: g.set_index("patient_id").probability.reindex(o.index).values for s, g in raw.groupby("seed")}
    a_seed = {s: roc_auc_score(y, p) for s, p in seeds.items()}
    ens = np.mean(list(seeds.values()), axis=0)
    rng = np.random.default_rng(0)
    obs = np.mean(list(a_seed.values())) - a_ceil
    deltas = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        c = roc_auc_score(y[i], ceil[i])
        deltas.append(np.mean([roc_auc_score(y[i], p[i]) for p in seeds.values()]) - c)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    print(f"[2] ceiling (PAM50 x histology, MIL folds) {a_ceil:.3f}")
    print(f"    single seeds {', '.join(f'{s}: {a:.3f}' for s, a in a_seed.items())}; mean {np.mean(list(a_seed.values())):.3f}")
    print(f"    MAIN: single-seed mean - ceiling = {obs:+.3f} (95% CI {lo:+.3f}; {hi:+.3f}), p = {p:.2f}")
    rows.append({"comparison": "single-seed mean - ceiling (main)", "auc_model": np.mean(list(a_seed.values())),
                 "auc_ceiling": a_ceil, "delta": obs, "lo": lo, "hi": hi, "p": p})
    for s, pr in seeds.items():
        d = paired_delta_auc(y, pr, ceil)
        print(f"    seed {s}: {d['delta']:+.3f} ({d['ci95'][0]:+.3f}; {d['ci95'][1]:+.3f}) p={d['p']:.2f}")
        rows.append({"comparison": f"seed {s} - ceiling", "auc_model": a_seed[s], "auc_ceiling": a_ceil,
                     "delta": d["delta"], "lo": d["ci95"][0], "hi": d["ci95"][1], "p": d["p"]})
    d = paired_delta_auc(y, ens, ceil)
    print(f"    ensemble (3-seed score mean) {roc_auc_score(y, ens):.3f}: {d['delta']:+.3f} "
          f"({d['ci95'][0]:+.3f}; {d['ci95'][1]:+.3f}) p={d['p']:.2f}")
    rows.append({"comparison": "3-seed ensemble - ceiling (secondary)", "auc_model": roc_auc_score(y, ens),
                 "auc_ceiling": a_ceil, "delta": d["delta"], "lo": d["ci95"][0], "hi": d["ci95"][1], "p": d["p"]})
    t = pd.DataFrame(rows)
    t.attrs["checks"] = dict(ceiling_uses_mil_folds=ceiling_uses_mil_folds, per_seed=per_seed, site_folds=site_folds)
    t.to_csv(ROOT / "reports" / "leakage_check.csv", index=False)


if __name__ == "__main__":
    main()
