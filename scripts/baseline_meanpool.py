"""Reference model for the paper: mean of all Phikon patch features per patient + logistic regression.

    python scripts/baseline_meanpool.py [--config configs/tcga_phikon.yaml]

Why: it answers "does the attention model (which can weight some patches more) do better than simply
averaging the whole tumour?" It uses exactly the same patients, folds and test partition as the main run.

  * Development: 5-fold cross-validation on the same folds. In each fold the regularisation strength C is
    chosen by an inner 5-fold CV on the training folds only (LogisticRegressionCV, scoring = AUC).
    Out-of-fold AUC + bootstrap CI + permutation p, site-only baseline, within-site AUC.
  * Test: one model fitted on all development patients (C chosen the same way), applied once to the test
    partition; threshold = Youden J on the development out-of-fold predictions.

Patient means are cached in data/tcga_brca/meanpool_<features>.npz (recomputed if a patient is missing).
Output: runs/<time>_tcga_meanpool_logreg/ (metrics.json, oof_predictions.csv, test_predictions.csv, report.md).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.data import load_labels, load_split, patient_means, resolve_data  # noqa: E402
from pik3ca_wsi_mil.metrics import (at_threshold, bootstrap_auc_ci, site_only_auc, summary,  # noqa: E402
                                    within_site_auc)
from pik3ca_wsi_mil.trainer import youden_threshold  # noqa: E402


def make_model(seed: int = 0):
    return make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-5, 1, 13).tolist(), cv=5, scoring="roc_auc",
                                              class_weight="balanced", max_iter=5000, random_state=seed))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tcga_phikon.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    data_dir, features_dir = resolve_data(cfg)
    labels = load_labels(data_dir)
    split = load_split(data_dir, cfg.get("split"))
    folds = [k for k in split if k != "test"]
    all_ids = [p for k in split for p in split[k]]
    means = patient_means(all_ids, labels, features_dir, data_dir / f"meanpool_{features_dir.name}.npz")

    def xy(ids):
        return np.stack([means[p] for p in ids]), np.array([labels[p]["target"] for p in ids])

    oof = []
    chosen_c = {}
    for fold in folds:
        train = [p for k in folds if k != fold for p in split[k]]
        model = make_model().fit(*xy(train))
        chosen_c[fold] = float(model[-1].C_[0])
        x_val, _ = xy(split[fold])
        for pid, prob in zip(split[fold], model.predict_proba(x_val)[:, 1]):
            oof.append({"patient_id": pid, "fold": fold, "site": labels[pid]["site"],
                        "target": labels[pid]["target"], "probability": float(prob)})
        print(f"{fold}: C = {chosen_c[fold]:.2g}", flush=True)
    y = [r["target"] for r in oof]
    p = [r["probability"] for r in oof]
    thr = youden_threshold(y, p)
    dev = {**summary(y, p), "youden": at_threshold(y, p, thr), "chosen_C": chosen_c,
           "site_only_baseline_auc": site_only_auc(oof), "within_site": within_site_auc(oof)}

    test, test_rows = None, []
    if "test" in split:   # split with a held-out test partition (older design)
        dev_ids = [p for k in folds for p in split[k]]
        final = make_model().fit(*xy(dev_ids))
        x_test, y_test = xy(split["test"])
        p_test = final.predict_proba(x_test)[:, 1]
        lo, hi = bootstrap_auc_ci(y_test, p_test)
        test_rows = [{"patient_id": pid, "site": labels[pid]["site"], "target": labels[pid]["target"],
                      "probability": float(q)} for pid, q in zip(split["test"], p_test)]
        test = {"auc": summary(y_test, p_test)["auc"], "auc_ci95": [lo, hi], "n": len(y_test),
                "n_mut": int(y_test.sum()), "chosen_C": float(final[-1].C_[0]),
                **at_threshold(y_test, p_test, thr), "within_site": within_site_auc(test_rows)}

    name = f"tcga_meanpool_{features_dir.name}"
    run_dir = ROOT / "runs" / cfg.get("run_group", "") / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    run_dir.mkdir(parents=True)
    metrics = {"name": name, "features_dir": str(features_dir), "split": cfg.get("split") or "split.csv",
               "threshold": thr, "threshold_rule": "Youden J on the out-of-fold probabilities",
               "development": dev, "test": test}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for fname, rows in (("oof_predictions.csv", oof), ("test_predictions.csv", test_rows)):
        if not rows:
            continue
        with open(run_dir / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    text = f"""# Reference model · mean of {features_dir.name} features + logistic regression

| | Cross-validation (5-fold OOF) |
|---|---|
| Patients (MUT) | {dev['n']} ({dev['n_mut']}) |
| **AUC** (95% CI) | **{dev['auc']:.3f}** ({dev['auc_ci95'][0]:.3f}-{dev['auc_ci95'][1]:.3f}) |
| Within-site AUC | {dev['within_site']['weighted_auc']:.3f} |
| Sensitivity / specificity | {dev['youden']['sensitivity']:.2f} / {dev['youden']['specificity']:.2f} |

Permutation p = {dev['permutation_p']:.3f}; site-only baseline AUC = {dev['site_only_baseline_auc']:.3f}.
Threshold {thr:.3f} (Youden). C per fold: {', '.join(f'{v:.2g}' for v in chosen_c.values())}.
"""
    if test is not None:
        text += (f"\nHeld-out test partition: AUC {test['auc']:.3f} ({test['auc_ci95'][0]:.3f}-{test['auc_ci95'][1]:.3f}), "
                 f"n = {test['n']}.\n")
    (run_dir / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
