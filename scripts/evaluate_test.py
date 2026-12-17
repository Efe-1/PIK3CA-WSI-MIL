"""Test a trained run on the held-out test patients (or any partition) and report how often it is right.

    python scripts/evaluate_test.py                              # latest run, test partition
    python scripts/evaluate_test.py --run runs\\20261204-..._phikon_full
    python scripts/evaluate_test.py --partition fold_1           # any other partition

Prediction = average probability of all models of the run (every seed x fold); MUT if >= the run's threshold
(chosen on development data only). Writes runs/<run>/eval_<partition>_<time>/:
    predictions.csv   patient, site, true label, probability, predicted label, correct?
    metrics.json      AUC (+95% CI), accuracy, sensitivity, specificity, confusion matrix
    roc.png, confusion.png, probabilities.png, report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.data import load_bags, load_labels, load_split, resolve_data  # noqa: E402
from pik3ca_wsi_mil.ensemble import RunEnsemble, latest_run  # noqa: E402
from pik3ca_wsi_mil.metrics import at_threshold, auc, bootstrap_auc_ci  # noqa: E402
from pik3ca_wsi_mil.progress import Progress  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder (default: the latest)")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run) if args.run else latest_run()

    ens_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    data_dir, features_dir = resolve_data(ens_cfg)
    labels = load_labels(data_dir)
    ids = load_split(data_dir, ens_cfg.get("split"))[args.partition]
    progress = Progress("evaluate", f"Test · {run_dir.name} · {args.partition}", len(ids), "hasta", "hasta",
                        open_window=not args.no_window)
    try:
        ens = RunEnsemble(run_dir)
        bags = load_bags(ids, features_dir, labels, lazy=ens_cfg.get("lazy_features", False),
                         centering=ens_cfg.get("feature_centering"),
                         cache=data_dir / f"meanpool_{Path(features_dir).name}.npz")
        rows = []
        for i, bag in enumerate(bags, 1):
            p, _, _ = ens.predict(bag.features)
            pred = int(p >= ens.threshold)
            rows.append({"patient_id": bag.patient_id, "site": bag.site, "true": "MUT" if bag.target else "WT",
                         "probability": round(p, 4), "predicted": "MUT" if pred else "WT",
                         "correct": pred == bag.target, "target": bag.target})
            right = sum(r["correct"] for r in rows)
            progress.write(items_done=i, current=bag.patient_id, current_done=i, current_total=len(bags),
                           info=f"şu ana kadar doğru: {right}/{i} (%{100 * right / i:.0f})")
        report(run_dir, args.partition, ens, rows)
    except BaseException as exc:
        progress.failed(exc)
        raise
    progress.done()


def report(run_dir: Path, partition: str, ens: RunEnsemble, rows: list[dict]) -> None:
    out = run_dir / f"eval_{partition}_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir()
    y = np.array([r["target"] for r in rows])
    p = np.array([r["probability"] for r in rows])
    m = at_threshold(y, p, ens.threshold)
    a = auc(y, p)
    lo, hi = bootstrap_auc_ci(y, p)
    metrics = {"run": run_dir.name, "partition": partition, "patients": len(rows), "mut": int(y.sum()),
               "auc": a, "auc_ci95": [lo, hi], "threshold": ens.threshold, "models": len(ens.members), **m}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    import csv
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "target"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot(fpr, tpr, lw=2, label=f"AUC {a:.2f} (95% CI {lo:.2f}-{hi:.2f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="chance")
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity"); ax.set_title(f"ROC · {partition}")
    ax.legend(loc="lower right", fontsize=8); fig.tight_layout(); fig.savefig(out / "roc.png", dpi=200); plt.close(fig)

    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14, color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["WT", "MUT"]); ax.set_yticks([0, 1], ["WT", "MUT"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"threshold {ens.threshold:.2f}")
    fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 2.6))
    rng = np.random.default_rng(0)
    for t, col in ((0, "#4C72B0"), (1, "#C44E52")):
        k = y == t
        ax.scatter(p[k], t + rng.uniform(-0.15, 0.15, k.sum()), c=col, s=25)
    ax.axvline(ens.threshold, color="k", ls="--", lw=1)
    ax.set_yticks([0, 1], ["true WT", "true MUT"]); ax.set_xlabel("predicted probability of MUT")
    fig.tight_layout(); fig.savefig(out / "probabilities.png", dpi=200); plt.close(fig)

    text = f"""# Test result · {run_dir.name} · {partition}

| | |
|---|---|
| Patients | {len(rows)} ({int(y.sum())} MUT, {len(rows) - int(y.sum())} WT) |
| **AUC** | **{a:.3f}** (95% CI {lo:.3f}-{hi:.3f}) · 0.5 = chance |
| Correct (accuracy) | {m['tp'] + m['tn']}/{len(rows)} = {100 * m['accuracy']:.0f}% |
| Sensitivity (MUT found) | {m['tp']}/{m['tp'] + m['fn']} = {100 * m['sensitivity']:.0f}% |
| Specificity (WT found) | {m['tn']}/{m['tn'] + m['fp']} = {100 * m['specificity']:.0f}% |
| Balanced accuracy | {100 * m['balanced_accuracy']:.0f}% |
| Threshold | {ens.threshold:.3f} (chosen on development data) |
| Models averaged | {len(ens.members)} |

Note: with {int(y.sum())} MUT patients every percentage is uncertain; the AUC interval shows how much.
"""
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
