"""Table of finished cross-validation runs, grouped by folder, best first inside each group:
OOF AUC (+95% CI), AUC per seed, permutation p, within-site AUC, site-only baseline, best epochs, test AUC,
and the paired difference to a reference run (ΔAUC on the same patients, bootstrap 95% CI and p).

    python scripts/compare_runs.py                         # every run; writes runs/comparison.md/.png
    python scripts/compare_runs.py tcga/sweep_r1           # one group (files written in that folder)
    python scripts/compare_runs.py tcga/sweep_r2 --ref r2_sitecv_base

Reference: --ref <name part>, else the run of the group whose name contains "base", else the main
tcga_phikon run. ΔAUC is only computed when both runs predicted exactly the same patients.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.metrics import paired_delta_auc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("group", nargs="?", default="")
ap.add_argument("--ref", default=None)
args = ap.parse_args()
base = ROOT / "runs" / args.group


def oof_of(run: Path) -> pd.Series | None:
    f = run / "oof_predictions.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    return d.groupby("patient_id").agg(target=("target", "first"), p=("probability", "mean"))


rows = []
for mpath in base.rglob("metrics.json"):
    run = mpath.parent
    if run.name.startswith("eval_"):
        continue
    m = json.loads(mpath.read_text(encoding="utf-8"))
    if "seed_averaged" in m:
        s = m["seed_averaged"]
        epochs = []
        if (run / "folds.csv").exists():
            with open(run / "folds.csv", encoding="utf-8") as f:
                epochs = [int(r["best_epoch"]) for r in csv.DictReader(f)]
        seeds = " / ".join(f"{v['auc']:.3f}" for v in m["per_seed"].values())
        tests = sorted(run.glob("eval_test_*/metrics.json"))
        test = json.loads(tests[-1].read_text(encoding="utf-8"))["auc"] if tests else float("nan")
        within = m.get("within_site", {}).get("weighted_auc", float("nan"))
        site = m.get("site_only_baseline_auc", float("nan"))
        epoch = sum(epochs) / len(epochs) if epochs else float("nan")
    elif "development" in m:          # mean-pool reference model
        s = m["development"]
        seeds, epoch = "-", float("nan")
        test = m["test"]["auc"] if m.get("test") else float("nan")
        within, site = s["within_site"]["weighted_auc"], s["site_only_baseline_auc"]
    else:
        continue
    rows.append({"group": str(run.parent.relative_to(ROOT / "runs")).replace("\\", "/"), "run": run.name,
                 "path": run, "auc": s["auc"], "ci": f"{s['auc_ci95'][0]:.3f}-{s['auc_ci95'][1]:.3f}",
                 "seeds": seeds, "p": s["permutation_p"], "within": within, "site": site, "epoch": epoch,
                 "test": test})

# reference run for the paired comparison
ref = None
if args.ref:
    exact = [r for r in rows if r["run"].split("_", 1)[1] == args.ref]   # <time>_<name>: exact name first
    ref = (sorted(exact, key=lambda r: r["run"])[-1] if exact else
           next((r for r in rows if args.ref in r["run"]), None))
if ref is None:
    ref = next((r for r in rows if "base" in r["run"].split("_", 1)[1]), None)
if ref is None:
    main = sorted((ROOT / "runs" / "tcga" / "main").glob("*_tcga_phikon"))
    ref = {"run": main[-1].name, "path": main[-1]} if main else None
ref_oof = oof_of(ref["path"]) if ref else None
for r in rows:
    r["delta"] = ""
    o = oof_of(r["path"])
    if ref_oof is None or o is None or r["path"] == ref["path"] or set(o.index) != set(ref_oof.index):
        continue
    o = o.loc[ref_oof.index]
    d = paired_delta_auc(o["target"].values, o["p"].values, ref_oof["p"].values)
    r["delta"] = f"{d['delta']:+.3f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}), p={d['p']:.2f}"

rows.sort(key=lambda r: (r["group"], -r["auc"]))
lines = [f"Reference for ΔAUC: {ref['run'] if ref else '-'} (paired bootstrap on the same patients)", "",
         "| Group | Run | OOF AUC | 95% CI | ΔAUC vs reference | AUC per seed | perm. p | within-site | site-only | mean best epoch | test AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
lines += [f"| {r['group']} | {r['run']} | {r['auc']:.3f} | {r['ci']} | {r['delta']} | {r['seeds']} | {r['p']:.3f} | "
          f"{r['within']:.3f} | {r['site']:.3f} | {r['epoch']:.1f} | {'' if r['test'] != r['test'] else f'{r['test']:.3f}'} |"
          for r in rows]
text = "\n".join(lines)
(base / "comparison.md").write_text(text + "\n", encoding="utf-8")
print(text)

# forest plot of the same table (comparison.png)
if rows:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        lo, hi = map(float, r["ci"].split("-"))
        ax.plot([lo, hi], [i, i], c="#4C72B0", lw=1.5)
        ax.plot(r["auc"], i, "o", c="#4C72B0")
        if r["within"] == r["within"]:
            ax.plot(r["within"], i, "x", c="#C44E52")
        ax.text(hi + 0.005, i, f"{r['auc']:.3f}", va="center", fontsize=7)
    ax.set_yticks(range(len(rows)), [f"{r['group'].split('/')[-1]} · {r['run'].split('_', 1)[1]}" for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0.5, ls=":", c="gray")
    ax.set_xlabel("OOF AUC with 95% CI (o)   ·   within-site AUC (x)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(base / "comparison.png", dpi=200)
    plt.close(fig)
