"""Split a labelled cohort into a site-disjoint test set and 5 stratified development folds.

    python scripts/make_split.py                         # data/tcga_brca (defaults below)
    python scripts/make_split.py --data-dir data/tcga_brca --test-sites A1 A8 AC AQ C8 LQ OK OL

Design (fixed before any model is trained on the cohort):
  test       = every eligible patient of the given hospitals (site-disjoint: those hospitals never appear in
               development, so the test measures generalisation to new hospitals). Default = the original
               test hospitals except E2, which alone would push the test share from 21 % to 30 %.
  fold_1..5  = the other patients, stratified by label (each fold has the cohort's MUT rate), seeded.
Writes <data_dir>/split.csv (patient_id, partition, order) and split.json (design, counts, SHA-256 lock of the
test set). Refuses to overwrite an existing split unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_SITES = ["A1", "A8", "AC", "AQ", "C8", "LQ", "OK", "OL"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/tcga_brca")
    ap.add_argument("--test-sites", nargs="+", default=DEFAULT_TEST_SITES)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--group-by-site", action="store_true",
                    help="development folds hold out whole hospitals (StratifiedGroupKFold); written to split_sitecv.csv")
    ap.add_argument("--no-test", action="store_true",
                    help="no held-out test partition: EVERY eligible patient goes into the folds (with "
                         "--group-by-site: whole hospitals per fold, every hospital tested once); split_allsitecv.csv")
    args = ap.parse_args()
    if args.no_test:
        args.test_sites = []

    data_dir = ROOT / args.data_dir
    out = data_dir / ("split_allsitecv.csv" if args.no_test and args.group_by_site else
                      "split_all.csv" if args.no_test else
                      "split_sitecv.csv" if args.group_by_site else "split.csv")
    if args.folds != 5:   # e.g. split_allsitecv10.csv
        out = out.with_name(f"{out.stem}{args.folds}.csv")
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} exists; a split is fixed once models are trained on it (use --overwrite deliberately)")
    with open(data_dir / "labels.csv", newline="", encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["eligible"] == "yes"), key=lambda r: r["patient_id"])

    test = [r for r in rows if r["site"] in args.test_sites]
    dev = [r for r in rows if r["site"] not in args.test_sites]
    y = np.array([int(r["target"]) for r in dev])
    part = {r["patient_id"]: "test" for r in test}
    if args.group_by_site:
        groups = [r["site"] for r in dev]
        parts = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed).split(np.zeros(len(y)), y, groups)
    else:
        parts = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(np.zeros(len(y)), y)
    for k, (_, idx) in enumerate(parts, 1):
        for i in idx:
            part[dev[i]["patient_id"]] = f"fold_{k}"

    order: Counter = Counter()
    lines = []
    for r in rows:
        p = part[r["patient_id"]]
        lines.append({"patient_id": r["patient_id"], "partition": p, "order": order[p]})
        order[p] += 1
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["patient_id", "partition", "order"])
        w.writeheader()
        w.writerows(lines)
    tmp.replace(out)

    counts = {}
    for p in sorted(set(part.values())):
        g = [r for r in rows if part[r["patient_id"]] == p]
        counts[p] = {"patients": len(g), "mut": sum(r["label"] == "MUT" for r in g),
                     "sites": len({r["site"] for r in g})}
    lock = hashlib.sha256("".join(f"{r['patient_id']}\t{r['label']}\n" for r in sorted(test, key=lambda r: r["patient_id"]))
                          .encode()).hexdigest()
    (out.with_suffix(".json")).write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": ("no test partition (all patients in the folds) + " if args.no_test else "site-disjoint test + ")
                  + ("site-grouped stratified folds" if args.group_by_site else "stratified folds"),
        "test_sites": args.test_sites, "seed": args.seed, "folds": args.folds,
        "fold_algorithm": ("sklearn StratifiedGroupKFold(shuffle=True) on label, groups = site" if args.group_by_site
                           else "sklearn StratifiedKFold(shuffle=True) on label") + ", patients sorted by id",
        "counts": counts, "test_lock_sha256": lock,
        "test_lock_algorithm": "sha256 over sorted 'patient_id<TAB>label<LF>' lines of the test partition"},
        indent=2), encoding="utf-8")
    for p, c in counts.items():
        print(f"{p:7s} {c['patients']:4d} patients, {c['mut']:3d} MUT ({100 * c['mut'] / c['patients']:.0f}%), "
              f"{c['sites']} sites")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
