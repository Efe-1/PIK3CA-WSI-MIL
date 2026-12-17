"""Make the PIK3CA label table of the whole TCGA-BRCA cohort.

    python scripts/build_labels.py --mutations path/to/mutations.txt

Reads the cBioPortal mutations file (rule in src/pik3ca_wsi_mil/labels.py) and the GDC slide catalogue
(data/tcga_brca/gdc_slides.csv, made by build_dataset.py), and writes

    data/tcga_brca/labels.csv            one row per patient: label, reason if excluded, slide file names
    data/tcga_brca/labels_record.json    input file SHA-256, counts, rule, comparison with data/labels.csv

The original 164-patient labels (data/labels.csv) are compared patient by patient; any disagreement stops
the script, because it would mean that the two label sources do not match.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.labels import RULE, build_labels, read_mutations, write_labels  # noqa: E402
from pik3ca_wsi_mil.tcga import load_catalogue, sha256_of  # noqa: E402

OUT = ROOT / "data" / "tcga_brca"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutations", required=True, help="cBioPortal mutations.txt (tab-separated)")
    ap.add_argument("--catalogue", default=str(OUT / "gdc_slides.csv"))
    ap.add_argument("--gene", default="PIK3CA")
    args = ap.parse_args()

    src = Path(args.mutations)
    values, summary = read_mutations(src, args.gene)
    slides = load_catalogue(Path(args.catalogue))
    unusable_path = OUT / "unusable_slides.json"     # written by build_dataset.py (slides without MPP)
    unusable = json.loads(unusable_path.read_text(encoding="utf-8")) if unusable_path.exists() else {}
    rows = build_labels(values, slides, unusable)

    # keep an exact copy of the input next to the labels (the download folder may be cleaned)
    OUT.mkdir(parents=True, exist_ok=True)
    digest = sha256_of(src)
    snapshot = OUT / f"mutations_{digest[:12]}.txt"
    if not snapshot.exists():
        shutil.copyfile(src, snapshot)

    # agreement with the original cohort
    old = {}
    old_path = ROOT / "data" / "labels.csv"
    if old_path.exists():
        with open(old_path, newline="", encoding="utf-8") as f:
            old = {r["patient_id"]: r for r in csv.DictReader(f)}
    new = {r["patient_id"]: r for r in rows}
    mismatches = [pid for pid, r in old.items() if r["eligible"] == "yes"
                  and (pid not in new or new[pid]["label"] != r["label"])]
    missing_old = [pid for pid, r in old.items() if r["eligible"] == "yes" and new.get(pid, {}).get("eligible") != "yes"]

    eligible = [r for r in rows if r["eligible"] == "yes"]
    counts = Counter(r["label"] for r in eligible)
    reasons = Counter(r["exclusion_reason"] for r in rows if r["eligible"] == "no")
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(), "rule": RULE, "gene": args.gene,
        "mutations_file": str(src), "mutations_sha256": digest, "mutations_snapshot": snapshot.name,
        "catalogue": str(Path(args.catalogue).name), "read": summary, "unusable_slides": sorted(unusable),
        "patients": len(rows), "eligible": len(eligible), "MUT": counts["MUT"], "WT": counts["WT"],
        "excluded": dict(reasons), "sites": len({r["site"] for r in eligible}),
        "check_against_data_labels_csv": {"compared": sum(r["eligible"] == "yes" for r in old.values()),
                                          "label_mismatches": mismatches, "no_longer_eligible": missing_old},
    }
    print(f"read {summary['rows']} rows ({summary['primary_samples']} primary-tumour samples; "
          f"sample types {summary['sample_types']}; studies {summary['studies']})")
    if summary["conflicting_samples"]:
        print(f"WARNING: {len(summary['conflicting_samples'])} sample(s) listed twice with different values "
              f"(excluded): {summary['conflicting_samples'][:5]}")
    print(f"patients {len(rows)}: eligible {len(eligible)} (MUT {counts['MUT']}, WT {counts['WT']}), "
          f"{len({r['site'] for r in eligible})} sites")
    for reason, n in reasons.most_common():
        print(f"  excluded {n:4d}  {reason}")
    if old:
        print(f"check against data/labels.csv: {record['check_against_data_labels_csv']['compared']} patients "
              f"compared, {len(mismatches)} label mismatches, {len(missing_old)} no longer eligible")
    if mismatches:
        sys.exit(f"STOP: labels differ from the original cohort for {mismatches[:10]}; nothing written")
    write_labels(rows, OUT / "labels.csv")
    (OUT / "labels_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'labels.csv'}")


if __name__ == "__main__":
    main()
