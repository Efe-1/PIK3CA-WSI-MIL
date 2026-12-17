"""PIK3CA labels from a cBioPortal ``mutations.txt`` file, joined to the GDC slide catalogue.

Input (cBioPortal: study -> Query -> gene PIK3CA -> Download -> "Mutations"): tab-separated, columns
``STUDY_ID  SAMPLE_ID  PIK3CA``. Cell values (exact, case-sensitive):

    WT                     profiled, no PIK3CA mutation                      -> WT
    NP                     not profiled for mutations                        -> excluded (never WT)
    E545K H1047R ...       space-separated protein changes; '=' = synonymous
        >= 1 protein-altering change                                         -> MUT
        only synonymous changes (e.g. L764=)                                 -> excluded (uncertain)
    empty / anything else                                                    -> excluded (never guessed)

Rule ``pik3ca_mutcalls_v1`` - the same rule as the original 164-patient cohort (WSI-Research-Platform,
``CbioportalMutationsScheme`` without driver annotation).

Only primary-tumour samples (type 01) are used. A sample listed twice with different values is a conflict
and excluded. A patient is eligible only with a label AND at least one diagnostic primary-tumour slide.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from .tcga import SlideFile, TcgaNameError, patient_of_sample

RULE = "pik3ca_mutcalls_v1"
_TOKEN_RE = re.compile(r"^[A-Z*][A-Za-z0-9_*=]*$")
COLUMNS = ["patient_id", "site", "eligible", "label", "target", "raw_value", "exclusion_reason", "slides"]


def classify(raw: str | None) -> tuple[str | None, str]:
    """(label 'MUT'/'WT' or None, reason)."""
    if raw is None or not raw.strip():
        return None, "label_missing:empty_value"
    if raw == "WT":
        return "WT", ""
    if raw == "NP":
        return None, "label_not_profiled:not_profiled_for_mutations"
    tokens = raw.split(" ")
    if any(not _TOKEN_RE.match(t) for t in tokens):
        return None, "label_unknown:unparseable_value"
    if all(t.endswith("=") for t in tokens):
        return None, "label_uncertain:synonymous_variants_only"
    return "MUT", ""


def read_mutations(path: Path, gene: str = "PIK3CA") -> tuple[dict[str, str], dict]:
    """sample_id -> raw value (primary tumour samples only) and a summary of what was read."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames is None or "SAMPLE_ID" not in reader.fieldnames or gene not in reader.fieldnames:
            raise ValueError(f"{path}: expected tab-separated columns SAMPLE_ID and {gene}, found {reader.fieldnames}")
        rows = list(reader)
    values: dict[str, str] = {}
    conflicts: set[str] = set()
    types: Counter = Counter()
    studies = Counter(r.get("STUDY_ID", "") for r in rows)
    for r in rows:
        sample = r["SAMPLE_ID"]
        try:
            _, stype = patient_of_sample(sample)
        except TcgaNameError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        types[stype] += 1
        if stype != "01":
            continue
        raw = r[gene] if r[gene] is not None else ""
        if sample in values and values[sample] != raw:
            conflicts.add(sample)
        values.setdefault(sample, raw)
    summary = {"rows": len(rows), "studies": dict(studies), "sample_types": dict(types),
               "primary_samples": len(values), "conflicting_samples": sorted(conflicts)}
    for s in conflicts:
        values[s] = "\0conflict"
    return values, summary


def build_labels(values: dict[str, str], slides: list[SlideFile], unusable=()) -> list[dict]:
    """One row per patient that has a mutation row or a slide. ``unusable``: slide file names that cannot be
    cut by the patch plan (no MPP); they are left out, and a patient with no other slide is excluded."""
    by_patient: dict[str, list[str]] = {}
    lost: set[str] = set()
    for s in slides:
        if s.sample_type == "01" and s.slide_kind == "DX":
            if s.file_name in unusable:
                lost.add(s.patient_id)
                continue
            by_patient.setdefault(s.patient_id, []).append(s.file_name)
    raw_by_patient = {patient_of_sample(sample)[0]: raw for sample, raw in values.items()}
    rows = []
    for pid in sorted(set(raw_by_patient) | set(by_patient)):
        raw = raw_by_patient.get(pid)
        if raw == "\0conflict":
            label, reason, raw = None, "label_conflict:sample_listed_twice_with_different_values", ""
        elif raw is None:
            label, reason = None, "label_missing:patient_not_in_mutation_file"
        else:
            label, reason = classify(raw)
        files = sorted(by_patient.get(pid, []))
        if label and not files:
            label, reason = None, ("no_eligible_slide:slide_without_resolution_mpp" if pid in lost
                                   else "no_eligible_slide:no_primary_diagnostic_slide")
        rows.append({"patient_id": pid, "site": pid[5:7], "eligible": "yes" if label else "no", "label": label or "",
                     "target": {"MUT": 1, "WT": 0}.get(label, ""), "raw_value": raw or "",
                     "exclusion_reason": reason, "slides": ";".join(files)})
    return rows


def write_labels(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
