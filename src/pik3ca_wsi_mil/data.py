"""Patients, labels, folds and feature bags.

Where the data of an experiment are is set in its config:
    data_dir:     folder with labels.csv and split.csv   (default "data": the original 164-patient cohort;
                  "data/tcga_brca": the whole TCGA-BRCA cohort)
    feature_set:  features in <data_dir>/features/<feature_set>/<slide stem>.npy   (original cohort), or
    features_dir: any folder of <slide stem>.npy; "library:phikon" = <patch library>/features/phikon

A patient's bag is the row-wise concatenation of the patch features of all of its slides
(as in WSI-Research-Platform). Partition order follows ``split.csv`` (column ``order``), which is the
order the original application trained in, so results are reproducible.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


@dataclass(frozen=True)
class PatientBag:
    patient_id: str
    site: str
    target: int                     # 1 = MUT, 0 = WT
    parts: tuple[np.ndarray, ...]   # one [patches, dim] array per slide (in RAM, or memory-mapped from disk)
    offset: np.ndarray | None = None  # [dim] subtracted from every patch (feature_centering), or None

    @property
    def features(self) -> np.ndarray:
        """All patches of the patient, [patches, dim] (read from disk when memory-mapped)."""
        x = self.parts[0] if len(self.parts) == 1 else np.concatenate(self.parts, axis=0)
        return x if self.offset is None else x - self.offset

    @property
    def n_patches(self) -> int:
        return sum(len(p) for p in self.parts)

    def take(self, idx: np.ndarray) -> np.ndarray:
        """Rows ``idx`` of ``features`` without reading the whole bag (fast on memory-mapped files)."""
        if len(self.parts) == 1:
            part = self.parts[0]
            x = part[np.sort(idx)] if isinstance(part, np.memmap) else part[idx]
            return x if self.offset is None else x - self.offset
        return self.features[idx]


def resolve_data(cfg: dict) -> tuple[Path, Path]:
    """(data_dir, features_dir) of an experiment config (see the module docstring)."""
    data_dir = ROOT / cfg.get("data_dir", "data")
    feats = cfg.get("features_dir")
    if feats and str(feats).startswith("library:"):
        path_file = ROOT / "data" / "library_path.txt"
        if not path_file.exists():
            raise FileNotFoundError("no patch library yet (data/library_path.txt): run build_dataset.py first")
        features_dir = Path(path_file.read_text(encoding="utf-8").strip()) / "features" / str(feats).split(":", 1)[1]
    elif feats:
        features_dir = Path(feats) if Path(feats).is_absolute() else ROOT / feats
    else:
        features_dir = data_dir / "features" / cfg["feature_set"]
    return data_dir, features_dir


def load_labels(data_dir: Path = DATA) -> dict[str, dict]:
    """Eligible (labelled) patients: patient_id -> {site, label, target, slides}."""
    with open(data_dir / "labels.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["eligible"] == "yes"]
    return {r["patient_id"]: {"site": r["site"], "label": r["label"], "target": int(r["target"]),
                              "slides": r["slides"].split(";")} for r in rows}


def load_split(data_dir: Path = DATA, name: str | None = None) -> dict[str, list[str]]:
    """partition -> patient ids, in their original order. ``name``: config key ``split`` (None = split.csv,
    "sitecv" = split_sitecv.csv: development folds that hold out whole hospitals; same test partition). Patients that are no longer eligible in labels.csv
    (e.g. excluded later because their only slide has no MPP) are left out, with a note on stderr."""
    eligible = set(load_labels(data_dir))
    parts: dict[str, list[tuple[int, str]]] = {}
    dropped = []
    with open(data_dir / (f"split_{name}.csv" if name else "split.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["patient_id"] not in eligible:
                dropped.append(f"{r['patient_id']} ({r['partition']})")
                continue
            parts.setdefault(r["partition"], []).append((int(r["order"]), r["patient_id"]))
    if dropped:
        print(f"note: {len(dropped)} patient(s) of split.csv are no longer eligible and are left out: "
              f"{', '.join(dropped)}", file=sys.stderr)
    return {k: [pid for _, pid in sorted(v)] for k, v in sorted(parts.items())}


def patient_means(ids: list[str], labels: dict, features_dir: Path, cache: Path | None = None) -> dict[str, np.ndarray]:
    """Mean patch feature of each patient (all slides), float32; cached in ``cache`` (.npz) when given."""
    means: dict[str, np.ndarray] = {}
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        means = {pid: z[pid] for pid in z.files}
    todo = [pid for pid in ids if pid not in means]
    for i, pid in enumerate(todo, 1):
        total, count = None, 0
        for slide in labels[pid]["slides"]:
            a = np.load(Path(features_dir) / f"{slide.removesuffix('.svs')}.npy", mmap_mode="r", allow_pickle=False)
            for start in range(0, len(a), 20000):           # in chunks: float64 sums, little memory
                block = np.asarray(a[start:start + 20000], dtype=np.float64)
                total = block.sum(0) if total is None else total + block.sum(0)
                count += len(block)
        means[pid] = (total / count).astype(np.float32)
        if i % 100 == 0 or i == len(todo):
            print(f"  patient means {i}/{len(todo)}", flush=True)
    if todo and cache is not None:
        np.savez(cache, **means)
    return means


def centering_offsets(mode: str | None, patient_ids: list[str], features_dir: Path, labels: dict,
                      cache: Path | None = None) -> dict[str, np.ndarray]:
    """Per-patient vector subtracted from every patch (config ``feature_centering``), label-free:
        None       nothing
        "site"     mean feature of the patient's hospital (average of the means of ALL eligible patients of
                   that hospital in labels.csv; hospitals never mix development and test, so a test
                   hospital's mean comes from its own unlabelled slides only)
        "patient"  the patient's own mean feature (removes the slide-wide colour/appearance of every slide)
    """
    if not mode:
        return {}
    if mode == "patient":
        return patient_means(patient_ids, labels, features_dir, cache)
    if mode != "site":
        raise ValueError(f"unknown feature_centering: {mode}")
    means = patient_means(list(labels), labels, features_dir, cache)
    by_site: dict[str, list[np.ndarray]] = {}
    for pid, info in labels.items():
        by_site.setdefault(info["site"], []).append(means[pid])
    site_mean = {s: np.mean(v, axis=0).astype(np.float32) for s, v in by_site.items()}
    return {pid: site_mean[labels[pid]["site"]] for pid in patient_ids}


def load_bags(patient_ids: list[str], features_dir: Path, labels: dict[str, dict],
              lazy: bool = False, centering: str | None = None, cache: Path | None = None) -> list[PatientBag]:
    """lazy=False: features in RAM as float32 (small cohorts). lazy=True: memory-mapped float16 files, read
    from disk when used (cohorts larger than the RAM, e.g. ~30 GB for the whole TCGA-BRCA).
    centering: see ``centering_offsets``; ``cache``: .npz of patient means (made when missing)."""
    folder = Path(features_dir)
    offsets = centering_offsets(centering, patient_ids, folder, labels, cache)
    bags = []
    for pid in patient_ids:
        info = labels[pid]
        arrays = []
        for slide in info["slides"]:
            path = folder / f"{slide.removesuffix('.svs')}.npy"
            if not path.exists():
                raise FileNotFoundError(f"no features for {slide} in {folder}")
            if lazy:
                arrays.append(np.load(path, mmap_mode="r", allow_pickle=False))
            else:
                arrays.append(np.load(path, allow_pickle=False).astype(np.float32, copy=False))
        parts = tuple(arrays) if lazy else (np.concatenate(arrays, axis=0),)
        bags.append(PatientBag(pid, info["site"], info["target"], parts, offsets.get(pid)))
    return bags
