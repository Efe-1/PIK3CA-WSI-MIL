"""Patch library: the tissue patches of every slide, kept as JPEG at 20x, plus their features.

The slides themselves (~1-2 GB each) are not kept. What a model ever sees of a slide - its tissue
patches at 0.5 um/px, 224 x 224 px - is stored once, so new feature extractors, stain normalisation or other
experiments do not need the slides again.

Layout of a library folder::

    <library>/
      LIBRARY.json                       settings of this library (patch size, resolution, JPEG quality ...)
      catalogue.csv                      the GDC slide list it was built from
      patches/<patient_id>/<stem>.zip    one zip per slide; entries "<x>_<y>.jpg" (level-0 pixel coordinates);
                                         every tissue patch, or a seeded random subset (record: saved_coords)
      features/<extractor>/<stem>.npy    [patches, dim] float16, rows in the order of the record's coords
      records/<stem>.json                written LAST: the slide is in the library only when its record exists
                                         (source MD5, patch coordinates, counts, SHA-256 of zip and features)

Two ways to fill it:
  * patches only (``build_slide(extractor=None)``): every tissue patch is saved; features are computed later
    from the library with ``add_features`` (no slide needed).
  * patches + features (``build_slide(extractor)``): features from every tissue patch while the slide is
    open; JPEGs saved for all or for a seeded subset (``max_saved``), when the disk cannot hold them all.

``<stem>`` is the official slide file name without ``.svs`` (contains the slide UUID: unique).
Patches are selected exactly as before (tissue mask on a thumbnail, non-overlapping grid, >= 50 % tissue),
read at full resolution and resized to 224 px (Lanczos). Features are always computed from the decoded JPEG,
i.e. from exactly what the library keeps, so both ways give the same features.
"""

from __future__ import annotations

import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from .extraction.full_tissue import tissue_candidates
from .extraction.image_quality import tissue_fraction
from .extraction.patch_sampler import PatchSample, read_patch
from .tcga import SlideFile, sha256_of

LIBRARY_VERSION = 1


@dataclass(frozen=True)
class LibrarySettings:
    patch_size: int = 224
    target_mpp: float = 0.5
    min_tissue_fraction: float = 0.5
    background_threshold: int = 235
    jpeg_quality: int = 95
    max_saved_patches: int | None = None   # JPEGs kept per slide when features are extracted at the same time
                                           # (seeded random subset; None = all). Each record says what was saved.

    def as_dict(self) -> dict:
        return {"library_version": LIBRARY_VERSION, "patch_size": self.patch_size, "target_mpp": self.target_mpp,
                "min_tissue_fraction": self.min_tissue_fraction,
                "background_threshold": self.background_threshold, "jpeg_quality": self.jpeg_quality,
                "max_saved_patches": self.max_saved_patches,
                "saved_subset": "patches-only slides: every tissue patch. With features: every patch, or a random "
                                "subset of the tissue candidates, numpy default_rng(seed = first 8 hex digits of "
                                "the GDC file id); features are always computed from every tissue patch",
                "patch_format": "JPEG, 4:4:4 chroma (no subsampling), RGB",
                "resize": "Lanczos from the finest pyramid level at least as fine as target_mpp",
                "selection": "tissue mask (Otsu on HSV saturation, thumbnail 2048 px); non-overlapping grid; "
                             "cell kept if mask coverage and the patch's own non-white fraction >= min_tissue"}


class Library:
    def __init__(self, root: Path, settings: LibrarySettings | None = None) -> None:
        self.root = Path(root)
        meta = self.root / "LIBRARY.json"
        if meta.exists():
            stored = json.loads(meta.read_text(encoding="utf-8"))
            current = LibrarySettings(**{k: stored.get(k) for k in ("patch_size", "target_mpp", "min_tissue_fraction",
                                                                     "background_threshold", "jpeg_quality",
                                                                     "max_saved_patches")})
            if settings is not None and self._fixed(settings) != self._fixed(current):
                raise ValueError(f"{meta} was built with other settings {current}; use a new library folder")
            self.settings = settings or current
        else:
            self.settings = settings or LibrarySettings()
            self.root.mkdir(parents=True, exist_ok=True)
            meta.write_text(json.dumps({**self.settings.as_dict(),
                                        "created_at": datetime.now(timezone.utc).isoformat()}, indent=2),
                            encoding="utf-8")
        for sub in ("patches", "features", "records"):
            (self.root / sub).mkdir(exist_ok=True)

    @staticmethod
    def _fixed(st: LibrarySettings) -> tuple:
        """Settings that must be the same for every slide of a library (they define what a patch is)."""
        return (st.patch_size, st.target_mpp, st.min_tissue_fraction, st.background_threshold, st.jpeg_quality)

    # ----- paths
    def zip_path(self, s: SlideFile) -> Path:
        return self.root / "patches" / s.patient_id / f"{s.stem}.zip"

    def features_path(self, s: SlideFile, extractor: str) -> Path:
        return self.root / "features" / extractor / f"{s.stem}.npy"

    def record_path(self, s: SlideFile) -> Path:
        return self.root / "records" / f"{s.stem}.json"

    # ----- state
    def record(self, s: SlideFile) -> dict | None:
        try:
            return json.loads(self.record_path(s).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def has_patches(self, s: SlideFile) -> bool:
        """The record belongs to this exact file and its zip exists with the recorded size."""
        rec = self.record(s)
        if rec is None or rec.get("file_id") != s.file_id or rec.get("source_md5") != s.md5:
            return False
        z = self.zip_path(s)
        return z.exists() and z.stat().st_size == rec["zip"]["bytes"]

    def has_all_patches(self, s: SlideFile) -> bool:
        """Every tissue patch is in the zip: features can be computed from the library alone."""
        return self.has_patches(s) and self.record(s)["saved_patches"] == self.record(s)["patches"]

    def has_features(self, s: SlideFile, extractor: str) -> bool:
        rec = self.record(s)
        feat = (rec or {}).get("features", {}).get(extractor)
        f = self.features_path(s, extractor)
        return feat is not None and f.exists() and f.stat().st_size == feat["bytes"]

    def is_complete(self, s: SlideFile, extractor: str | None) -> bool:
        """extractor None: the patches are in the library; otherwise also that extractor's features."""
        return self.has_patches(s) and (extractor is None or self.has_features(s, extractor))

    def verify(self, s: SlideFile, extractor: str | None) -> list[str]:
        """Full check (SHA-256, patch count, coordinates); returns a list of problems (empty = fine)."""
        rec = self.record(s)
        if rec is None:
            return ["no record"]
        problems = []
        z = self.zip_path(s)
        if not z.exists() or sha256_of(z) != rec["zip"]["sha256"]:
            problems.append("zip missing or changed")
        else:
            with zipfile.ZipFile(z) as zf:
                names = zf.namelist()
            expected = [f"{x}_{y}.jpg" for x, y in rec.get("saved_coords", rec["coords"])]
            if names != expected:
                problems.append("zip entries differ from the recorded coordinates")
        if extractor is not None and extractor in rec.get("features", {}):
            f, feat = self.features_path(s, extractor), rec["features"][extractor]
            if not f.exists() or sha256_of(f) != feat["sha256"]:
                problems.append(f"{extractor} features missing or changed")
            elif np.load(f, mmap_mode="r").shape[0] != rec["patches"]:
                problems.append("feature rows differ from patch count")
        return problems

    def write_record(self, s: SlideFile, record: dict) -> None:
        path = self.record_path(s)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(path)

    # ----- reading
    def coords(self, s: SlideFile) -> np.ndarray:
        return np.asarray(self.record(s)["coords"], dtype=np.int64)

    def iter_patches(self, s: SlideFile):
        """Yield (x, y, PIL image) for every saved patch of a slide, in record order."""
        from PIL import Image

        with zipfile.ZipFile(self.zip_path(s)) as zf:
            for name in zf.namelist():
                x, y = name.removesuffix(".jpg").split("_")
                yield int(x), int(y), Image.open(io.BytesIO(zf.read(name))).convert("RGB")


def _feature_entry(path: Path, extractor) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256_of(path), "dim": extractor.config.input_dim,
            "dtype": "float16", "provenance": extractor.get_provenance(), "computed_from": "decoded library JPEG"}


def _run_extractor(extractor, tensors: list) -> np.ndarray:
    import torch

    use_amp = str(getattr(extractor, "_device", "cpu")).startswith("cuda")
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        return np.asarray(extractor.extract(torch.stack(tensors)), dtype=np.float16)


def build_slide(library: Library, slide: SlideFile, reader, extractor=None, *, source: str, source_path: str,
                max_saved: int | None = None, batch_size: int = 128, read_workers: int = 8,
                progress: Callable[[int, int], None] | None = None,
                checkpoint: Callable[[], None] | None = None) -> dict:
    """Cut one open slide into the library and, if an extractor is given, extract its features.

    extractor None  -> every tissue patch is saved (features come later from the library: ``add_features``).
    extractor given -> features from every tissue patch; JPEGs kept for ``max_saved`` of them (None = all).
    Atomic: on any error or stop the partial files are removed and the slide counts as not done."""
    from PIL import Image

    st = library.settings
    if extractor is None:
        max_saved = None
    started = datetime.now(timezone.utc)
    plan, cand, grid_cells = tissue_candidates(reader, patch_size=st.patch_size, target_mpp=st.target_mpp,
                                               min_tissue_fraction=st.min_tissue_fraction,
                                               background_threshold=st.background_threshold)
    save = np.ones(len(cand), dtype=bool)
    if max_saved is not None and len(cand) > max_saved:
        rng = np.random.default_rng(int(slide.file_id.replace("-", "")[:8], 16))
        save[:] = False
        save[rng.choice(len(cand), max_saved, replace=False)] = True

    def load(xy, keep_jpeg):
        sample = PatchSample(x=int(xy[0]), y=int(xy[1]), level=plan.level, read_size=plan.read_size,
                             footprint=plan.footprint, tissue_fraction=0.0)
        try:
            image = read_patch(reader, sample, st.patch_size)
        except Exception:
            return None
        frac = tissue_fraction(image, background_threshold=st.background_threshold)
        if frac < st.min_tissue_fraction:
            return None
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=st.jpeg_quality, subsampling=0)
        data = buf.getvalue()
        tensor = None
        if extractor is not None:  # features always from the JPEG version (what the library keeps)
            tensor = extractor.preprocess(Image.open(io.BytesIO(data)).convert("RGB"))
        return (data if keep_jpeg else None), tensor, frac

    zpath = library.zip_path(slide)
    zpath.parent.mkdir(parents=True, exist_ok=True)
    ztmp = zpath.with_name(zpath.name + ".part")
    fpath = ftmp = None
    if extractor is not None:
        fpath = library.features_path(slide, extractor.config.name)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        ftmp = fpath.with_name(fpath.stem + ".part.npy")
    feats, kept, fracs, saved = [], [], [], []
    starts = list(range(0, len(cand), batch_size))
    try:
        with zipfile.ZipFile(ztmp, "w", zipfile.ZIP_STORED) as zf, ThreadPoolExecutor(read_workers) as pool:
            pending = [pool.submit(load, cand[j], save[j]) for j in range(0, min(batch_size, len(cand)))]
            for n, start in enumerate(starts):
                if checkpoint:
                    checkpoint()
                chunk = cand[start:start + batch_size]
                loaded = [f.result() for f in pending]
                if n + 1 < len(starts):
                    nxt = starts[n + 1]
                    pending = [pool.submit(load, cand[j], save[j])
                               for j in range(nxt, min(nxt + batch_size, len(cand)))]
                ok = [i for i, item in enumerate(loaded) if item is not None]
                for i in ok:
                    if loaded[i][0] is not None:
                        zf.writestr(f"{int(chunk[i][0])}_{int(chunk[i][1])}.jpg", loaded[i][0])
                        saved.append([int(chunk[i][0]), int(chunk[i][1])])
                if ok:
                    if extractor is not None:
                        feats.append(_run_extractor(extractor, [loaded[i][1] for i in ok]))
                    kept.append(chunk[ok])
                    fracs += [round(float(loaded[i][2]), 4) for i in ok]
                if progress:
                    progress(min(start + batch_size, len(cand)), len(cand))
        coords = np.concatenate(kept) if kept else np.zeros((0, 2), np.int64)
        if len(coords) == 0:
            raise ValueError("no tissue patches found")
        features_rec = {}
        if extractor is not None:
            features = np.concatenate(feats)
            if not np.isfinite(features).all():
                raise ValueError("non-finite features")
            np.save(ftmp, features)
            features_rec[extractor.config.name] = _feature_entry(ftmp, extractor)
        record = {
            "file_id": slide.file_id, "file_name": slide.file_name, "patient_id": slide.patient_id,
            "site": slide.site, "sample_type": slide.sample_type, "slide_kind": slide.slide_kind,
            "source": source, "source_path": source_path, "source_md5": slide.md5, "source_bytes": slide.size,
            "slide_mpp": plan.slide_mpp, "read_level": plan.level, "read_size": plan.read_size,
            "footprint_level0": plan.footprint, "field_of_view_um": round(plan.field_of_view_um, 3),
            "grid_cells": grid_cells, "candidates": int(len(cand)), "patches": int(len(coords)),
            "coords": coords.tolist(), "tissue_fraction": fracs, "saved_patches": len(saved),
            "saved_coords": saved,
            "zip": {"bytes": ztmp.stat().st_size, "sha256": sha256_of(ztmp)},
            "features": features_rec,
            "settings": {**library.settings.as_dict(), "max_saved_patches": max_saved},
            "started_at": started.isoformat(), "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        ztmp.replace(zpath)
        if ftmp is not None:
            ftmp.replace(fpath)
        library.write_record(slide, record)   # the slide is in the library from this moment
        return record
    except BaseException:
        for p in (ztmp, ftmp):
            if p is not None:
                p.unlink(missing_ok=True)
        raise


def add_features(library: Library, slide: SlideFile, extractor, *, batch_size: int = 128, read_workers: int = 8,
                 progress: Callable[[int, int], None] | None = None,
                 checkpoint: Callable[[], None] | None = None) -> dict:
    """Compute features from the library's JPEGs (no slide needed). Needs every tissue patch in the zip; rows
    follow the record's coordinate order. ``extractor`` may be a list: each JPEG is then read and decoded once
    and fed to every extractor (one pass over the disk for several feature sets)."""
    from PIL import Image

    extractors = list(extractor) if isinstance(extractor, (list, tuple)) else [extractor]
    if not library.has_all_patches(slide):
        raise ValueError(f"{slide.stem}: not every patch is in the library; its features need the slide")
    rec = library.record(slide)
    names = [f"{x}_{y}.jpg" for x, y in rec["coords"]]
    paths, tmps = [], []
    for ex in extractors:
        fpath = library.features_path(slide, ex.config.name)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        paths.append(fpath)
        tmps.append(fpath.with_name(fpath.stem + ".part.npy"))
    feats: list[list] = [[] for _ in extractors]
    # fast path: every extractor's preprocessing is ToTensor + Normalize -> decode on the CPU threads, convert
    # and normalise on the GPU (same numbers, far less Python work per patch)
    import torch
    gpu = all(hasattr(ex, "gpu_mean_std") and str(getattr(ex, "_device", "")).startswith("cuda") for ex in extractors)
    if gpu:
        norms = [(torch.tensor(ex.gpu_mean_std[0], device="cuda").view(1, 3, 1, 1),
                  torch.tensor(ex.gpu_mean_std[1], device="cuda").view(1, 3, 1, 1)) for ex in extractors]
    try:
        # the whole zip is read in one sequential pass (an HDD is ~5x slower when threads read entries in parallel)
        blob = io.BytesIO(library.zip_path(slide).read_bytes())
        with zipfile.ZipFile(blob) as zf, ThreadPoolExecutor(read_workers) as pool:
            def load(name):
                image = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                if gpu:
                    if image.size != (library.settings.patch_size,) * 2:
                        raise ValueError(f"patch {name} is {image.size}")
                    return np.asarray(image)
                return [ex.preprocess(image) for ex in extractors]

            stain = [hasattr(ex, "stain_reference") for ex in extractors]
            if any(stain) and not gpu:
                raise ValueError("stain normalisation runs only on the GPU path (CUDA, ToTensor+Normalize extractors)")
            if gpu and any(stain):   # per-slide colour statistics from up to 256 random patches (extraction/stain.py)
                from pik3ca_wsi_mil.extraction import stain as st
                pick = np.random.default_rng(0).choice(len(names), min(256, len(names)), replace=False)
                sample = torch.from_numpy(np.stack(list(pool.map(load, [names[i] for i in pick])))).to("cuda")
                stats = st.slide_stats(sample.permute(0, 3, 1, 2).float().div_(255))
                ref = next(ex for ex, s in zip(extractors, stain) if s).stain_reference.to("cuda")
                rec.setdefault("stain_stats_lab", [round(float(v), 4) for v in stats])
                del sample
            for start in range(0, len(names), batch_size):
                if checkpoint:
                    checkpoint()
                batch = list(pool.map(load, names[start:start + batch_size]))
                if gpu:
                    x = torch.from_numpy(np.stack(batch)).to("cuda", non_blocking=True)
                    x = x.permute(0, 3, 1, 2).float().div_(255)
                    x_rh = st.normalise(x, stats, ref) if any(stain) else None
                    for k, ex in enumerate(extractors):
                        xin = x_rh if stain[k] else x
                        with torch.autocast("cuda", dtype=torch.float16):
                            feats[k].append(np.asarray(ex.extract((xin - norms[k][0]) / norms[k][1]), dtype=np.float16))
                else:
                    for k, ex in enumerate(extractors):
                        feats[k].append(_run_extractor(ex, [b[k] for b in batch]))
                if progress:
                    progress(min(start + batch_size, len(names)), len(names))
        for k, ex in enumerate(extractors):
            features = np.concatenate(feats[k])
            if not np.isfinite(features).all() or len(features) != rec["patches"]:
                raise ValueError(f"{ex.config.name}: feature extraction from the library failed")
            np.save(tmps[k], features)
            rec.setdefault("features", {})[ex.config.name] = _feature_entry(tmps[k], ex)
        for t, p in zip(tmps, paths):
            t.replace(p)
        library.write_record(slide, rec)
        return rec
    except BaseException:
        for t in tmps:
            t.unlink(missing_ok=True)
        raise
