"""Compute Phikon features for every slide of the patch library from its JPEGs (no slide file needed).

Features go to <library>/features/phikon/<stem>.npy ([patches, 768] float16, rows in the order of the
record's coordinates) and the slide's record gets their SHA-256. Slides that already have them are skipped.

    python scripts/add_features.py                 # every library slide without features, then exit
    python scripts/add_features.py --watch         # keep going while 1_Build_Dataset adds slides; exit when
                                                   # the dataset build has finished and nothing is left

Safe to stop at any time: a half-done slide is redone next time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.alerts import alert  # noqa: E402
from pik3ca_wsi_mil.library import Library, add_features  # noqa: E402
from pik3ca_wsi_mil.progress import Progress, StopRequested  # noqa: E402
from pik3ca_wsi_mil.tcga import load_catalogue  # noqa: E402

LOG = ROOT / "logs" / "add_features.log"


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def build_finished() -> bool:
    """True when the last dataset build run reported 'finished' (all slides done)."""
    try:
        return bool(json.loads((ROOT / "logs" / "progress_dataset.json").read_text(encoding="utf-8"))["finished"])
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", default="phikon",
                    help="phikon | resnet50 | hoptimus, or several separated by commas (each patch is read once)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--read-workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many slides (speed test)")
    ap.add_argument("--watch", action="store_true", help="wait for new library slides until the build finishes")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()
    names = [n.strip() for n in args.extractor.split(",") if n.strip()]
    LOG.parent.mkdir(exist_ok=True)

    import torch
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractors = {}
    loaded = {}
    for n in names:   # "<extractor>_rh" = the same model on Reinhard stain-normalised patches (extraction/stain.py)
        base = n.removesuffix("_rh")
        if base == "phikon":
            from pik3ca_wsi_mil.extraction.phikon import PhikonExtractor as cls
        elif base == "resnet50":
            from pik3ca_wsi_mil.extraction.resnet import ResNet50TruncExtractor as cls
        elif base == "hoptimus":
            from pik3ca_wsi_mil.extraction.hoptimus import HOptimusExtractor as cls
        else:
            sys.exit(f"unknown extractor {n}")
        if base not in loaded:   # phikon and phikon_rh share one loaded model
            loaded[base] = cls()
            loaded[base].load(device)
        extractors[n] = loaded[base]
        if n.endswith("_rh"):
            from pik3ca_wsi_mil.extraction.stain import StainNormalised, load_reference
            ref_file = ROOT / "data" / "tcga_brca" / "stain_reference.json"
            extractors[n] = StainNormalised(loaded[base], load_reference(ref_file), str(ref_file.relative_to(ROOT)))
        log(f"loaded {n} on {device}")

    lib_root = Path((ROOT / "data" / "library_path.txt").read_text(encoding="utf-8").strip())
    library = Library(lib_root)
    catalogue = load_catalogue(lib_root / "catalogue.csv")

    def todo(s):
        return [n for n in names if not library.has_features(s, n)]

    # one progress file per extractor set, so two extractions can run side by side
    progress = Progress("features" if names == ["phikon"] else "features_" + "_".join(names), f"Özellik çıkarma · {args.extractor}", len(catalogue), "slayt", "patch",
                        open_window=not args.no_window, controllable=True)
    n_done = 0
    failures: dict[str, int] = {}
    try:
        while True:
            ready = [s for s in catalogue if library.has_all_patches(s) and todo(s)
                     and failures.get(s.file_name, 0) < 3]
            if args.limit is not None:
                ready = ready[:max(args.limit - n_done, 0)]
            have = sum(not todo(s) for s in catalogue)
            progress.write(force=True, items_done=have, items_total=len(catalogue),
                           current="bekleniyor (yeni slayt yok)" if not ready else "")
            if not ready:
                if not args.watch or build_finished():
                    break
                for _ in range(120):          # check again in ~2 minutes
                    progress.checkpoint()
                    time.sleep(1)
                continue
            for s in ready:
                progress.checkpoint()
                start = time.time()

                def on_patches(done: int, total: int, s=s, start=start) -> None:
                    rate = done / max(time.time() - start, 1e-6)
                    progress.write(current=s.stem[:23], current_done=done, current_total=total, rate=rate)

                try:
                    rec = add_features(library, s, [extractors[n] for n in todo(s)], batch_size=args.batch_size,
                                       read_workers=args.read_workers, progress=on_patches,
                                       checkpoint=progress.checkpoint)
                except StopRequested:
                    raise
                except Exception as exc:   # e.g. a damaged zip: skip it, try again later (3 times in all)
                    failures[s.file_name] = failures.get(s.file_name, 0) + 1
                    log(f"FAILED {s.stem[:23]} (try {failures[s.file_name]}/3): {type(exc).__name__}: {exc}")
                    if failures[s.file_name] == 3:
                        alert("features", f"features of {s.file_name} failed 3 times: {type(exc).__name__}: {exc}")
                    continue
                n_done += 1
                have += 1
                progress.write(force=True, items_done=have)
                secs = time.time() - start
                log(f"{s.stem[:23]}: {rec['patches']} patches, {secs:.0f} s ({rec['patches'] / max(secs, 1e-6):.0f} patches/s)")
        progress.done()
        have = sum(not todo(s) for s in catalogue)
        log(f"finished: {n_done} new, {have} of {len(catalogue)} slides have {args.extractor} features")
    except StopRequested:
        progress.stopped()
        log("stopped by the user; run again to continue")
    except BaseException as exc:
        progress.failed(exc)
        log(f"ERROR: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
