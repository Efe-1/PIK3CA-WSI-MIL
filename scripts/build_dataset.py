"""Build the patch library and features for all TCGA-BRCA diagnostic slides.

For every slide of the GDC catalogue (primary tumour, diagnostic): take it from a local folder if it is
already on this computer (never deleted), otherwise download it from GDC (MD5-verified, resumable);
cut every tissue patch into the library (JPEG, 20x) and extract Phikon features; delete the downloaded slide.
The next slide is downloaded while the current one is processed.

    python scripts/build_dataset.py --library E:/PIK3CA-library        # first time: remembers the folder
    python scripts/build_dataset.py                                    # continue where it stopped
    python scripts/build_dataset.py --only-local                       # only slides already on this computer
    python scripts/build_dataset.py --limit 2                          # trial
    python scripts/build_dataset.py --verify                           # check every finished slide (SHA-256)
    python scripts/build_dataset.py --refresh-catalogue                # ask GDC again for the slide list

Safe to stop at any time (Stop button, closing the black window, power cut): finished slides are kept,
the unfinished one is redone, a partial download is resumed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.alerts import alert  # noqa: E402
from pik3ca_wsi_mil.extraction.errors import MissingResolutionError  # noqa: E402
from pik3ca_wsi_mil.library import Library, LibrarySettings  # noqa: E402
from pik3ca_wsi_mil.progress import Progress, StopRequested  # noqa: E402
from pik3ca_wsi_mil.tcga import (SlideFile, download, load_catalogue, md5_of, query_gdc_slides,  # noqa: E402
                                 save_catalogue)

LIBRARY_PATH_FILE = ROOT / "data" / "library_path.txt"
LOG = ROOT / "logs" / "build_dataset.log"
FAILED_FILE = ROOT / "logs" / "failed_slides.json"   # slides that failed in the last round (retried next run)
# Slides that can never be cut by the patch plan (no MPP in the file): file name -> reason. Not retried;
# scripts/build_labels.py drops them, so a patient left without slides is excluded from the cohort.
UNUSABLE_FILE = ROOT / "data" / "tcga_brca" / "unusable_slides.json"


def load_unusable() -> dict[str, str]:
    try:
        return json.loads(UNUSABLE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
GB = 1e9
# exit codes (read by scripts/supervise_build.py)
EXIT_STOPPED = 2       # the user pressed Stop
EXIT_INCOMPLETE = 3    # the round finished but some slides failed: run again later


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def resolve_library(arg: str | None, cfg: dict) -> Path:
    if arg:
        path = Path(arg)
    elif cfg.get("library"):
        path = Path(cfg["library"])
    elif LIBRARY_PATH_FILE.exists() and LIBRARY_PATH_FILE.read_text(encoding="utf-8").strip():
        path = Path(LIBRARY_PATH_FILE.read_text(encoding="utf-8").strip())
    else:
        sys.exit("No library folder: run once with --library <folder on the external disk>.")
    if not path.drive or not Path(path.drive + "\\").exists():
        sys.exit(f"Library drive not found: {path} (is the external disk connected?)")
    LIBRARY_PATH_FILE.parent.mkdir(exist_ok=True)
    LIBRARY_PATH_FILE.write_text(str(path), encoding="utf-8")
    return path


def index_local(dirs: list[str]) -> dict[str, Path]:
    """file name -> path of every .svs under the local folders (a name found twice is an error)."""
    found: dict[str, Path] = {}
    for d in dirs:
        if not Path(d).exists():
            continue
        for p in Path(d).rglob("*.svs"):
            if p.name in found and found[p.name] != p:
                raise RuntimeError(f"the same slide name is in two places: {found[p.name]} and {p}")
            found[p.name] = p
    return found


def delete_local(path: Path, cfg: dict, library: Library, slide: SlideFile, extractor_name: str | None) -> None:
    """Delete a local slide that is safely in the library. Guards: inside a configured local folder,
    record complete, and the file's MD5 was checked equal to GDC's (so it can be downloaded again)."""
    roots = [Path(d).resolve() for d in cfg.get("local_slide_dirs") or []]
    resolved = path.resolve()
    if not any(r in resolved.parents for r in roots):
        log(f"NOT deleted (outside the local folders): {path}")
        return
    if not library.is_complete(slide, extractor_name) or library.record(slide).get("source_md5") != slide.md5:
        log(f"NOT deleted (library entry incomplete): {path}")
        return
    path.unlink()
    log(f"deleted local slide {path} (in the library; re-downloadable from GDC, file id {slide.file_id})")


class _Job:
    """One slide being downloaded in its own thread."""

    def __init__(self, slide: SlideFile) -> None:
        self.slide, self.result, self.error, self.done, self.total = slide, None, None, 0, slide.size
        self.thread: threading.Thread | None = None


class Prefetcher:
    """Downloads the coming remote slides in background threads, ``workers`` at a time, in list order.

    GDC limits the speed of one connection, so several downloads at once fill the internet line better.
    Each slide has its own ``.part`` file, so a stop/restart resumes every partial download."""

    def __init__(self, folder: Path, keep_free: float, stop: threading.Event, progress: Progress,
                 remote: list[SlideFile], workers: int = 1) -> None:
        self.folder, self.keep_free, self.stop, self.progress = folder, keep_free, stop, progress
        self.remote, self.workers = remote, max(1, int(workers))
        self.jobs: dict[str, _Job] = {}     # file_id -> job (started, not yet handed to the main loop)
        self.next = 0                       # index in ``remote`` of the next slide to start
        self.lock = threading.Lock()

    def fill(self) -> None:
        """Start downloads until ``workers`` are in flight (finished, not yet used ones count too)."""
        while self.next < len(self.remote) and len(self.jobs) < self.workers:
            slide = self.remote[self.next]
            self.next += 1
            job = _Job(slide)
            job.thread = threading.Thread(target=self._run, args=(job,), daemon=True)
            self.jobs[slide.file_id] = job
            job.thread.start()

    def _run(self, job: _Job) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            while True:   # the disk must hold this slide plus the reserve (other downloads included)
                with self.lock:
                    reserved = sum(j.total - j.done for j in self.jobs.values() if j is not job)
                    if shutil.disk_usage(self.folder).free >= job.total + reserved + self.keep_free:
                        break
                if self.stop.is_set():
                    return
                time.sleep(30)

            def on_progress(done: int, total: int) -> None:
                job.done, job.total = done, total

            job.result = download(job.slide, self.folder, progress=on_progress, should_stop=self._gate, log=log)
        except BaseException as exc:  # reported by the main thread
            job.error = exc

    def _gate(self) -> bool:
        """Called between downloaded blocks: waits while the job is paused; True = stop now."""
        while self.progress.command() == "pause" and not self.stop.is_set():
            time.sleep(1.0)
        return self.stop.is_set() or self.progress.command() == "stop"

    def wait(self, slide: SlideFile, progress: Progress) -> Path | None:
        """Path of the downloaded slide (None = stopped). Starts the next downloads at once."""
        self.fill()
        job = self.jobs.get(slide.file_id)
        if job is None:               # e.g. a slide moved to the remote list after an MD5 mismatch
            if slide in self.remote[self.next:]:
                self.remote.remove(slide)
            self.remote.insert(self.next, slide)
            self.fill()
            job = self.jobs[slide.file_id]
        while job.thread.is_alive():
            progress.checkpoint()
            progress.write(current=f"{slide.stem[:23]} indiriliyor", current_done=job.done // 1_000_000,
                           current_total=job.total // 1_000_000, info=self.describe())
            job.thread.join(1.0)
        del self.jobs[slide.file_id]
        self.fill()
        if job.error:
            raise job.error
        return job.result

    def describe(self) -> str:
        busy = [j for j in self.jobs.values() if j.thread.is_alive() and j.total]
        if not busy:
            return ""
        return "İndiriliyor: " + ", ".join(f"{j.slide.patient_id[5:]} %{100 * j.done / j.total:.0f}" for j in busy)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "dataset_tcga_brca.yaml"))
    ap.add_argument("--library", default=None, help="library folder (remembered after the first time)")
    ap.add_argument("--limit", type=int, default=None, help="process at most N new slides (trial)")
    ap.add_argument("--only-local", action="store_true", help="skip slides that would have to be downloaded")
    ap.add_argument("--verify", action="store_true", help="check every finished slide and exit")
    ap.add_argument("--refresh-catalogue", action="store_true", help="query GDC again for the slide list")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    LOG.parent.mkdir(exist_ok=True)
    library = Library(resolve_library(args.library, cfg), LibrarySettings(**cfg["patch"]))
    extractor_name = cfg.get("extractor")   # None = patches only

    catalogue_path = ROOT / cfg["catalogue"]
    if args.refresh_catalogue or not catalogue_path.exists():
        log(f"asking GDC for the {cfg['project']} slide list…")
        save_catalogue(query_gdc_slides(cfg["project"]), catalogue_path, cfg["project"])
    catalogue = load_catalogue(catalogue_path)
    shutil.copyfile(catalogue_path, library.root / "catalogue.csv")
    slides = [s for s in catalogue if s.sample_type in cfg["sample_types"] and s.slide_kind in cfg["slide_kinds"]]
    log(f"catalogue: {len(catalogue)} slides; selected (sample type {cfg['sample_types']}, "
        f"{cfg['slide_kinds']}): {len(slides)} slides of {len({s.patient_id for s in slides})} patients")

    if args.verify:
        bad = 0
        for i, s in enumerate(slides, 1):
            if library.record(s) is None:
                continue
            problems = library.verify(s, extractor_name)
            if problems:
                bad += 1
                log(f"PROBLEM {s.stem}: {'; '.join(problems)}")
            if i % 50 == 0:
                print(f"  {i}/{len(slides)} checked", flush=True)
        log(f"verify finished: {bad} slide(s) with problems")
        return

    local = index_local(cfg.get("local_slide_dirs") or [])
    unusable = load_unusable()
    if unusable:
        log(f"{len(unusable)} slide(s) marked unusable are skipped (see {UNUSABLE_FILE.name})")
    slides = [s for s in slides if s.file_name not in unusable]
    todo = [s for s in slides if not library.is_complete(s, extractor_name)]
    if args.only_local:
        todo = [s for s in todo if s.file_name in local]
    todo.sort(key=lambda s: (s.file_name not in local, s.file_name))   # local slides first
    if args.limit:
        todo = todo[: args.limit]
    done_before = len(slides) - len([s for s in slides if not library.is_complete(s, extractor_name)])
    n_remote = sum(s.file_name not in local for s in todo)
    log(f"library {library.root}: {done_before} done, {len(todo)} to do "
        f"({len(todo) - n_remote} local, {n_remote} to download, {sum(s.size for s in todo if s.file_name not in local) / GB:.0f} GB)")
    if not todo:
        log("nothing to do")
        return

    progress = Progress("dataset", f"Veri seti · {cfg['project']} · {extractor_name or 'sadece patch'}", len(todo), "slayt", "patch",
                        open_window=not args.no_window, controllable=True)
    progress.write(force=True, current="model yükleniyor…")
    stop = threading.Event()
    try:
        complete = run(cfg, library, todo, local, extractor_name, progress, stop)
    except StopRequested:
        stop.set()
        progress.stopped()
        log("stopped by the user; run again to continue")
        sys.exit(EXIT_STOPPED)
    except BaseException as exc:
        stop.set()
        progress.failed(exc)
        log(f"ERROR: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        raise
    stop.set()
    if not complete:
        sys.exit(EXIT_INCOMPLETE)


def run(cfg, library, todo, local, extractor_name, progress, stop) -> bool:
    """One round over ``todo``. A slide that fails (download or processing) is logged and skipped; the round
    goes on. Returns True when every slide is done, False when some failed (listed in logs/failed_slides.json;
    the next run retries them)."""
    import torch

    from pik3ca_wsi_mil.extraction.phikon import PhikonExtractor
    from pik3ca_wsi_mil.extraction.slide_reader import OpenSlideReader
    from pik3ca_wsi_mil.library import build_slide

    extractor = None
    if extractor_name is not None:
        if extractor_name != "phikon":
            raise ValueError(f"extractor {extractor_name!r} is not set up for dataset building yet")
        extractor = PhikonExtractor()
        extractor.load("cuda" if torch.cuda.is_available() else "cpu")
    download_dir = (ROOT / cfg["download_dir"]) if not Path(cfg["download_dir"]).is_absolute() \
        else Path(cfg["download_dir"])
    keep_free = float(cfg.get("keep_free_gb", 20)) * GB
    remote = [s for s in todo if s.file_name not in local]
    prefetch = Prefetcher(download_dir, keep_free, stop, progress, remote, cfg.get("download_workers", 1))
    log(f"parallel downloads: {prefetch.workers}")
    prefetch.fill()

    failures: dict[str, str] = {}
    work_patches, work_seconds, sizes = 0, 0.0, []

    def fail(i: int, slide: SlideFile, stage: str, exc: BaseException) -> None:
        failures[slide.file_name] = f"{stage}: {type(exc).__name__}: {exc}"
        log(f"FAILED {slide.stem[:23]} ({stage}): {type(exc).__name__}: {exc}; continuing with the others")
        progress.write(force=True, items_done=i + 1, info=f"{len(failures)} slayt başarısız (sonra tekrar denenecek)")

    for i, slide in enumerate(todo):
        progress.checkpoint()
        if shutil.disk_usage(library.root).free < 3 * GB:   # one slide needs < 1 GB in the library
            raise RuntimeError(f"library disk almost full ({library.root}); free some space and run again")
        is_local = slide.file_name in local
        if is_local:
            path = local[slide.file_name]
            progress.write(force=True, current=f"{slide.stem[:23]} kontrol ediliyor (MD5)", current_done=0,
                           current_total=0)

            def on_md5(done: int, total: int) -> None:
                progress.checkpoint()
                progress.write(current_done=done // 1_000_000, current_total=total // 1_000_000)

            if md5_of(path, progress=on_md5) != slide.md5:
                log(f"SKIP {slide.file_name}: local file differs from GDC (MD5); it will be downloaded instead")
                local.pop(slide.file_name)
                todo.append(slide)
                remote.append(slide)
                progress.write(force=True, items_total=len(todo))
                continue
        else:
            try:
                path = prefetch.wait(slide, progress)
            except StopRequested:
                raise
            except Exception as exc:
                fail(i, slide, "download", exc)
                continue
            if path is None:
                raise StopRequested

        start = time.time()
        paused_before = progress.paused_seconds

        def on_patches(done: int, total: int) -> None:
            busy = time.time() - start - (progress.paused_seconds - paused_before)
            processed = work_patches + done
            rate = processed / (work_seconds + busy) if work_seconds + busy > 5 else None
            eta = None
            if rate:
                avg = sum(sizes) / len(sizes) if sizes else total
                eta = ((total - done) + (len(todo) - i - 1) * avg) / rate
            progress.write(current=f"{slide.stem[:23]}  ({'yerel' if is_local else 'indirildi'})",
                           current_done=done, current_total=total, rate=rate, eta_seconds=eta,
                           info=prefetch.describe())

        progress.write(force=True, current=f"{slide.stem[:23]} açılıyor", current_done=0, current_total=0)
        try:
            with OpenSlideReader(path) as reader:
                rec = build_slide(library, slide, reader, extractor, source="local" if is_local else "gdc",
                                  source_path=str(path), max_saved=cfg["patch"].get("max_saved_patches"),
                                  progress=on_patches, checkpoint=progress.checkpoint)
        except StopRequested:
            raise
        except MissingResolutionError as exc:   # permanent: never retried, the patient leaves the cohort
            unusable = load_unusable()
            unusable[slide.file_name] = f"{type(exc).__name__}: {exc}"
            UNUSABLE_FILE.write_text(json.dumps(unusable, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"UNUSABLE {slide.stem[:23]}: {exc}; recorded in {UNUSABLE_FILE.name}, not retried")
            alert("build", f"{slide.file_name} is unusable (no MPP); its patient will be excluded "
                           f"(run scripts/build_labels.py)")
            progress.write(force=True, items_done=i + 1)
            if not is_local:
                path.unlink(missing_ok=True)
            continue
        except Exception as exc:   # e.g. a damaged file: drop it so the next round downloads it anew
            fail(i, slide, "processing", exc)
            if not is_local:
                path.unlink(missing_ok=True)
            continue
        seconds = time.time() - start - (progress.paused_seconds - paused_before)
        work_patches += rec["candidates"]
        work_seconds += seconds
        sizes.append(rec["candidates"])
        if not is_local:
            path.unlink(missing_ok=True)   # the downloaded slide is no longer needed
        elif cfg.get("delete_local_after") and slide.patient_id not in set(cfg.get("keep_local_patients") or []):
            delete_local(path, cfg, library, slide, extractor_name)
        progress.write(force=True, items_done=i + 1)
        log(f"[{i + 1}/{len(todo)}] {slide.stem[:23]} {'local' if is_local else 'gdc'}: {rec['patches']} patches, "
            f"{rec['zip']['bytes'] / 1e6:.0f} MB, {seconds:.0f} s")

    FAILED_FILE.write_text(json.dumps(failures, indent=1), encoding="utf-8")
    if failures:
        log(f"round finished with {len(failures)} failed slide(s) (see {FAILED_FILE.name}); run again to retry")
        progress.write(force=True, eta_seconds=None, current=f"tur bitti: {len(failures)} slayt başarısız")
        return False
    progress.done()
    log("all done")
    return True


if __name__ == "__main__":
    main()
