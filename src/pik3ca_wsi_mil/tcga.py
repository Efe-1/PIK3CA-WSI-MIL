"""TCGA identifiers and the GDC (Genomic Data Commons) slide catalogue and downloads.

Naming is strict: every slide is identified by its GDC ``file_id`` (a UUID) and its official file name,
e.g. ``TCGA-A1-A0SP-01Z-00-DX1.20D689C6-EFA5-4694-BE76-24475A89ACC0.svs``. The file name is parsed with one
exact pattern; a name that does not match, or whose patient differs from the case GDC lists for the file,
is an error, never a guess.

    patient (case)  TCGA-A1-A0SP              TCGA-<site 2>-<participant 4>
    sample          TCGA-A1-A0SP-01           01 = primary solid tumour, 06 = metastatic, 11 = normal...
    slide           TCGA-A1-A0SP-01Z-00-DX1   DX = diagnostic (FFPE) slide; TS/BS = frozen sections
    file stem       slide barcode + '.' + slide UUID (unique; used for every file we write)
"""

from __future__ import annotations

import csv
import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_DATA = "https://api.gdc.cancer.gov/data/"

PATIENT_RE = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$")
SAMPLE_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\d{2})$")
SLIDE_FILE_RE = re.compile(
    r"^(?P<patient>TCGA-(?P<site>[A-Z0-9]{2})-[A-Z0-9]{4})-(?P<sample_type>\d{2})(?P<vial>[A-Z])-(?P<portion>\d{2})-"
    r"(?P<slide>(?P<slide_kind>DX|TS|BS|MS)[0-9A-Z]+)\.(?P<uuid>[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-"
    r"[0-9A-Fa-f]{12})\.svs$")


class TcgaNameError(ValueError):
    """A TCGA identifier does not have the expected form."""


@dataclass(frozen=True)
class SlideFile:
    file_id: str          # GDC UUID of the file (download key)
    file_name: str        # official name, ends with .svs
    md5: str
    size: int
    patient_id: str
    site: str             # tissue source site code (hospital)
    sample_type: str      # "01" primary tumour ...
    slide_kind: str       # DX diagnostic ...

    @property
    def stem(self) -> str:
        return self.file_name.removesuffix(".svs")


def parse_slide_name(file_name: str) -> dict:
    m = SLIDE_FILE_RE.match(file_name)
    if not m:
        raise TcgaNameError(f"not a TCGA slide file name: {file_name!r}")
    return m.groupdict()


def patient_of_sample(sample_id: str) -> tuple[str, str]:
    """('TCGA-A1-A0SP', '01') from 'TCGA-A1-A0SP-01'."""
    m = SAMPLE_RE.match(sample_id)
    if not m:
        raise TcgaNameError(f"not a TCGA sample id: {sample_id!r}")
    return m.group(1), m.group(2)


# ---------------------------------------------------------------- catalogue

def query_gdc_slides(project: str = "TCGA-BRCA", timeout: float = 120) -> list[SlideFile]:
    """All open diagnostic slide images (SVS) of a GDC project, validated and sorted by file name."""
    filters = {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
        {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}},
        {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
    ]}
    body = json.dumps({"filters": filters, "size": 100000, "format": "JSON",
                       "fields": "file_id,file_name,md5sum,file_size,access,state,cases.submitter_id"}).encode()
    req = urllib.request.Request(GDC_FILES, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)["data"]
    hits = data["hits"]
    if len(hits) != data["pagination"]["total"]:
        raise RuntimeError(f"GDC returned {len(hits)} of {data['pagination']['total']} files")
    slides, ids, names = [], set(), set()
    for h in hits:
        info = parse_slide_name(h["file_name"])
        cases = [c["submitter_id"] for c in h.get("cases", [])]
        if cases != [info["patient"]]:
            raise TcgaNameError(f"{h['file_name']}: GDC case {cases} differs from the patient in the file name")
        if h["file_id"] in ids or h["file_name"] in names:
            raise TcgaNameError(f"duplicate file in the GDC answer: {h['file_name']}")
        ids.add(h["file_id"])
        names.add(h["file_name"])
        if h.get("access") != "open":
            continue
        slides.append(SlideFile(h["file_id"], h["file_name"], h["md5sum"], int(h["file_size"]), info["patient"],
                                info["site"], info["sample_type"], info["slide_kind"]))
    if len({s.stem.lower() for s in slides}) != len(slides):  # Windows file names ignore case
        raise TcgaNameError("two slide names differ only in upper/lower case")
    return sorted(slides, key=lambda s: s.file_name)


CATALOGUE_FIELDS = ["file_id", "file_name", "md5", "size", "patient_id", "site", "sample_type", "slide_kind"]


def save_catalogue(slides: list[SlideFile], path: Path, project: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CATALOGUE_FIELDS)
        w.writeheader()
        for s in slides:
            w.writerow(asdict(s))
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps({
        "project": project, "source": GDC_FILES, "queried_at": datetime.now(timezone.utc).isoformat(),
        "slides": len(slides), "patients": len({s.patient_id for s in slides}),
        "total_bytes": sum(s.size for s in slides)}, indent=2), encoding="utf-8")


def load_catalogue(path: Path) -> list[SlideFile]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    slides = [SlideFile(r["file_id"], r["file_name"], r["md5"], int(r["size"]), r["patient_id"], r["site"],
                        r["sample_type"], r["slide_kind"]) for r in rows]
    for s in slides:  # re-validate: the file may have been edited by hand
        info = parse_slide_name(s.file_name)
        if (info["patient"], info["site"], info["sample_type"]) != (s.patient_id, s.site, s.sample_type):
            raise TcgaNameError(f"catalogue row does not match its file name: {s.file_name}")
    if len({s.file_id for s in slides}) != len(slides) or len({s.file_name for s in slides}) != len(slides):
        raise TcgaNameError(f"duplicate rows in {path}")
    return slides


# ---------------------------------------------------------------- files

def md5_of(path: Path, progress: Callable[[int, int], None] | None = None) -> str:
    h, done, total = hashlib.md5(), 0, path.stat().st_size
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class PermanentDownloadError(RuntimeError):
    """GDC refuses the file (e.g. 403/404): retrying soon will not help."""


def download(slide: SlideFile, folder: Path, *, progress: Callable[[int, int], None] | None = None,
             should_stop: Callable[[], bool] | None = None, give_up_after: float = 3 * 3600,
             md5_attempts: int = 3, log: Callable[[str], None] | None = None) -> Path | None:
    """Download one slide into ``folder`` and verify its MD5. Resumes a partial ``.part`` file.

    Network errors (dropped connections, timeouts, 5xx) are retried with a growing pause (up to 10 min);
    the counter restarts whenever bytes arrive, so only ``give_up_after`` seconds WITHOUT any progress make it
    fail. An MD5 mismatch deletes the file and downloads it again (``md5_attempts`` times in all).

    Returns the final path ``folder/<file_name>``, or None when ``should_stop`` asked to stop (the partial
    file is kept). Raises RuntimeError when it gives up, PermanentDownloadError for 4xx answers.
    """
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / slide.file_name
    if final.exists() and final.stat().st_size == slide.size:
        return final
    part = folder / (slide.file_name + ".part")
    for md5_try in range(1, md5_attempts + 1):
        attempt, last_progress = 0, time.time()
        while True:
            have = part.stat().st_size if part.exists() else 0
            if have > slide.size:
                part.unlink()
                have = 0
            if have == slide.size:
                break
            req = urllib.request.Request(GDC_DATA + slide.file_id,
                                         headers={"Range": f"bytes={have}-"} if have else {})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    if have and resp.status != 206:  # server ignored the range: start over
                        have = 0
                    with open(part, "ab" if have else "wb") as f:
                        while True:
                            if should_stop and should_stop():
                                return None  # partial file is kept and resumed next time
                            block = resp.read(1 << 20)
                            if not block:
                                break
                            f.write(block)
                            have += len(block)
                            attempt, last_progress = 0, time.time()
                            if progress:
                                progress(have, slide.size)
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code not in (408, 416, 429):
                    raise PermanentDownloadError(f"GDC answered {exc.code} for {slide.file_name}") from exc
                attempt += 1
                err = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError,
                    http.client.HTTPException) as exc:
                attempt += 1
                err = exc
            else:
                continue
            if time.time() - last_progress > give_up_after:
                raise RuntimeError(f"download of {slide.file_name}: no progress for "
                                   f"{give_up_after / 3600:.1f} h ({attempt} tries): {err}") from err
            pause = min(600, 5 * 2 ** min(attempt, 7))
            if log and (attempt in (3, 6) or attempt % 10 == 0):
                log(f"download of {slide.stem[:23]}: try {attempt} failed ({type(err).__name__}: {err}); "
                    f"retrying in {pause} s")
            waited = 0
            while waited < pause:          # stay stoppable while waiting
                if should_stop and should_stop():
                    return None
                time.sleep(5)
                waited += 5
        if md5_of(part) == slide.md5:
            part.replace(final)
            return final
        part.unlink()
        if log:
            log(f"MD5 mismatch for {slide.stem[:23]} (try {md5_try}/{md5_attempts}); downloading it again")
    raise RuntimeError(f"MD5 mismatch for {slide.file_name} {md5_attempts} times")
