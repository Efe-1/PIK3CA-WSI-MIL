"""Download feature-extractor weights into the project (_model_weights/<extractor>/<revision>/) with a SHA-256 manifest.

    python scripts/download_weights.py resnet50     # torchvision ResNet50 ImageNet (IMAGENET1K_V1), ~100 MB
    python scripts/download_weights.py hoptimus     # bioptimus/H-optimus-0 (gated, ~4.5 GB): needs a Hugging Face
                                                    # account that accepted the model's terms, and `hf auth login`

Afterwards extraction reads only these local files and re-checks every SHA-256 (src/pik3ca_wsi_mil/extraction/weights.py).
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.extraction.weights import MANIFEST, PROJECT_WEIGHTS, SPECS  # noqa: E402

RESNET_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("resnet50", "hoptimus"):
        sys.exit(__doc__)
    name = sys.argv[1]
    spec = SPECS[name]
    folder = PROJECT_WEIGHTS / name / spec.revision[:12]
    folder.mkdir(parents=True, exist_ok=True)
    if name == "resnet50":
        dest = folder / spec.files[0]
        if not dest.exists():
            print(f"downloading {RESNET_URL}", flush=True)
            urllib.request.urlretrieve(RESNET_URL, dest.with_suffix(".part"))
            dest.with_suffix(".part").replace(dest)
        if not sha256(dest).startswith(spec.revision):   # torchvision names its files after the hash prefix
            dest.unlink()
            sys.exit("ResNet50 download does not match its published hash; deleted, try again")
    else:
        from huggingface_hub import hf_hub_download
        for f in spec.files:
            print(f"downloading {spec.repo}@{spec.revision[:12]}/{f}", flush=True)
            hf_hub_download(spec.repo, f, revision=spec.revision, local_dir=folder)
    manifest = {"extractor": name, "repo": spec.repo, "revision": spec.revision,
                "downloaded_at": datetime.now(timezone.utc).isoformat(), "licence": spec.licence,
                "files": {f: {"bytes": (folder / f).stat().st_size, "sha256": sha256(folder / f)} for f in spec.files}}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"OK -> {folder}")


if __name__ == "__main__":
    main()
