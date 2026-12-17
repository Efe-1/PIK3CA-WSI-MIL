"""Attention heatmap: where on the slide the model "looks" when it decides MUT / WT.

    python scripts/attention_heatmap.py --patient TCGA-A2-A0CV          # latest run
    python scripts/attention_heatmap.py --partition test --n 6          # 6 patients of the test set
    python scripts/attention_heatmap.py --run runs\\<run> --patient ...

For each patient: slide thumbnail | attention map (each patch coloured by its attention weight, averaged
over all models of the run) | the 8 patches with the highest attention. Saved as PNG in runs/<run>/heatmaps/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openslide  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.data import load_labels, load_split, resolve_data  # noqa: E402
from pik3ca_wsi_mil.ensemble import RunEnsemble, latest_run  # noqa: E402


def heatmap(ens: RunEnsemble, pid: str, info: dict, out_dir: Path, folder: Path) -> Path:
    stem = info["slides"][0].removesuffix(".svs")
    feats = np.load(folder / f"{stem}.npy")
    meta_path = folder / f"{stem}.json"
    if not meta_path.exists():  # patch library: coordinates are in the slide's record
        meta_path = folder.parent.parent / "records" / f"{stem}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not Path(meta["source_path"]).exists():
        raise FileNotFoundError(f"{stem}: the slide file is not on this computer ({meta['source_path']})")
    coords = np.array(meta.get("coords") or meta["patch_coords"])
    foot = meta["footprint_level0"]
    prob, att, _ = ens.predict(feats)

    slide = openslide.OpenSlide(meta["source_path"])
    W, H = slide.dimensions
    thumb = slide.get_thumbnail((1600, 1600))
    s = thumb.size[0] / W
    rank = att.argsort().argsort() / max(len(att) - 1, 1)   # 0 = lowest, 1 = highest attention

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 8, height_ratios=[3.2, 1])
    ax0, ax1 = fig.add_subplot(gs[0, :4]), fig.add_subplot(gs[0, 4:])
    ax0.imshow(thumb); ax0.set_title("slide"); ax0.axis("off")
    ax1.imshow(thumb, alpha=0.35)
    sc = ax1.scatter((coords[:, 0] + foot / 2) * s, (coords[:, 1] + foot / 2) * s, c=rank, cmap="jet",
                     s=max(1.0, (foot * s) ** 2 / 2), marker="s", linewidths=0)
    ax1.set_xlim(0, thumb.size[0]); ax1.set_ylim(thumb.size[1], 0); ax1.axis("off")
    ax1.set_title("attention (red = the model looks here most)")
    fig.colorbar(sc, ax=ax1, fraction=0.03, label="attention rank")
    pred = "MUT" if prob >= ens.threshold else "WT"
    fig.suptitle(f"{pid} · true {info['label']} · predicted {pred} (p = {prob:.2f}, threshold {ens.threshold:.2f})",
                 fontsize=13)
    read = meta.get("read_size", foot)
    for k, idx in enumerate(np.argsort(att)[::-1][:8]):
        ax = fig.add_subplot(gs[1, k])
        x, y = coords[idx]
        img = slide.read_region((int(x), int(y)), meta.get("read_level", meta.get("patch_level", 0)),
                                (read, read)).convert("RGB").resize((224, 224))
        ax.imshow(img); ax.axis("off"); ax.set_title(f"top {k + 1}", fontsize=8)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{pid}_{info['label']}_p{prob:.2f}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--patient", action="append", help="patient id (can be repeated)")
    ap.add_argument("--partition", default="test")
    ap.add_argument("--n", type=int, default=4, help="number of patients when --patient is not given")
    args = ap.parse_args()
    run_dir = Path(args.run) if args.run else latest_run()
    ens = RunEnsemble(run_dir)
    data_dir, features_dir = resolve_data(ens.cfg)
    labels = load_labels(data_dir)
    ids = args.patient or load_split(data_dir)[args.partition][: args.n]
    for pid in ids:
        print(heatmap(ens, pid, labels[pid], run_dir / "heatmaps", features_dir))


if __name__ == "__main__":
    main()
