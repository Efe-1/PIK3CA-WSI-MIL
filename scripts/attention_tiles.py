"""Where does the model look? Attention analysis from the patch library (no slide files needed).

    python scripts/attention_tiles.py --run runs/tcga/main/<run>          [--n 4]

Development patients get their out-of-fold attention (only the models that did not train on them).
Output: runs/<run>/attention/
  att_<patient>.png      attention map (each patch at its slide position, coloured by attention rank)
                         + the 8 patches with the highest and the 8 with the lowest attention
                         for the n most confident correct MUT and WT patients
  attention_focus.png    how concentrated attention is in every development patient:
                         effective number of patches exp(entropy) as a share of all patches
                         (100% = attention spread evenly = the model is just averaging)
  attention_focus.json   the same numbers
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.data import load_bags, load_labels, load_split, resolve_data  # noqa: E402
from pik3ca_wsi_mil.ensemble import RunEnsemble  # noqa: E402


def tiles(lib: Path, slide_stem: str, coords: np.ndarray, idx) -> list[Image.Image]:
    with zipfile.ZipFile(lib / "patches" / slide_stem[:12] / f"{slide_stem}.zip") as zf:
        names = set(zf.namelist())
        out = []
        for i in idx:
            x, y = coords[i]
            name = f"{x}_{y}.jpg"
            out.append(Image.open(io.BytesIO(zf.read(name))).convert("RGB") if name in names else Image.new("RGB", (224, 224)))
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=4, help="patients per class for the tile figures")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "attention"
    out.mkdir(exist_ok=True)
    import yaml
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    data_dir, features_dir = resolve_data(cfg)
    lib = features_dir.parents[1]
    labels = load_labels(data_dir)
    split = load_split(data_dir, cfg.get("split"))
    folds = [k for k in split if k != "test"]
    cache = data_dir / f"meanpool_{features_dir.name}.npz"

    focus, preds = [], {}
    for fold in folds:
        ens = RunEnsemble(run, fold=fold)
        for bag in load_bags(split[fold], features_dir, labels, lazy=True, centering=cfg.get("feature_centering"),
                             cache=cache):
            p, att, _ = ens.predict(np.ascontiguousarray(bag.features, dtype=np.float32))
            att = att / att.sum()
            ent = -np.sum(att * np.log(att + 1e-12))
            focus.append({"patient_id": bag.patient_id, "target": bag.target, "probability": p, "patches": len(att),
                          "effective_share": float(np.exp(ent) / len(att)),
                          "top1pct_mass": float(np.sort(att)[::-1][:max(1, len(att) // 100)].sum())})
            preds[bag.patient_id] = (p, att)
        print(f"{fold}: attention computed", flush=True)
    f = pd.DataFrame(focus)
    (out / "attention_focus.json").write_text(json.dumps({
        "median_effective_share": float(f["effective_share"].median()),
        "median_top1pct_mass": float(f["top1pct_mass"].median()),
        "note": "effective_share = exp(attention entropy) / patches; 1.0 = uniform attention (plain averaging); "
                "top1pct_mass = attention given to the top 1% of patches (0.01 = uniform)"}, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    axes[0].hist(f["effective_share"] * 100, bins=40, color="#4C72B0")
    axes[0].set(xlabel="effective patches (% of all patches)", ylabel="patients",
                title=f"Attention spread (median {100 * f['effective_share'].median():.0f}%; 100% = plain average)")
    axes[1].hist(f["top1pct_mass"] * 100, bins=40, color="#C44E52")
    axes[1].set(xlabel="attention on the top 1% of patches (%)", title=f"Concentration (median {100 * f['top1pct_mass'].median():.1f}%; uniform = 1%)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "attention_focus.png", dpi=300); plt.close(fig)

    # tile figures: most confident correct patients (single-slide patients, so coordinates are unambiguous)
    single = f[[len(labels[p]["slides"]) == 1 for p in f["patient_id"]]]
    picks = list(single[single.target == 1].nlargest(args.n, "probability")["patient_id"]) + \
            list(single[single.target == 0].nsmallest(args.n, "probability")["patient_id"])
    for pid in picks:
        stem = labels[pid]["slides"][0].removesuffix(".svs")
        rec = json.loads((lib / "records" / f"{stem}.json").read_text(encoding="utf-8"))
        coords = np.asarray(rec["coords"])
        p, att = preds[pid]
        rank = att.argsort().argsort() / max(len(att) - 1, 1)
        order = np.argsort(att)[::-1]
        top, bottom = tiles(lib, stem, coords, order[:8]), tiles(lib, stem, coords, order[-8:])
        fig = plt.figure(figsize=(15, 4.2))
        gs = fig.add_gridspec(2, 9, width_ratios=[3.2] + [1] * 8, wspace=0.05, hspace=0.15)
        ax = fig.add_subplot(gs[:, 0])
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=rank, cmap="jet", s=2, marker="s", linewidths=0)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
        fig.colorbar(sc, ax=ax, fraction=0.03, label="attention rank (red = highest)")
        for row, imgs, name in ((0, top, "highest"), (1, bottom, "lowest")):
            for k, im in enumerate(imgs):
                a = fig.add_subplot(gs[row, k + 1]); a.imshow(im); a.axis("off")
                if k == 0:
                    a.set_title(f"{name} attention", fontsize=8, loc="left")
        fig.suptitle(f"{pid} · true {labels[pid]['label']} · out-of-fold p(MUT) = {p:.2f} · {len(att)} patches")
        fig.savefig(out / f"att_{pid}_{labels[pid]['label']}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
