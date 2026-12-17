"""Cross-validation training on the development folds.

    python scripts/train_cv.py --config configs/tcga_phikon.yaml

For each seed in the config and each development fold k: train on the other folds, report on fold k
(fold seed = seed + k index, as in WSI-Research-Platform). How the best epoch is chosen is set by
``training.early_stopping`` (see src/pik3ca_wsi_mil/trainer.py). Writes ``runs/<time>_<name>/``:
    config.yaml            the exact config used
    oof_predictions.csv    seed, patient, fold, site, target, probability
    history.csv            per seed, fold and epoch: losses and AUCs
    folds.csv              per seed and fold: best epoch, epochs run, training / inner-validation sizes
    metrics.json           out-of-fold AUC (+ bootstrap CI, permutation p) per seed and seed-averaged,
                           site-only baseline and within-site AUC
    models/                one state_dict per seed and fold
    tensorboard/           curves; view with:  tensorboard --logdir runs
The test partition is never loaded here.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.data import load_bags, load_labels, load_split, resolve_data  # noqa: E402
from pik3ca_wsi_mil.metrics import at_threshold, site_only_auc, summary, within_site_auc  # noqa: E402
from pik3ca_wsi_mil.model import AttentionMIL, count_parameters  # noqa: E402
from pik3ca_wsi_mil.progress import Progress  # noqa: E402
from pik3ca_wsi_mil.trainer import train_fold, youden_threshold  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--no-window", action="store_true", help="do not open the progress window")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    t = cfg["training"]
    model_cfg = {k: v for k, v in (cfg.get("model") or {}).items() if k != "architecture"}
    device = t["device"] if t["device"] != "cuda" or torch.cuda.is_available() else "cpu"
    started = time.time()

    data_dir, features_dir = resolve_data(cfg)
    labels = load_labels(data_dir)
    split = load_split(data_dir, cfg.get("split"))
    folds = [k for k in split if k != "test"]
    # without a window (e.g. several runs in parallel from run_sweep.py) each run gets its own progress file
    progress = Progress("train" if not args.no_window else f"train_{cfg['name']}",f"Eğitim · {cfg['name']}", len(cfg["seeds"]) * len(folds), "fold eğitimi", "epoch",
                        open_window=not args.no_window)
    progress.write(force=True, current="özellikler yükleniyor…")
    try:
        run(cfg, t, model_cfg, device, started, labels, split, folds, args, progress, features_dir)
    except BaseException as exc:
        progress.failed(exc)
        raise
    progress.done()


def run(cfg, t, model_cfg, device, started, labels, split, folds, args, progress, features_dir) -> None:
    cache =ROOT / cfg.get("data_dir", "data") / f"meanpool_{Path(features_dir).name}.npz"
    bags = {k: load_bags(split[k], features_dir, labels, lazy=cfg.get("lazy_features", False),
                         centering=cfg.get("feature_centering"), cache=cache) for k in folds}
    input_dim = bags[folds[0]][0].parts[0].shape[1]
    n_params = count_parameters(AttentionMIL(input_dim, **model_cfg))
    print(f"{sum(len(v) for v in bags.values())} development patients, feature dim {input_dim}, "
          f"model parameters {n_params:,}, early stopping: {t.get('early_stopping', 'val_fold')}")

    # run_group (optional) keeps related runs together, e.g. runs/tcga/sweep_r1/<time>_<name>
    run_dir = ROOT / "runs" / cfg.get("run_group", "") / f"{datetime.now():%Y%m%d-%H%M%S}_{cfg['name']}"
    (run_dir / "models").mkdir(parents=True)
    shutil.copy2(args.config, run_dir / "config.yaml")
    writer = SummaryWriter(str(run_dir / "tensorboard"))

    oof_rows, hist_rows, fold_rows, per_seed = [], [], [], {}
    epoch_times: list[float] = []
    n_runs = len(cfg["seeds"]) * len(folds)
    for seed in cfg["seeds"]:
        seed_oof = []
        for n, fold in enumerate(folds):
            train = [b for k in folds if k != fold for b in bags[k]]
            val = bags[fold]

            progress.write(force=True, current=f"seed {seed} · {fold}", current_done=0,
                           current_total=t["max_epochs"])
            tick = [time.time()]

            def log(epoch, row, seed=seed, fold=fold):
                epoch_times.append(time.time() - tick[0])
                tick[0] = time.time()
                per_epoch = float(np.mean(epoch_times))
                left_runs = n_runs - progress.state["items_done"] - 1
                progress.write(current_done=epoch, rate=1 / per_epoch,
                               eta_seconds=((t["max_epochs"] - epoch) + left_runs * t["max_epochs"]) * per_epoch,
                               info=f"epoch {epoch}: eğitim kaybı {row['train_loss']:.3f} · doğrulama AUC "
                                    f"{row.get('val_auc', float('nan')):.3f}  (kalan süre üst sınır)")
                hist_rows.append({"seed": seed, "fold": fold, **row})
                losses = {k: v for k, v in row.items() if k.endswith("loss")}
                aucs = {k: v for k, v in row.items() if k.endswith("auc") and v == v}
                writer.add_scalars(f"loss/seed{seed}_{fold}", losses, epoch)
                if aucs:
                    writer.add_scalars(f"auc/seed{seed}_{fold}", aucs, epoch)

            result = train_fold(train, val, input_dim=input_dim, model_cfg=model_cfg, t=t, seed=seed + n,
                                device=device, epoch_callback=log)
            torch.save(result.state_dict, run_dir / "models" / f"seed{seed}_{fold}.pth")
            if result.norm is not None:
                torch.save(result.norm, run_dir / "models" / f"seed{seed}_{fold}_norm.pt")
            progress.write(force=True, items_done=progress.state["items_done"] + 1)
            fold_rows.append({"seed": seed, "fold": fold, "best_epoch": result.best_epoch,
                              "epochs_run": len(result.history), "n_train": result.n_train,
                              "n_inner_val": result.n_inner_val, "n_reported": len(val),
                              "pos_weight": result.pos_weight})
            for b, p in zip(val, result.val_probabilities):
                seed_oof.append({"seed": seed, "patient_id": b.patient_id, "fold": fold, "site": b.site,
                                 "target": b.target, "probability": p})
            print(f"seed {seed} {fold}: best epoch {result.best_epoch}/{len(result.history)}")
        y = [r["target"] for r in seed_oof]
        p = [r["probability"] for r in seed_oof]
        thr = youden_threshold(y, p)
        per_seed[seed] = {**summary(y, p), "youden": at_threshold(y, p, thr)}
        print(f"seed {seed}: OOF AUC {per_seed[seed]['auc']:.4f}")
        oof_rows += seed_oof

    # seed-averaged probability per patient (an ensemble of the seeds)
    avg: dict[str, dict] = {}
    for r in oof_rows:
        a = avg.setdefault(r["patient_id"], {k: r[k] for k in ("patient_id", "fold", "site", "target")} | {"ps": []})
        a["ps"].append(r["probability"])
    avg_rows = [{**{k: v for k, v in a.items() if k != "ps"}, "probability": float(np.mean(a["ps"]))}
                for a in avg.values()]
    y = [r["target"] for r in avg_rows]
    p = [r["probability"] for r in avg_rows]
    metrics = {
        "name": cfg["name"], "feature_set": cfg.get("feature_set") or cfg.get("features_dir"), "device": device, "model_parameters": n_params,
        "per_seed": per_seed,
        "threshold": youden_threshold(y, p),
        "threshold_rule": "Youden J on the seed-averaged out-of-fold probabilities (development data only)",
        "input_dim": input_dim,
        "mean_of_seed_aucs": float(np.mean([v["auc"] for v in per_seed.values()])),
        "seed_averaged": summary(y, p),
        "site_only_baseline_auc": site_only_auc(avg_rows),
        "within_site": within_site_auc(avg_rows),
        "probability_range": [float(min(p)), float(max(p))],
        "minutes": round((time.time() - started) / 60, 2),
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_csv(run_dir / "oof_predictions.csv", oof_rows)
    write_csv(run_dir / "history.csv", hist_rows)
    write_csv(run_dir / "folds.csv", fold_rows)
    writer.close()
    s = metrics["seed_averaged"]
    print(f"\nseed-averaged OOF AUC {s['auc']:.3f} (95% CI {s['auc_ci95'][0]:.3f}-{s['auc_ci95'][1]:.3f}), "
          f"permutation p {s['permutation_p']:.3f}")
    print(f"site-only baseline AUC {metrics['site_only_baseline_auc']:.3f}, "
          f"within-site AUC {metrics['within_site']['weighted_auc']:.3f} "
          f"({metrics['within_site']['sites_used']} sites)")
    print(f"probabilities {min(p):.3f}-{max(p):.3f}; {metrics['minutes']} min\n-> {run_dir}")
    progress.write(force=True, info=f"Bitti. OOF AUC {s['auc']:.3f} (%95 GA {s['auc_ci95'][0]:.2f}-"
                                    f"{s['auc_ci95'][1]:.2f}). Sonuçlar: runs/{run_dir.name}")


if __name__ == "__main__":
    main()
