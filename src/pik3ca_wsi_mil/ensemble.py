"""Load the trained models of a run (every seed x fold) and predict with their average."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .model import AttentionMIL

ROOT = Path(__file__).resolve().parents[2]


def latest_run() -> Path:
    # run folders may be grouped (runs/<group>/<time>_<name>); their names start with the time
    runs = sorted((m.parent for m in (ROOT / "runs").rglob("metrics.json")
                   if (m.parent / "config.yaml").exists()), key=lambda p: p.name)
    if not runs:
        raise FileNotFoundError("no finished training run in runs/")
    return runs[-1]


class RunEnsemble:
    def __init__(self, run_dir: Path, device: str | None = None, fold: str | None = None) -> None:
        """fold: load only the models trained WITHOUT that fold (seed*_<fold>.pth), i.e. the models for which
        the fold's patients are unseen (out-of-fold attention / predictions for development patients)."""
        self.run_dir = Path(run_dir)
        self.cfg = yaml.safe_load((self.run_dir / "config.yaml").read_text(encoding="utf-8"))
        self.metrics = json.loads((self.run_dir / "metrics.json").read_text(encoding="utf-8"))
        if "threshold" not in self.metrics:  # runs made before 2026-12-03 evening: recompute from their OOF file
            import pandas as pd
            from .trainer import youden_threshold
            oof = pd.read_csv(self.run_dir / "oof_predictions.csv").groupby("patient_id")
            self.metrics["threshold"] = youden_threshold(oof.target.first().tolist(),
                                                         oof.probability.mean().tolist())
            first = next((self.run_dir / "models").glob("seed*_fold_*.pth"))
            self.metrics["input_dim"] = torch.load(first, map_location="cpu",
                                                   weights_only=True)["feature_extractor.0.weight"].shape[1]
        self.threshold = float(self.metrics["threshold"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_cfg = {k: v for k, v in (self.cfg.get("model") or {}).items() if k != "architecture"}
        self.members = []
        for path in sorted((self.run_dir / "models").glob(f"seed*_{fold}.pth" if fold else "seed*_fold_*.pth")):
            model = AttentionMIL(int(self.metrics["input_dim"]), **model_cfg)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            model.to(self.device).eval()
            norm_path = path.with_name(path.stem + "_norm.pt")
            norm = torch.load(norm_path, map_location=self.device, weights_only=True) if norm_path.exists() else None
            self.members.append((model, norm))
        if not self.members:
            raise FileNotFoundError(f"no models in {self.run_dir / 'models'}")

    @torch.no_grad()
    def predict(self, features: np.ndarray) -> tuple[float, np.ndarray, list[float]]:
        """(mean probability, mean attention over the patches [N], probability of each member)."""
        x0 = torch.from_numpy(features).to(self.device).float()
        probs, att = [], np.zeros(len(features), dtype=np.float64)
        for model, norm in self.members:
            x = (x0 - norm["mean"]) / norm["std"] if norm is not None else x0
            logits, scores = model(x)
            probs.append(float(torch.sigmoid(logits).item()))
            att += scores[0].double().cpu().numpy()
        return float(np.mean(probs)), att / len(self.members), probs
