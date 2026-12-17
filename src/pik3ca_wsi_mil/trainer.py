"""Training of one cross-validation fold, and the Youden threshold.

With the default settings this is exactly the trainer of WSI-Research-Platform (``wsi_research/ml/trainer.py``):
  - one bag (patient) per optimisation step, bags shuffled every epoch with a seeded RNG;
  - loss: BCE-with-logits with pos_weight = n_WT / n_MUT of the training bags;
  - optimiser: Adam(lr, weight_decay);
  - early stopping on the validation fold's loss (``early_stopping: val_fold``).

Options (all in the config's ``training:`` section):
  early_stopping       val_fold    - choose the epoch on the fold that is also reported (old method, optimistic)
                       inner_split - hold out ``inner_val_fraction`` of the training patients (label-stratified)
                                     and choose the epoch on them; the reported fold is never used to choose
                       fixed       - no early stopping: train exactly ``max_epochs`` epochs
  monitor              val_loss | val_auc  - what "best epoch" means
  patches_per_step     null = all patches; a number = a new random subset of each training bag at every step
                       (augmentation: the model sees a different view of the patient each time)
  bags_per_step        gradient accumulation: one optimiser step every N patients (1 = old behaviour)
  optimizer            adam | adamw
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from .metrics import auc_or_nan
from .model import AttentionMIL


@dataclass
class FoldResult:
    state_dict: dict
    best_epoch: int
    history: list[dict]             # per epoch: losses and AUCs
    val_probabilities: list[float]  # selected model, on the reported fold, same order as its bags
    pos_weight: float | None
    n_train: int
    n_inner_val: int = 0
    inner_val_ids: list[str] = field(default_factory=list)
    norm: dict | None = None        # {"mean", "std"} tensors when standardize_features is on


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(bag, dev, mean=None, std=None, rows=None):
    x = torch.from_numpy(np.ascontiguousarray(bag.features if rows is None else rows)).to(dev).float()
    if mean is not None:
        x = (x - mean) / std
    return x


def _evaluate(model, bags, loss_fn, dev, mean=None, std=None) -> tuple[float, list[float]]:
    model.eval()
    total, probs = 0.0, []
    with torch.no_grad():
        for bag in bags:
            y = torch.tensor([[float(bag.target)]], device=dev)
            logits, _ = model(_to_device(bag, dev, mean, std))
            total += float(loss_fn(logits, y))
            probs.append(float(torch.sigmoid(logits).item()))
    return total / len(bags), probs


def inner_split(bags: Sequence, fraction: float, seed: int) -> tuple[list, list]:
    """Label-stratified random hold-out of ``fraction`` of the bags: (train, inner validation)."""
    rng = random.Random(seed)
    train, held = [], []
    for target in (0, 1):
        group = [b for b in bags if b.target == target]
        rng.shuffle(group)
        k = max(1, round(len(group) * fraction))
        held += group[:k]
        train += group[k:]
    return train, held


def train_fold(
    train_bags: Sequence,
    val_bags: Sequence,
    *,
    input_dim: int,
    model_cfg: dict,
    t: dict,
    seed: int,
    device: str,
    epoch_callback: Callable[[int, dict], None] | None = None,
) -> FoldResult:
    if {b.patient_id for b in train_bags} & {b.patient_id for b in val_bags}:
        raise ValueError("a patient is in both training and validation")
    mode = t.get("early_stopping", "val_fold")
    monitor = t.get("monitor", "val_loss")
    inner_bags: list = []
    if mode == "inner_split":
        train_bags, inner_bags = inner_split(train_bags, t.get("inner_val_fraction", 0.2), seed)
    elif mode not in ("val_fold", "fixed"):
        raise ValueError(f"unknown early_stopping: {mode}")

    n_pos = sum(b.target for b in train_bags)
    n_neg = len(train_bags) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("the training bags must contain both classes")

    seed_everything(seed)
    dev = torch.device(device)
    model = AttentionMIL(input_dim=input_dim, **model_cfg).to(dev)

    mean = std = None
    if t.get("standardize_features", False):  # statistics from the training bags only
        # running sums, bag by bag (concatenating every patch would need >10 GB of RAM for full tissue)
        n, s1, s2 = 0, 0.0, 0.0
        for b in train_bags:
            f = b.features.astype(np.float64)
            n, s1, s2 = n + len(f), s1 + f.sum(0), s2 + (f * f).sum(0)
        mu = s1 / n
        mean = torch.tensor(mu, dtype=torch.float32, device=dev)
        std = torch.tensor(np.sqrt(np.maximum(s2 / n - mu * mu, 0)) + 1e-6, dtype=torch.float32, device=dev)

    pos_weight = n_neg / n_pos if t.get("class_weighting", True) else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=dev) if pos_weight else None)
    opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t.get("optimizer", "adam")]
    optimizer = opt_cls(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    rng = random.Random(seed)
    patch_rng = np.random.default_rng(seed)   # separate RNG: the old shuffling order is unchanged
    k_patches = t.get("patches_per_step")
    accumulate = int(t.get("bags_per_step", 1))

    best_score, best_epoch, best_state, best_probs = math.inf, 0, None, []
    history: list[dict] = []
    stale = 0
    order = list(range(len(train_bags)))
    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        rng.shuffle(order)
        running = 0.0
        optimizer.zero_grad()
        for step, i in enumerate(order, start=1):
            bag = train_bags[i]
            n_patches = bag.n_patches
            if k_patches and n_patches > k_patches:   # only the sampled rows are read and moved to the GPU
                x = _to_device(bag, dev, mean, std, rows=bag.take(patch_rng.choice(n_patches, k_patches,
                                                                                   replace=False)))
            else:
                x = _to_device(bag, dev, mean, std)
            y = torch.tensor([[float(bag.target)]], device=dev)
            logits, _ = model(x)
            loss = loss_fn(logits, y)
            (loss / accumulate).backward()
            running += loss.item()
            if step % accumulate == 0 or step == len(order):
                optimizer.step()
                optimizer.zero_grad()

        row = {"epoch": epoch, "train_loss": running / len(train_bags)}
        val_loss, val_probs = _evaluate(model, val_bags, loss_fn, dev, mean, std)
        row["val_loss"], row["val_auc"] = val_loss, auc_or_nan([b.target for b in val_bags], val_probs)
        if mode == "inner_split":
            inner_loss, inner_probs = _evaluate(model, inner_bags, loss_fn, dev, mean, std)
            row["inner_loss"] = inner_loss
            row["inner_auc"] = auc_or_nan([b.target for b in inner_bags], inner_probs)
        if not math.isfinite(row["train_loss"]):
            raise ValueError(f"training loss is not finite (epoch {epoch})")
        history.append(row)
        if epoch_callback is not None:
            epoch_callback(epoch, row)

        if mode == "fixed":
            best_epoch, best_probs = epoch, val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            continue
        prefix = "val" if mode == "val_fold" else "inner"
        score = row[f"{prefix}_loss"] if monitor == "val_loss" else -row[f"{prefix}_auc"]
        if score < best_score - 1e-6:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_probs = val_probs
        else:
            stale += 1
            if stale >= t["patience"]:
                break
    return FoldResult(copy.deepcopy(best_state), best_epoch, history, best_probs, pos_weight,
                      n_train=len(train_bags), n_inner_val=len(inner_bags),
                      inner_val_ids=[b.patient_id for b in inner_bags],
                      norm={"mean": mean.cpu(), "std": std.cpu()} if mean is not None else None)


def youden_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Threshold maximising sensitivity + specificity - 1 (ties: the lower threshold); positive = score >= t."""
    pos = sum(y_true)
    neg = len(y_true) - pos
    best_j, best_t = -math.inf, 0.5
    for t in sorted(set(scores)):
        tp = sum(1 for y, s in zip(y_true, scores) if y == 1 and s >= t)
        tn = sum(1 for y, s in zip(y_true, scores) if y == 0 and s < t)
        j = tp / pos + tn / neg - 1
        if j > best_j + 1e-12:
            best_j, best_t = j, t
    return float(best_t)
