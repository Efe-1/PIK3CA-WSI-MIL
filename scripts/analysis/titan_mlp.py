"""Request #18: small neural network (MLP) sensitivity analysis of the TITAN pan-cancer test.

Reviewer objection: "the image cannot beat the ceiling because the linear probe is too weak".
Settings fixed in the request before any result (not changed afterwards):
  - input: the same standardized TITAN patient embedding (StandardScaler fitted on the training fold)
  - sklearn MLPClassifier(hidden_layer_sizes=(256,), activation="relu", alpha=1e-3, early_stopping=True,
    validation_fraction=0.15 (drawn inside the training fold only), max_iter=300)
  - the same folds (hospital-grouped StratifiedGroupKFold(5) x 3 repeats), the same ceiling, the same incremental
    contribution and the same classification rule as titan_pancancer.py
  - 3 seeds (random_state of the MLP); the main value of every quantity is the MEAN OF THE SINGLE-SEED VALUES
    (no ensemble). Within a seed, OOF scores are averaged over the 3 fold repeats, exactly as in the linear run.
  - scope: the 866 pairs (v5 phenotypes, + LUAD KEAP1 as in the updated table), the MSI control
    (titan_msi_control.py) and the THCA RET fusion (chief_fusion.py)
  - conservative decision: a pair counts as "beyond phenotype" if the linear OR the MLP model says so.
CIs: patient bootstrap (1,000) of the seed-mean statistic (image AUC, increment, MLP - linear AUC).
Implementation: titan_pancancer.main() is reused with one_pair replaced by one_pair_mlp below (the linear
model is recomputed on the same folds in the same call, columns *_lin), outputs in reports/titan_mlp/.
Usage: .venv\\Scripts\\python.exe scripts/analysis/titan_mlp.py --pheno v5 --add LUAD:KEAP1 --jobs 24 [--cancers UVM]
"""
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import titan_pancancer as tp  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = (0, 1, 2)
NBOOT = 1000


def mlp_model(seed):
    return lambda: make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(256,), activation="relu", alpha=1e-3, early_stopping=True, validation_fraction=0.15,
        max_iter=300, random_state=seed))


def fast_auc(y, s):
    """AUC via ranks (ties averaged); y in {0,1}."""
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):                      # average ties
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(y, fn, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = []
    for _ in range(NBOOT):
        b = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        out.append(fn(b))
    return tuple(np.percentile(out, [2.5, 97.5]))


def one_pair_mlp(code, gene, y, Xi, X, site, strata, prox, meta):
    t0 = time.time()
    splits = tp.folds_for(y, site)
    lin = np.mean([tp.oof(tp.img_model, Xi, y, sp) for sp in splits], axis=0)          # linear, repeat-averaged
    reps = [[tp.oof(mlp_model(s), Xi, y, sp) for sp in splits] for s in SEEDS]        # [seed][repeat]
    mlp = [np.mean(r, axis=0) for r in reps]                                         # repeat-averaged per seed
    row = {**meta, "n": len(y), "pos": int(y.sum()), "k_folds": tp.n_folds(site)}
    row["auc_seeds"] = " / ".join(f"{fast_auc(y, m):.3f}" for m in mlp)
    row["auc"] = float(np.mean([fast_auc(y, m) for m in mlp]))
    row["auc_lo"], row["auc_hi"] = boot_ci(y, lambda b: np.mean([fast_auc(y[b], m[b]) for m in mlp]))
    row["auc_lin"] = fast_auc(y, lin)
    row["mlp_minus_lin"] = row["auc"] - row["auc_lin"]
    row["mlp_minus_lin_lo"], row["mlp_minus_lin_hi"] = boot_ci(
        y, lambda b: np.mean([fast_auc(y[b], m[b]) for m in mlp]) - fast_auc(y[b], lin[b]))
    ph_oof = {}
    for lv in tp.LEVELS:
        if X[lv] is None:
            row["ceil_" + lv] = np.nan; continue
        o = [tp.oof(tp.ph_model, X[lv], y, sp) for sp in splits]
        ph_oof[lv] = np.mean(o, axis=0)
        row["ceil_" + lv] = float(np.mean([roc_auc_score(y, s) for s in o]))
    if X["ext_plus"] is not None:
        base, ph = X["ext_plus"], ph_oof["ext_plus"]
        comb = []
        for per_rep in reps:          # the image score enters per repeat, as in the linear run
            comb.append(np.mean([tp.oof(tp.ph_model, np.column_stack([base, (per_rep[r] - 0.5) * 4]), y, sp)
                                 for r, sp in enumerate(splits)], axis=0))
        row["inc"] = float(np.mean([fast_auc(y, c) for c in comb]) - fast_auc(y, ph))
        row["inc_lo"], row["inc_hi"] = boot_ci(
            y, lambda b: np.mean([fast_auc(y[b], c[b]) for c in comb]) - fast_auc(y[b], ph[b]))
    else:
        row["inc"] = row["inc_lo"] = row["inc_hi"] = np.nan
    row["proxy_best_auc"], row["proxy_best"] = np.nan, ""
    row["within"] = np.mean([tp.stratified_auc(y, m, strata) for m in mlp]) if strata is not None else np.nan
    row["seconds"] = round(time.time() - t0, 1)
    return row


if __name__ == "__main__":
    tp.one_pair = one_pair_mlp
    tp.proxies = lambda *a, **k: {}          # proxy models are not part of #18
    tp.OUT = tp.ROOT / "reports" / "titan_mlp"
    tp.main()
