"""Evaluation metrics: ROC AUC with bootstrap CI, permutation test, metrics at a threshold."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def auc_or_nan(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def site_only_auc(rows: list[dict]) -> float:
    """AUC of a "model" that only knows the hospital (TCGA tissue-source site) of each patient.

    For every fold, a patient's score is the MUT rate of its site among the *training* patients of that fold
    (the overall training MUT rate if the site has no training patients). If the real model is not clearly
    better than this, it may be recognising hospitals rather than tumour morphology.
    rows: dicts with patient_id, fold, site, target (one per patient).
    """
    folds = sorted({r["fold"] for r in rows})
    y, s = [], []
    for fold in folds:
        train = [r for r in rows if r["fold"] != fold]
        overall = np.mean([r["target"] for r in train])
        by_site: dict[str, list[int]] = {}
        for r in train:
            by_site.setdefault(r["site"], []).append(r["target"])
        for r in rows:
            if r["fold"] == fold:
                y.append(r["target"])
                s.append(float(np.mean(by_site[r["site"]])) if r["site"] in by_site else overall)
    return auc(y, s)


def within_site_auc(rows: list[dict], prob_key: str = "probability") -> dict:
    """AUC computed separately inside each site that has both MUT and WT patients, then averaged
    (weighted by the number of patients). Hospital differences cannot help here: only differences
    between patients of the same hospital count."""
    by_site: dict[str, list[dict]] = {}
    for r in rows:
        by_site.setdefault(r["site"], []).append(r)
    per_site, weights = {}, {}
    for site, group in by_site.items():
        y = [r["target"] for r in group]
        if len(set(y)) == 2:
            per_site[site] = auc(y, [r[prob_key] for r in group])
            weights[site] = len(group)
    total = sum(weights.values())
    weighted = sum(per_site[s] * weights[s] for s in per_site) / total if total else float("nan")
    return {"weighted_auc": weighted, "sites_used": len(per_site), "patients_used": total, "per_site": per_site}


def bootstrap_auc_ci(y, p, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the AUC by resampling patients with replacement."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            values.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def permutation_p(y, p, n: int = 2000, seed: int = 0) -> float:
    """Share of label shuffles whose AUC is at least the observed one (how often chance does as well).

    Note: this permutes the labels of fixed predictions. It answers "is the ranking better than chance",
    not "would retraining on shuffled labels do as well" (that stronger test retrains the model).
    """
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    observed = roc_auc_score(y, p)
    hits = sum(roc_auc_score(rng.permutation(y), p) >= observed for _ in range(n))
    return float((hits + 1) / (n + 1))


def paired_delta_auc(y, p_new, p_ref, n: int = 2000, seed: int = 0) -> dict:
    """AUC(new) - AUC(ref) on the same patients, with a paired bootstrap 95% CI and two-sided p
    (share of resamples on the other side of zero, x2). Tells whether a change really helped."""
    y, a, b = np.asarray(y), np.asarray(p_new), np.asarray(p_ref)
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, a) - roc_auc_score(y, b)
    deltas = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            deltas.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    deltas = np.asarray(deltas)
    p = 2 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
    return {"delta": float(obs), "ci95": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            "p": float(min(1.0, max(p, 1 / len(deltas))))}


def at_threshold(y, p, t: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"threshold": t, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": sens, "specificity": spec,
            "balanced_accuracy": (sens + spec) / 2, "accuracy": (tp + tn) / len(y)}


def summary(y, p) -> dict:
    lo, hi = bootstrap_auc_ci(y, p)
    return {"n": len(y), "n_mut": int(np.sum(y)), "auc": auc(y, p), "auc_ci95": [lo, hi],
            "average_precision": float(average_precision_score(y, p)), "permutation_p": permutation_p(y, p)}


# ---------------------------------------------------------------- statistics for reporting (paper tables)

def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval of a proportion k/n (better than +-1.96 SE for small n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    ranks = np.zeros(len(x))
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x))
    out[order] = ranks
    return out


def delong(y, *scores) -> tuple[np.ndarray, np.ndarray]:
    """AUCs and their covariance matrix by DeLong's method (DeLong et al., Biometrics 1988; fast form of
    Sun & Xu, IEEE SPL 2014). Several score vectors for the same patients may be given (paired comparison)."""
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    m, n = len(pos), len(neg)
    aucs, v10, v01 = [], [], []
    for s in scores:
        s = np.asarray(s, dtype=float)
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(np.concatenate([s[pos], s[neg]]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    v10, v01 = np.array(v10), np.array(v01)
    cov = np.atleast_2d(np.cov(v10)) / m + np.atleast_2d(np.cov(v01)) / n
    return np.array(aucs), cov


def delong_ci(y, p) -> tuple[float, float]:
    """95% CI of one AUC by DeLong (analytic; reported next to the bootstrap CI)."""
    from scipy.stats import norm

    a, cov = delong(y, p)
    se = float(np.sqrt(cov[0, 0]))
    z = norm.ppf(0.975)
    return float(max(0.0, a[0] - z * se)), float(min(1.0, a[0] + z * se))


def delong_test(y, p1, p2) -> dict:
    """Paired DeLong test: are two models' AUCs on the same patients different? Two-sided p."""
    from scipy.stats import norm

    a, cov = delong(y, p1, p2)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (a[0] - a[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_1": float(a[0]), "auc_2": float(a[1]), "difference": float(a[0] - a[1]), "z": float(z),
            "p": float(2 * norm.sf(abs(z)))}


def _logistic_fit(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 50) -> np.ndarray:
    """Unpenalised logistic regression by Newton-Raphson (small helper; no extra package needed)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta + offset
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-9 * np.eye(X.shape[1]), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def calibration(y, p) -> dict:
    """Brier score and logistic calibration intercept ("calibration-in-the-large") and slope (ideal 0 and 1).

    slope < 1: predictions too extreme (typical of overfitting); intercept > 0: MUT under-predicted on average.
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    one = np.ones((len(y), 1))
    out = {"brier": float(np.mean((p - y) ** 2)), "brier_reference": float(np.mean(y) * (1 - np.mean(y)))}
    with np.errstate(over="ignore"):
        slope = _logistic_fit(np.column_stack([one, logit]), y, np.zeros(len(y)))[1]
        intercept = _logistic_fit(one, y, logit)[0]
    out.update(calibration_slope=float(slope), calibration_intercept=float(intercept))
    return out


def threshold_report(y, p, t: float) -> dict:
    """Everything at one threshold, each proportion with its 95% Wilson CI."""
    base = at_threshold(y, p, t)
    tp, fp, tn, fn = base["tp"], base["fp"], base["tn"], base["fn"]
    out = dict(base)
    for name, k, n in (("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp), ("ppv", tp, tp + fp),
                       ("npv", tn, tn + fn), ("accuracy", tp + tn, tp + tn + fp + fn)):
        out[name] = k / n if n else float("nan")
        out[f"{name}_ci95"] = list(wilson_ci(k, n))
    prec, rec = out["ppv"], out["sensitivity"]
    out["f1"] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    out["mcc"] = float((tp * tn - fp * fn) / denom) if denom else 0.0
    return out


def net_benefit(y, p, thresholds) -> np.ndarray:
    """Decision-curve net benefit of 'treat if p >= t' (Vickers & Elkin 2006)."""
    y, p = np.asarray(y), np.asarray(p)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)
