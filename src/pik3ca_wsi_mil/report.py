"""Publication figures and statistics of one training run (and its test evaluation, if done).

Every figure is written as PNG (300 dpi, for slides and Word) and PDF (vector, for the journal).
Colours (validated for colour-blind readers): development = blue, test = orange (dashed);
WT = violet, MUT = aqua. Every figure has a legend or direct labels; numbers are in statistics.md.

Figures (what a reviewer of a diagnostic-model paper expects; TRIPOD+AI items in brackets):
  fig1_roc               ROC curves with bootstrap 95% band; AUC with bootstrap and DeLong CIs  [discrimination]
  fig2_precision_recall  precision-recall curves against the MUT prevalence                     [discrimination]
  fig3_calibration       predicted vs observed MUT rate (quantile bins, Wilson CIs); Brier,
                         calibration slope and intercept                                       [calibration]
  fig4_confusion         confusion matrices at the development (Youden) threshold               [classification]
  fig5_probabilities     predicted probabilities of true WT and true MUT patients               [separation]
  fig6_decision_curve    net benefit vs treat-all / treat-none                                  [clinical utility]
  fig7_sites             AUC inside each hospital (forest plot) + site-only baseline            [confounding]
  fig8_stability         AUC of each seed and each fold                                         [robustness]
  fig9_learning_curves   loss and AUC by epoch (training / inner validation / reported fold)     [overfitting]
  fig10_permutation      AUC of shuffled labels vs the observed AUC                             [chance level]
  fig11_test_sites       AUC inside each test hospital (if the run was tested)                  [generalisation]
  fig12_fold_roc         ROC curve of each development fold + their mean                        [robustness]
Other scripts: compare_runs.py (ablation table + paired ΔAUC test), attention_tiles.py (attention maps and
top / bottom tiles from the patch library), analysis/diagnostics_tcga.py (subgroups, sites, learning curve).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

from .metrics import (bootstrap_auc_ci, calibration, delong_ci, net_benefit, threshold_report,  # noqa: E402
                      wilson_ci)

DEV, TEST = "#257de0", "#f47230"
WT_C, MUT_C = "#6a4ce2", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
         "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 2.0,
         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42}


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def load_run(run_dir: Path) -> dict:
    """OOF predictions averaged over seeds (one row per patient), per-seed rows, history, metrics, test."""
    oof = pd.read_csv(run_dir / "oof_predictions.csv")
    per_patient = (oof.groupby("patient_id").agg(fold=("fold", "first"), site=("site", "first"),
                                                  target=("target", "first"), probability=("probability", "mean"))
                   .reset_index())
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    evals = sorted(run_dir.glob("eval_test_*/predictions.csv"))
    test = pd.read_csv(evals[-1]) if evals else None
    if test is not None:
        test["target"] = (test["true"] == "MUT").astype(int)
    return {"name": run_dir.name, "oof": oof, "dev": per_patient, "metrics": metrics, "test": test,
            "test_dir": evals[-1].parent.name if evals else None,
            "history": pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None}


def _sets(r: dict) -> list[tuple[str, pd.DataFrame, str, str]]:
    sets = [("Development (out-of-fold)", r["dev"], DEV, "-")]
    if r["test"] is not None:
        sets.append(("Test (held-out sites)", r["test"], TEST, "--"))
    return sets


def statistics(r: dict, threshold: float) -> dict:
    out = {"run": r["name"], "threshold": threshold, "threshold_rule": "Youden index on development OOF"}
    for label, df, *_ in _sets(r):
        y, p = df["target"].to_numpy(), df["probability"].to_numpy()
        key = "development" if label.startswith("Dev") else "test"
        out[key] = {"patients": int(len(y)), "mut": int(y.sum()), "prevalence": float(y.mean()),
                    "auc": float(roc_auc_score(y, p)), "auc_ci95_bootstrap": list(bootstrap_auc_ci(y, p)),
                    "auc_ci95_delong": list(delong_ci(y, p)),
                    "average_precision": float(average_precision_score(y, p)),
                    **calibration(y, p), "at_threshold": threshold_report(y, p, threshold)}
    m = r["metrics"]
    out["development"]["permutation_p"] = m["seed_averaged"]["permutation_p"]
    out["development"]["site_only_baseline_auc"] = m.get("site_only_baseline_auc")
    out["development"]["within_site"] = m.get("within_site")
    out["development"]["per_seed_auc"] = {k: v["auc"] for k, v in m.get("per_seed", {}).items()}
    return out


def _fmt_ci(ci) -> str:
    return f"{ci[0]:.2f}–{ci[1]:.2f}"


def statistics_markdown(s: dict) -> str:
    sets = [k for k in ("development", "test") if k in s]
    head = "| | " + " | ".join(k.capitalize() for k in sets) + " |\n|---|" + "---|" * len(sets) + "\n"

    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(s[k]) for k in sets) + " |\n"

    t = lambda k, d: d["at_threshold"][k]  # noqa: E731
    pct = lambda k: (lambda d: f"{100 * t(k, d):.0f}% ({_fmt_ci([100 * v for v in t(k + '_ci95', d)]).replace('–', '–')})")  # noqa: E731,E501
    text = f"# Statistics · {s['run']}\n\nThreshold {s['threshold']:.3f} ({s['threshold_rule']}).\n\n" + head
    text += row("Patients (MUT)", lambda d: f"{d['patients']} ({d['mut']}, {100 * d['prevalence']:.0f}%)")
    text += row("**AUC**", lambda d: f"**{d['auc']:.3f}**")
    text += row("AUC 95% CI, bootstrap", lambda d: _fmt_ci(d["auc_ci95_bootstrap"]))
    text += row("AUC 95% CI, DeLong", lambda d: _fmt_ci(d["auc_ci95_delong"]))
    text += row("Average precision (prevalence)", lambda d: f"{d['average_precision']:.3f} ({d['prevalence']:.3f})")
    text += row("Brier score (reference)", lambda d: f"{d['brier']:.3f} ({d['brier_reference']:.3f})")
    text += row("Calibration slope / intercept", lambda d: f"{d['calibration_slope']:.2f} / {d['calibration_intercept']:.2f}")
    text += row("Sensitivity (95% CI)", pct("sensitivity"))
    text += row("Specificity (95% CI)", pct("specificity"))
    text += row("PPV (95% CI)", pct("ppv"))
    text += row("NPV (95% CI)", pct("npv"))
    text += row("Accuracy (95% CI)", pct("accuracy"))
    text += row("Balanced accuracy", lambda d: f"{100 * t('balanced_accuracy', d):.0f}%")
    text += row("F1 / MCC", lambda d: f"{t('f1', d):.2f} / {t('mcc', d):.2f}")
    text += row("TP / FP / TN / FN", lambda d: f"{t('tp', d)} / {t('fp', d)} / {t('tn', d)} / {t('fn', d)}")
    dv = s["development"]
    text += (f"\nDevelopment only: label-permutation p = {dv['permutation_p']:.3f}; site-only baseline AUC = "
             f"{dv['site_only_baseline_auc']:.3f}; within-site AUC = {dv['within_site']['weighted_auc']:.3f} "
             f"({dv['within_site']['sites_used']} sites); AUC per seed: "
             + ", ".join(f"{k} {v:.3f}" for k, v in dv["per_seed_auc"].items()) + ".\n")
    text += ("\nHow to read: AUC 0.5 = chance. Calibration slope < 1 = predictions too extreme (overfitting). "
             "Brier below its reference = better than always predicting the prevalence. PPV/NPV depend on the "
             "MUT prevalence of the set.\n")
    return text


def make_figures(run_dir: Path, out: Path | None = None) -> Path:
    r = load_run(run_dir)
    threshold = float(r["metrics"]["threshold"])
    out = out or run_dir / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update(STYLE)
    sets = _sets(r)

    # 1 ROC with bootstrap band
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    grid = np.linspace(0, 1, 101)
    for label, df, col, ls in sets:
        y, p = df["target"].to_numpy(), df["probability"].to_numpy()
        rng = np.random.default_rng(0)
        curves = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                f, t_, _ = roc_curve(y[i], p[i])
                curves.append(np.interp(grid, f, t_))
        lo, hi = np.percentile(curves, [2.5, 97.5], axis=0)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.15, lw=0)
        f, t_, _ = roc_curve(y, p)
        a, ci = roc_auc_score(y, p), bootstrap_auc_ci(y, p)
        ax.plot(f, t_, color=col, ls=ls, label=f"{label}\nAUC {a:.2f} (95% CI {_fmt_ci(ci)})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="Chance (AUC 0.50)")
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01), title="ROC curve")
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    _save(fig, out, "fig1_roc")

    # 2 precision-recall
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for label, df, col, ls in sets:
        y, p = df["target"].to_numpy(), df["probability"].to_numpy()
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=col, ls=ls, label=f"{label}: AP {average_precision_score(y, p):.2f}")
        ax.axhline(y.mean(), color=col, lw=1, ls=":", label=f"MUT prevalence {y.mean():.2f}")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1.01),
           title="Precision–recall curve")
    ax.legend(loc="upper right")
    _save(fig, out, "fig2_precision_recall")

    # 3 calibration (reliability) with quantile bins
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(3.4, 4.2), height_ratios=[3, 1], sharex=True)
    for label, df, col, ls in sets:
        y, p = df["target"].to_numpy(), df["probability"].to_numpy()
        bins = 5 if len(y) >= 50 else 3
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
        xs, ys, los, his = [], [], [], []
        for b in range(len(edges) - 1):
            k = idx == b
            if k.sum():
                xs.append(p[k].mean())
                ys.append(y[k].mean())
                lo, hi = wilson_ci(int(y[k].sum()), int(k.sum()))
                los.append(ys[-1] - lo)
                his.append(hi - ys[-1])
        c = calibration(y, p)
        ax.errorbar(xs, ys, yerr=[los, his], color=col, ls=ls, marker="o", ms=5, capsize=2, lw=1.5,
                    label=f"{label}\nBrier {c['brier']:.3f}, slope {c['calibration_slope']:.2f}")
        axh.hist(p, bins=20, range=(0, 1), color=col, alpha=0.55, histtype="stepfilled", lw=0)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="Perfect calibration")
    ax.set(ylabel="Observed MUT rate", xlim=(0, 1), ylim=(0, 1), title="Calibration")
    ax.legend(loc="upper left")
    axh.set(xlabel="Predicted probability of MUT", ylabel="Patients")
    _save(fig, out, "fig3_calibration")

    # 4 confusion matrices
    fig, axes = plt.subplots(1, len(sets), figsize=(2.6 * len(sets), 2.6))
    for ax, (label, df, col, _) in zip(np.atleast_1d(axes), sets):
        m = threshold_report(df["target"], df["probability"], threshold)
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.6)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({100 * v / cm[i].sum():.0f}% of row)", ha="center", va="center", fontsize=8,
                    color=INK)
        ax.set_xticks([0, 1], ["WT", "MUT"])
        ax.set_yticks([0, 1], ["WT", "MUT"])
        ax.grid(False)
        ax.set(xlabel="Predicted", ylabel="True", title=label.split(" (")[0])
    fig.suptitle(f"Threshold {threshold:.2f} (chosen on development data)", fontsize=8.5, color=INK2)
    _save(fig, out, "fig4_confusion")

    # 5 probability distributions
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    rng = np.random.default_rng(0)
    pos = 0
    ticks, names = [], []
    for label, df, col, _ in sets:
        for tgt, name, c in ((0, "WT", WT_C), (1, "MUT", MUT_C)):
            v = df.loc[df["target"] == tgt, "probability"].to_numpy()
            ax.boxplot(v, positions=[pos], widths=0.5, showfliers=False, medianprops={"color": INK},
                       boxprops={"color": INK2}, whiskerprops={"color": INK2}, capprops={"color": INK2})
            ax.scatter(pos + rng.uniform(-0.18, 0.18, len(v)), v, s=12, color=c, alpha=0.8, lw=0,
                       label=f"True {name}" if pos < 2 else None)
            ticks.append(pos)
            names.append(f"{label.split(' (')[0]}\n{name} (n={len(v)})")
            pos += 1
        pos += 0.6
    ax.axhline(threshold, color=INK2, ls="--", lw=1, label=f"Threshold {threshold:.2f}")
    ax.set_xticks(ticks, names, fontsize=7)
    ax.set(ylabel="Predicted probability of MUT", ylim=(0, 1), title="Predicted probabilities by true status")
    ax.legend(loc="upper left", ncols=3)
    _save(fig, out, "fig5_probabilities")

    # 6 decision curve
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ts = np.linspace(0.05, 0.7, 66)
    for label, df, col, ls in sets:
        y, p = df["target"].to_numpy(), df["probability"].to_numpy()
        ax.plot(ts, net_benefit(y, p, ts), color=col, ls=ls, label=f"Model, {label.split(' (')[0].lower()}")
    y = sets[0][1]["target"].to_numpy()
    prev = y.mean()
    ax.plot(ts, prev - (1 - prev) * ts / (1 - ts), color=INK2, lw=1, label="Treat all (development)")
    ax.axhline(0, color=INK, lw=1, label="Treat none")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.05, max(0.05, prev * 1.1)),
           title="Decision curve")
    ax.legend(loc="upper right")
    _save(fig, out, "fig6_decision_curve")

    # 7 sites forest plot (development)
    dev = r["dev"]
    rows = []
    for site, g in dev.groupby("site"):
        y, p = g["target"].to_numpy(), g["probability"].to_numpy()
        if y.min() != y.max():
            rows.append((site, len(g), int(y.sum()), roc_auc_score(y, p), bootstrap_auc_ci(y, p, n=1000)))
    rows.sort(key=lambda x: -x[1])
    m = r["metrics"]
    fig, ax = plt.subplots(figsize=(4.0, 0.45 * (len(rows) + 3) + 0.6))
    labels = [f"Site {s} (n={n}, {k} MUT)" for s, n, k, *_ in rows]
    for i, (_, _, _, a, ci) in enumerate(rows):
        ax.plot(ci, [i, i], color=DEV, lw=1.5)
        ax.plot(a, i, "o", color=DEV, ms=6)
    i0 = len(rows)
    ws = m.get("within_site", {}).get("weighted_auc", float("nan"))
    ax.plot(ws, i0 + 0.3, "D", color=INK, ms=6)
    a_all, ci_all = roc_auc_score(dev["target"], dev["probability"]), bootstrap_auc_ci(dev["target"], dev["probability"])
    ax.plot(ci_all, [i0 + 1.3] * 2, color=INK, lw=1.5)
    ax.plot(a_all, i0 + 1.3, "D", color=INK, ms=6)
    ax.plot(m.get("site_only_baseline_auc", np.nan), i0 + 2.3, "s", color=INK2, ms=6)
    labels += ["Within-site (weighted mean)", "All development patients", "Site-only baseline"]
    ax.set_yticks(list(range(len(rows))) + [i0 + 0.3, i0 + 1.3, i0 + 2.3], labels)
    ax.axvline(0.5, color=INK2, ls=":", lw=1)
    ax.set(xlim=(0, 1), xlabel="AUC (95% bootstrap CI)", title="Discrimination inside each hospital")
    ax.invert_yaxis()
    _save(fig, out, "fig7_sites")

    # 8 stability: per seed and per fold
    oof = r["oof"]
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    seeds = sorted(oof["seed"].unique())
    folds = sorted(oof["fold"].unique())
    for j, fold in enumerate(folds):
        vals = []
        for s in seeds:
            g = oof[(oof["seed"] == s) & (oof["fold"] == fold)]
            vals.append(roc_auc_score(g["target"], g["probability"]) if g["target"].nunique() == 2 else np.nan)
        ax.scatter([j] * len(vals), vals, color=DEV, s=22, alpha=0.8, lw=0,
                   label="One seed, one fold" if j == 0 else None)
    seed_aucs = [roc_auc_score(oof[oof["seed"] == s]["target"], oof[oof["seed"] == s]["probability"]) for s in seeds]
    for a in seed_aucs:
        ax.axhline(a, color=DEV, lw=0.8, alpha=0.5)
    ax.axhline(0.5, color=INK2, ls=":", lw=1, label="Chance")
    ax.set_xticks(range(len(folds)), [f.replace("_", " ") for f in folds])
    ax.set(ylim=(0, 1), ylabel="AUC", title=f"Stability (lines: whole-OOF AUC of each of {len(seeds)} seeds)")
    ax.legend(loc="lower right")
    _save(fig, out, "fig8_stability")

    # 9 learning curves
    h = r["history"]
    if h is not None:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.0, 2.8))
        def curve(axis, col_name, name, c, ls):
            if col_name in h:
                g = h.groupby("epoch")[col_name]
                mean, sd, n = g.mean(), g.std(), g.count()
                keep = n >= max(3, n.max() // 3)  # epochs most runs reached (early stopping ends runs)
                axis.plot(mean.index[keep], mean[keep], color=c, ls=ls, label=name)
                axis.fill_between(mean.index[keep], (mean - sd)[keep], (mean + sd)[keep], color=c, alpha=0.12, lw=0)
        for args in (("train_loss", "Training", INK, "-"), ("inner_loss", "Inner validation", DEV, "-"),
                     ("val_loss", "Reported fold", TEST, "--")):
            curve(ax, *args)
        for args in (("inner_auc", "Inner validation", DEV, "-"), ("val_auc", "Reported fold", TEST, "--")):
            curve(ax2, *args)
        ax.set(xlabel="Epoch", ylabel="Loss (weighted BCE)", title="Loss by epoch (mean ± SD, folds × seeds)")
        ax2.axhline(0.5, color=INK2, ls=":", lw=1)
        ax2.set(xlabel="Epoch", ylabel="AUC", title="AUC by epoch (mean ± SD, folds × seeds)")
        ax.legend(loc="upper right"); ax2.legend(loc="lower right")
        _save(fig, out, "fig9_learning_curves")

    # 11 test hospitals (forest plot), if tested
    if r["test"] is not None:
        t = r["test"]
        rows = []
        for site, g in t.groupby("site"):
            y, p = g["target"].to_numpy(), g["probability"].to_numpy()
            if y.min() != y.max():
                rows.append((site, len(g), int(y.sum()), roc_auc_score(y, p), bootstrap_auc_ci(y, p, n=1000)))
        rows.sort(key=lambda x: -x[1])
        fig, ax = plt.subplots(figsize=(4.0, 0.45 * (len(rows) + 1) + 0.8))
        for i, (_, _, _, a, ci) in enumerate(rows):
            ax.plot(ci, [i, i], color=TEST, lw=1.5)
            ax.plot(a, i, "o", color=TEST, ms=6)
        a_all, ci_all = roc_auc_score(t["target"], t["probability"]), bootstrap_auc_ci(t["target"], t["probability"])
        ax.plot(ci_all, [len(rows)] * 2, color=INK, lw=1.5)
        ax.plot(a_all, len(rows), "D", color=INK, ms=6)
        ax.set_yticks(range(len(rows) + 1), [f"Site {s} (n={n}, {k} MUT)" for s, n, k, *_ in rows] + ["All test patients"])
        ax.axvline(0.5, color=INK2, ls=":", lw=1)
        ax.set(xlim=(0, 1), xlabel="AUC (95% bootstrap CI)", title="Test: discrimination in each new hospital")
        ax.invert_yaxis()
        _save(fig, out, "fig11_test_sites")

    # 12 ROC of each development fold (seed-averaged probabilities)
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    grid = np.linspace(0, 1, 101)
    tprs = []
    for fold, g in dev.groupby("fold"):
        fpr, tpr, _ = roc_curve(g["target"], g["probability"])
        tprs.append(np.interp(grid, fpr, tpr))
        ax.plot(fpr, tpr, color=DEV, lw=0.8, alpha=0.45)
    mean_tpr = np.mean(tprs, axis=0)
    fold_aucs = [roc_auc_score(g["target"], g["probability"]) for _, g in dev.groupby("fold")]
    ax.plot(grid, mean_tpr, color=INK, lw=2, label=f"Mean of folds (AUC {np.mean(fold_aucs):.3f} ± {np.std(fold_aucs):.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, ls=":", lw=1)
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", title="ROC of each development fold")
    ax.legend(loc="lower right")
    _save(fig, out, "fig12_fold_roc")

    # 10 permutation null distribution (development)
    y, p = dev["target"].to_numpy(), dev["probability"].to_numpy()
    rng = np.random.default_rng(0)
    null = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(2000)])
    obs = roc_auc_score(y, p)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.hist(null, bins=40, color=GRID, edgecolor=INK2, lw=0.4, label="AUC with shuffled labels")
    ax.axvline(obs, color=DEV, lw=2, label=f"Observed AUC {obs:.3f}\np = {(np.sum(null >= obs) + 1) / 2001:.3f}")
    ax.set(xlabel="AUC", ylabel="Count", title="Permutation test (development)")
    ax.legend(loc="upper left")
    _save(fig, out, "fig10_permutation")

    stats = statistics(r, threshold)
    (out / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out / "statistics.md").write_text(statistics_markdown(stats), encoding="utf-8")
    return out
