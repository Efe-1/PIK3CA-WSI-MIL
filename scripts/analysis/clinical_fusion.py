"""Clinical fusion: does the image add information beyond the routine pathology report?

    python scripts/analysis/clinical_fusion.py [--run runs/tcga/main/<run>]

Three logistic-regression models on the same patients:
  clinical only     routine variables known at diagnosis: age, ER / PR / HER2 by IHC, histological type, pT stage
                    (PAM50 subtype is NOT used: it comes from RNA sequencing and is not routine)
  image only        logit of the MIL model probability (development: out-of-fold; test: ensemble of all models)
  clinical + image  both ("late fusion": the MIL model is not retrained)
Missing clinical values are kept as their own category ("missing"), so no patient is dropped.
Development: the same 5 folds (fit on 4, predict the 5th). Test: fit on all development patients, predict test.
Comparisons: paired bootstrap ΔAUC on the same patients.
Output: reports/tcga_clinical_fusion/ (f1_roc.png, f2_forest.png, f3_coefficients.png, summary.md/json)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.data import load_labels, load_split, resolve_data  # noqa: E402
from pik3ca_wsi_mil.metrics import bootstrap_auc_ci, paired_delta_auc  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
OUT = ROOT / "reports" / "tcga_clinical_fusion"
CATEGORICAL = {"ER_STATUS_BY_IHC": "ER", "PR_STATUS_BY_IHC": "PR", "IHC_HER2": "HER2",
               "HISTOLOGICAL_DIAGNOSIS": "histology", "AJCC_TUMOR_PATHOLOGIC_PT": "pT"}
MODELS = ["clinical only", "image only", "clinical + image"]
COLORS = {"clinical only": "#C44E52", "image only": "#4C72B0", "clinical + image": "#55A868"}


def clinical_table(data_dir: Path) -> pd.DataFrame:
    rows = json.loads((data_dir / "clinical" / "brca_tcga_PATIENT.json").read_text(encoding="utf-8"))
    keep = set(CATEGORICAL) | {"AGE"}
    df = pd.DataFrame([r for r in rows if r["clinicalAttributeId"] in keep])
    df = df.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
    out = pd.DataFrame(index=df.index)
    out["age"] = pd.to_numeric(df.get("AGE"), errors="coerce")
    for col, name in CATEGORICAL.items():
        v = df[col].fillna("missing").astype(str)
        v = v.where(~v.str.startswith("["), "missing")          # [Not Available], [Unknown] ...
        if name == "pT":
            v = v.str[:2].where(v != "missing", "missing")       # T1c -> T1
        if name == "histology":
            v = v.replace({"Infiltrating Ductal Carcinoma": "ductal", "Infiltrating Lobular Carcinoma": "lobular",
                           "Mixed Histology (please specify)": "mixed"})
        if name in ("ER", "PR", "HER2"):
            v = v.where(v.isin(["Positive", "Negative", "missing"]), "equivocal/other")
        out[name] = v
    return out


def design(clin: pd.DataFrame, ids: list[str], ref: pd.DataFrame) -> np.ndarray:
    """One-hot clinical matrix; categories and the age median come from the development patients (ref)."""
    c = clin.reindex(ids)
    cols = [c["age"].fillna(ref["age"].median()).to_numpy()[:, None]]
    for name in CATEGORICAL.values():
        counts = ref[name].fillna("missing").value_counts()
        levels = [lv for lv, n in counts.items() if n >= 10][1:]    # drop the most common (reference) level
        v = c[name].fillna("missing")
        cols.append(np.stack([(v == lv).to_numpy() for lv in levels], 1).astype(float))
    return np.hstack(cols)


def feature_names(ref: pd.DataFrame) -> list[str]:
    names = ["age (years)"]
    for name in CATEGORICAL.values():
        counts = ref[name].fillna("missing").value_counts()
        levels = [lv for lv, n in counts.items() if n >= 10]
        names += [f"{name}: {lv} (vs {levels[0]})" for lv in levels[1:]]
    return names


def lr():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 2, 13).tolist(), cv=5,
                                                                scoring="roc_auc", class_weight="balanced",
                                                                max_iter=5000))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


def auc_ci(y, p):
    lo, hi = bootstrap_auc_ci(y, p, n=2000)
    return float(roc_auc_score(y, p)), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    run = Path(args.run) if args.run else sorted((ROOT / "runs" / "tcga" / "main").glob("*_tcga_phikon"))[-1]
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    data_dir, _ = resolve_data(cfg)
    labels, split = load_labels(data_dir), load_split(data_dir, cfg.get("split"))
    clin = clinical_table(data_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    oof = pd.read_csv(run / "oof_predictions.csv").groupby("patient_id").agg(
        target=("target", "first"), fold=("fold", "first"), probability=("probability", "mean"))
    test_csv = sorted(run.glob("eval_test_*/predictions.csv"))[-1]
    test = pd.read_csv(test_csv).set_index("patient_id")
    test["target"] = (test["true"] == "MUT").astype(int)

    dev_ids = list(oof.index)
    ref = clin.reindex(dev_ids)
    y_dev, fold = oof["target"].to_numpy(), oof["fold"].to_numpy()
    X_dev = {"clinical only": design(clin, dev_ids, ref), "image only": logit(oof["probability"])}
    X_dev["clinical + image"] = np.hstack([X_dev["clinical only"], X_dev["image only"]])
    test_ids = list(test.index)
    y_test = test["target"].to_numpy()
    X_test = {"clinical only": design(clin, test_ids, ref), "image only": logit(test["probability"])}
    X_test["clinical + image"] = np.hstack([X_test["clinical only"], X_test["image only"]])

    pred = {"development": {}, "test": {}}
    for m in MODELS:
        p = np.zeros(len(y_dev))
        for k in sorted(set(fold)):
            tr, te = fold != k, fold == k
            p[te] = lr().fit(X_dev[m][tr], y_dev[tr]).predict_proba(X_dev[m][te])[:, 1]
        pred["development"][m] = p
        pred["test"][m] = lr().fit(X_dev[m], y_dev).predict_proba(X_test[m])[:, 1]
    ys = {"development": y_dev, "test": y_test}

    summary = {"run": str(run.relative_to(ROOT)), "n_development": len(y_dev), "n_test": len(y_test),
               "missing_share": {n: float((ref[n] == "missing").mean()) for n in CATEGORICAL.values()}}
    for part in ("development", "test"):
        y = ys[part]
        summary[part] = {m: dict(zip(("auc", "ci_low", "ci_high"), auc_ci(y, pred[part][m]))) for m in MODELS}
        summary[part]["delta_combined_vs_clinical"] = paired_delta_auc(y, pred[part]["clinical + image"],
                                                                       pred[part]["clinical only"])
        summary[part]["delta_combined_vs_image"] = paired_delta_auc(y, pred[part]["clinical + image"],
                                                                    pred[part]["image only"])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # f1: ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, part in zip(axes, ("development", "test")):
        for m in MODELS:
            fpr, tpr, _ = roc_curve(ys[part], pred[part][m])
            s = summary[part][m]
            ax.plot(fpr, tpr, c=COLORS[m], label=f"{m}: {s['auc']:.3f} ({s['ci_low']:.2f}–{s['ci_high']:.2f})")
        ax.plot([0, 1], [0, 1], ls=":", c="gray")
        title = (f"Development, out-of-fold (n={len(y_dev)})" if part == "development"
                 else f"Site-disjoint test (n={len(y_test)})")
        ax.set(xlabel="1 − specificity", ylabel="sensitivity", title=title, aspect="equal")
        ax.legend(fontsize=7, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "f1_roc.png", dpi=300); plt.close(fig)

    # f2: paired ΔAUC forest
    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    rows = []
    for part in ("development", "test"):
        for key, name in (("delta_combined_vs_clinical", "combined − clinical"),
                          ("delta_combined_vs_image", "combined − image")):
            d = summary[part][key]
            rows.append((f"{part}: {name}", d["delta"], *d["ci95"], d["p"]))
    for i, (name, d, lo, hi, p) in enumerate(rows):
        ax.plot([lo, hi], [i, i], c="#4C72B0"); ax.plot(d, i, "o", c="#4C72B0")
        ax.text(hi + 0.005, i, f"{d:+.3f}  p={p:.3f}", va="center", fontsize=7)
    ax.axvline(0, ls=":", c="gray"); ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("paired ΔAUC (95% bootstrap CI)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Does the image add to the clinical variables?")
    fig.tight_layout(); fig.savefig(OUT / "f2_delta_auc.png", dpi=300); plt.close(fig)

    # f3: coefficients of the combined model fitted on all development patients (standardized => comparable)
    model = lr().fit(X_dev["clinical + image"], y_dev)
    coef = model[-1].coef_[0]
    names = feature_names(ref) + ["image model (logit p)"]
    order = np.argsort(np.abs(coef))
    fig, ax = plt.subplots(figsize=(6.5, 0.25 * len(names) + 1))
    ax.barh(np.array(names)[order], coef[order], color=["#55A868" if c > 0 else "#C44E52" for c in coef[order]])
    ax.axvline(0, c="gray", lw=0.8); ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("standardized log-odds coefficient (green = more MUT)")
    ax.set_title("Combined model: weight of each variable"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "f3_coefficients.png", dpi=300); plt.close(fig)
    summary["coefficients"] = dict(zip(names, map(float, coef)))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    lines = ["# Clinical fusion", "", f"Run: `{summary['run']}`", "",
             "| Model | Development AUC (95% CI) | Test AUC (95% CI) |", "|---|---|---|"]
    for m in MODELS:
        d, t = summary["development"][m], summary["test"][m]
        lines.append(f"| {m} | {d['auc']:.3f} ({d['ci_low']:.3f}–{d['ci_high']:.3f}) | "
                     f"{t['auc']:.3f} ({t['ci_low']:.3f}–{t['ci_high']:.3f}) |")
    lines += ["", "| Paired ΔAUC | Development | Test |", "|---|---|---|"]
    for key, name in (("delta_combined_vs_clinical", "combined − clinical"),
                      ("delta_combined_vs_image", "combined − image")):
        cells = [f"{summary[p][key]['delta']:+.3f} ({summary[p][key]['ci95'][0]:+.3f}…{summary[p][key]['ci95'][1]:+.3f}),"
                 f" p={summary[p][key]['p']:.3f}" for p in ("development", "test")]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
