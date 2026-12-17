"""Request #18, comparison: linear probe (titan_pankanser_guncel.csv) vs MLP (reports/titan_mlp/titan_pancancer_v5.csv).

Both use the same pairs, folds, ceilings (checked: identical) and classification rule. The MLP table's image AUC
is the mean over 3 seeds of the AUC of the repeat-averaged OOF score; the linear table's image AUC is the mean of
the per-repeat AUCs (titan_pancancer.py). The paired MLP - linear difference uses the repeat-averaged linear score
(auc_lin, computed on the same folds in the MLP run).
Outputs (reports/titan_mlp/): mlp_vs_linear_classes.csv, mlp_vs_linear_changed.csv, mlp_group_level.csv,
mlp_minus_linear.csv -> paper/01_bulgular/mlp_duyarlilik*.csv
Conservative decision (request #18): a pair is "beyond phenotype" if the linear OR the MLP model says so.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_level_test import KNOWN, dl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
B = ROOT.parent / "paper" / "01_bulgular"
OUT = ROOT / "reports" / "titan_mlp"


def pool(d, n=2000, seed=0):
    d = d[d.inc.notna()].copy()
    d["se"] = (d.inc_hi - d.inc_lo) / (2 * 1.96)
    mu, se, tau, i2 = dl(d.inc.values, d.se.values)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("cancer")]
    vals = [dl(*(lambda s: (s.inc.values, s.se.values))(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])))[0]
            for _ in range(n)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"pairs": len(d), "pooled": mu, "ci_lo": mu - 1.96 * se, "ci_hi": mu + 1.96 * se,
            "cluster_lo": lo, "cluster_hi": hi, "I2": i2}


def main():
    lin = pd.read_csv(B / "titan_pankanser_guncel.csv")
    mlp = pd.read_csv(OUT / "titan_pancancer_v5.csv").rename(columns={"auc_lin": "auc_lin_repavg"})
    j = lin.merge(mlp, on=["cancer", "gene"], suffixes=("_lin", "_mlp"))
    j["hyp"] = j.hypermutator_cancer_lin
    j["known"] = [(c, g) in KNOWN for c, g in zip(j.cancer, j.gene)]
    j["class_conservative"] = np.where((j.class_lin == "beyond phenotype") | (j.class_mlp == "beyond phenotype"),
                                       "beyond phenotype", j.class_lin)
    rows = []
    for layer, mask_l, mask_m in [("all pairs", np.ones(len(j), bool), np.ones(len(j), bool)),
                                  ("image significant (each model's own)", j.significant_lin, j.significant_mlp),
                                  ("significant, non-hypermutator (each model's own)", j.significant_lin & ~j.hyp, j.significant_mlp & ~j.hyp),
                                  ("linear-significant, non-hypermutator (same 108 pairs)", j.significant_lin & ~j.hyp, j.significant_lin & ~j.hyp)]:
        for model, mask, col in [("linear", mask_l, "class_lin"), ("MLP", mask_m, "class_mlp"),
                                 ("conservative (linear OR MLP beyond)", mask_l | mask_m if "each" in layer else mask_l, "class_conservative")]:
            q = j[mask]
            cl = q[col].value_counts(normalize=True)
            gap = "gap_no_tmb_lin" if model == "linear" else "gap_no_tmb_mlp"
            rows.append({"layer": layer, "model": model, "pairs": len(q),
                         "phenotype_explains": cl.get("phenotype explains", 0), "indeterminate": cl.get("indeterminate", 0),
                         "beyond_phenotype": cl.get("beyond phenotype", 0), "n_beyond": int((q[col] == "beyond phenotype").sum()),
                         "not_above_ceiling_no_tmb": float((q[gap] <= 0.02).mean()) if model != "conservative (linear OR MLP beyond)" else np.nan})
    C = pd.DataFrame(rows)
    ch = j[(j.class_lin != j.class_mlp) & (j.significant_lin | j.significant_mlp)][
        ["cancer", "gene", "pos_lin", "hyp", "auc_lin", "auc_mlp", "ceil_ext_plus_lin", "inc_lin", "inc_lo_lin", "inc_hi_lin",
         "inc_mlp", "inc_lo_mlp", "inc_hi_mlp", "class_lin", "class_mlp", "significant_lin", "significant_mlp"]]
    G = []
    for name, d_lin, d_mlp in [
            ("significant, non-hypermutator (linear-significant set, 108)", j[j.significant_lin & ~j.hyp], None),
            ("  same, known appearance removed", j[j.significant_lin & ~j.hyp & ~j.known], None),
            ("significant, hypermutator (linear-significant set)", j[j.significant_lin & j.hyp], None),
            ("significant, non-hypermutator (MLP-significant set)", j[j.significant_mlp & ~j.hyp], None),
            ("  same, known appearance removed", j[j.significant_mlp & ~j.hyp & ~j.known], None),
            ("significant, hypermutator (MLP-significant set)", j[j.significant_mlp & j.hyp], None)]:
        for model in ("linear", "MLP"):
            s = "_lin" if model == "linear" else "_mlp"
            d = d_lin[["cancer", "inc" + s, "inc_lo" + s, "inc_hi" + s]].rename(columns=lambda c: c.replace(s, ""))
            G.append({"set": name, "model": model, **pool(d)})
    G = pd.DataFrame(G)
    j["d"] = j.mlp_minus_lin
    D = []
    for layer, mask in [("all pairs", np.ones(len(j), bool)), ("linear-significant", j.significant_lin),
                        ("linear-significant, non-hypermutator", j.significant_lin & ~j.hyp)]:
        q = j[mask]
        se = (q.mlp_minus_lin_hi - q.mlp_minus_lin_lo) / (2 * 1.96)
        mu, s_, tau, i2 = dl(q.d.values, se.values)
        D.append({"layer": layer, "pairs": len(q), "median_diff": q.d.median(), "mean_diff": q.d.mean(),
                  "pooled_DL": mu, "pooled_lo": mu - 1.96 * s_, "pooled_hi": mu + 1.96 * s_,
                  "share_MLP_better_CI": float((q.mlp_minus_lin_lo > 0).mean()),
                  "share_MLP_worse_CI": float((q.mlp_minus_lin_hi < 0).mean())})
    D = pd.DataFrame(D)
    OUT.mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / "mlp_vs_linear_classes.csv", index=False)
    ch.to_csv(OUT / "mlp_vs_linear_changed.csv", index=False)
    G.to_csv(OUT / "mlp_group_level.csv", index=False)
    D.to_csv(OUT / "mlp_minus_linear.csv", index=False)
    j[["cancer", "gene", "pos_lin", "hyp", "auc_lin", "auc_mlp", "auc_seeds", "mlp_minus_lin", "mlp_minus_lin_lo",
       "mlp_minus_lin_hi", "ceil_ext_plus_lin", "inc_lin", "inc_lo_lin", "inc_hi_lin", "inc_mlp", "inc_lo_mlp",
       "inc_hi_mlp", "significant_lin", "significant_mlp", "class_lin", "class_mlp", "class_conservative"]].to_csv(
        OUT / "mlp_vs_linear_pairs.csv", index=False)
    pd.set_option("display.width", 250)
    for name, T in [("classes", C), ("changed (significant in either)", ch), ("group level", G), ("MLP - linear", D)]:
        print(f"\n== {name}\n", T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
