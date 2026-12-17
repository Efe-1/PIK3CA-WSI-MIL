"""Request #17: group-level test - pooled incremental contribution of the image in "indeterminate" TITAN pairs.

    .venv\\Scripts\\python.exe scripts/analysis/group_level_test.py

Input : reports/titan/titan_pancancer_updated.csv (TITAN, v5 phenotypes where available; per pair: increment =
        AUC(phenotype + OOF image score) - AUC(phenotype), no-TMB phenotype, with paired-bootstrap 95% CI).
Pairs : image significant (AUC lower CI > 0.5), as in the request (440 pairs: 306 explains / 7 beyond / 127 indeterminate).
Method: per-pair SE = (CI upper - CI lower) / (2 x 1.96) (normal approximation of the bootstrap CI);
        DerSimonian-Laird random-effects pooled mean, 95% CI, tau, I^2.
        Sensitivity: pairs from the same cancer share patients -> cluster bootstrap over cancers (2000 resamples;
        resample cancers with replacement, re-pool with DL); percentile 95% CI.
Layers (fixed before results): hypermutator cancers (UCEC, COAD, READ, STAD) / non-hypermutator; and with
        "known-appearance" genes removed. Known-appearance list (until Science's biological classification arrives):
        THCA BRAF, LIHC CTNNB1, UVM GNA11, BRCA CDH1, and the LGG genes that travel with IDH status
        (TP53, ATRX, CIC, FUBP1, NOTCH1; IDH1/IDH2 are already removed as circular).
Caveat (stated in the report): the classes are defined by the same increment CI, so pooled values inside a class
        are conditional on the class; the unconditional pool over all significant pairs is reported as well.
Output: reports/titan/group_level_test.csv, group_level_positive_pairs.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "reports" / "titan"
KNOWN = {("THCA", "BRAF"), ("LIHC", "CTNNB1"), ("UVM", "GNA11"), ("BRCA", "CDH1")} | \
        {("LGG", g) for g in ("TP53", "ATRX", "CIC", "FUBP1", "NOTCH1")}


def dl(y, se):
    """DerSimonian-Laird random effects: pooled mean, se, tau, I2"""
    w = 1 / se ** 2
    fixed = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - fixed) ** 2)
    k = len(y)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2)
    mu = np.sum(ws * y) / np.sum(ws)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return mu, np.sqrt(1 / np.sum(ws)), np.sqrt(tau2), i2


def cluster_boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in d.groupby("cancer")]
    vals = []
    for _ in range(n):
        pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        s = pd.concat(pick)
        vals.append(dl(s.inc.values, s.se.values)[0])
    return np.percentile(vals, [2.5, 97.5])


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1)
    return out


def main():
    t = pd.read_csv(T / "titan_pancancer_updated.csv")
    t["se_auc"] = (t.auc_hi - t.auc_lo) / (2 * 1.96)
    t["p_norm"] = np.nan_to_num(norm.sf((t.auc - 0.5) / t.se_auc.replace(0, np.nan)), nan=1.0)
    t["q_bh"] = bh(t.p_norm)
    t = t[(t.q_bh < 0.05) & t.inc.notna()].copy()
    t["se"] = (t.inc_hi - t.inc_lo) / (2 * 1.96)
    t["known_appearance"] = [(c, g) in KNOWN for c, g in zip(t.cancer, t.gene)]
    print("significant pairs by class:", t["class"].value_counts().to_dict())
    rows = []
    classes = {"indeterminate": t[t["class"] == "indeterminate"], "beyond phenotype": t[t["class"] == "beyond phenotype"],
               "phenotype explains": t[t["class"] == "phenotype explains"], "all significant (unconditional)": t}
    for cname, c in classes.items():
        layers = {"all": c, "hypermutator cancers": c[c.hypermutator_cancer],
                  "non-hypermutator cancers": c[~c.hypermutator_cancer],
                  "known-appearance genes removed": c[~c.known_appearance],
                  "non-hypermutator, known-appearance removed": c[~c.hypermutator_cancer & ~c.known_appearance]}
        for lname, d in layers.items():
            if len(d) < 2:
                rows.append({"class": cname, "layer": lname, "pairs": len(d)}); continue
            mu, se, tau, i2 = dl(d.inc.values, d.se.values)
            lo_b, hi_b = cluster_boot(d) if d.cancer.nunique() >= 3 else (np.nan, np.nan)
            rows.append({"class": cname, "layer": lname, "pairs": len(d), "cancers": d.cancer.nunique(),
                         "pooled_increment": mu, "ci_lo": mu - 1.96 * se, "ci_hi": mu + 1.96 * se,
                         "tau": tau, "I2": i2, "cluster_boot_lo": lo_b, "cluster_boot_hi": hi_b,
                         "median_increment": d.inc.median()})
    R = pd.DataFrame(rows)
    R.to_csv(T / "group_level_test_v04_bh.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    pos = t[(t["class"] == "indeterminate") & (t.inc_lo > 0)].sort_values("inc", ascending=False)
    cols = ["cancer", "gene", "pos", "n", "auc", "auc_lo", "ceil_ext_plus", "ceil_with_tmb", "inc", "inc_lo", "inc_hi",
            "hypermutator_cancer", "known_appearance", "proxy_best", "proxy_best_auc"]
    pos[cols].to_csv(T / "group_level_positive_pairs_v04_bh.csv", index=False)
    print(f"\nindeterminate pairs with increment lower CI > 0: {len(pos)}")
    print(pos[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
