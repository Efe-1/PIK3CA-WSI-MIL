"""Request #14: do foundation-model benchmarks measure the mutation or the phenotype? (Neidlinger et al. 2025,
Nat Biomed Eng, 10.1038/s41551-025-01516-3)

    .venv\\Scripts\\python.exe scripts/analysis/benchmark_validity.py

Input : data/external/neidlinger2025/MOESM8.xlsx, sheet "ExtDataFig1A (AUROC)" - Extended Data Fig. 1A source data,
        mean AUROC per task x model (21 models, 31 tasks). A table, not read off a figure.
Pairs (fixed before results; mutation task <-> phenotype task of the SAME cohort):
        CPTAC BRCA PIK3CA <-> CPTAC BRCA PGR, CPTAC BRCA ESR1
        CPTAC CRC  BRAF/KRAS/PIK3CA <-> CPTAC CRC MSI, CPTAC CRC Sidedness
        DACHS CRC  BRAF/KRAS <-> DACHS CRC MSI, DACHS CRC CIMP, DACHS CRC Sidedness
        plus "phenotype composite" = mean of that cohort's phenotype tasks.
        LUAD mutations (CPTAC LUAD EGFR/KRAS/STK11/TP53): no phenotype task in the same cohort -> not testable.
Statistic: Spearman rho across models, 95% CI by bootstrap over models (2000).
        (3) R^2 of the mutation AUC on the phenotype composite (linear) and the residual SD vs raw SD across models.
        Sensitivity (not part of the rule): partial Spearman controlling for "general ability" = the model's mean AUC
        on all tasks of other cancers (rank-residual method).
Rule (pre-stated in #14): B-group mutations (breast PIK3CA, CRC BRAF/KRAS/PIK3CA): rho > 0.6 and lower CI > 0 ->
        "benchmark mutation success largely reflects phenotype recognition"; otherwise reported as weak.
Output: reports/benchmark/benchmark_validity.csv, benchmark_auc_table.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "benchmark"
PAIRS = {
    "CPTAC BRCA PIK3CA": ["CPTAC BRCA PGR", "CPTAC BRCA ESR1"],
    "CPTAC CRC BRAF": ["CPTAC CRC MSI", "CPTAC CRC Sidedness"],
    "CPTAC CRC KRAS": ["CPTAC CRC MSI", "CPTAC CRC Sidedness"],
    "CPTAC CRC PIK3CA": ["CPTAC CRC MSI", "CPTAC CRC Sidedness"],
    "DACHS CRC BRAF": ["DACHS CRC MSI", "DACHS CRC CIMP", "DACHS CRC Sidedness"],
    "DACHS CRC KRAS": ["DACHS CRC MSI", "DACHS CRC CIMP", "DACHS CRC Sidedness"],
}
CANCER = lambda task: "LUAD" if task.startswith("NSCLC") else task.split()[1]   # BRCA / CRC / STAD / LUAD


def load() -> pd.DataFrame:
    d = pd.read_excel(ROOT / "data/external/neidlinger2025/MOESM8.xlsx", sheet_name="ExtDataFig1A (AUROC)", header=2)
    d["Task"] = d["Task"].astype(str).str.strip()
    end = d.index[d["Task"].str.startswith("Extended Data")][0]
    d = d.loc[: end - 1]
    d = d[~d["Task"].str.startswith("---") & (d["Task"] != "nan")].set_index("Task").astype(float)
    d = d.loc[d.index.notna()]
    d.index = d.index.astype(str)
    return d.T   # rows = models, columns = tasks


def boot_rho(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 2 and len(set(y[i])) > 2:
            v.append(spearmanr(x[i], y[i])[0])
    return np.nanpercentile(v, [2.5, 97.5])


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return spearmanr(ex, ey)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = load()
    A.T.to_csv(OUT / "benchmark_auc_table.csv")
    print(f"{A.shape[0]} models x {A.shape[1]} tasks")
    rows = []
    for mut, phens in PAIRS.items():
        y = A[mut].values
        general = A[[t for t in A.columns if CANCER(t) != CANCER(mut)]].mean(axis=1).values
        comp = A[phens].mean(axis=1).values
        for ph, x in [(p, A[p].values) for p in phens] + [("composite: " + " + ".join(phens), comp)]:
            rho, p = spearmanr(x, y)
            lo, hi = boot_rho(x, y)
            b = np.polyfit(x, y, 1)
            resid = y - np.polyval(b, x)
            r2 = 1 - resid.var() / y.var()
            rows.append({"mutation_task": mut, "phenotype_task": ph, "models": len(y), "rho": rho, "rho_lo": lo,
                         "rho_hi": hi, "p": p, "r2_linear": r2, "sd_mut_auc": y.std(ddof=1),
                         "sd_resid": resid.std(ddof=1), "partial_rho_given_general": partial_spearman(x, y, general),
                         "rho_mut_vs_general": spearmanr(general, y)[0],
                         "rule_met": bool(rho > 0.6 and lo > 0)})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "benchmark_validity.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    sd_table(A)


K_FOLDS = 5  # Neidlinger 2025 Methods: "A 5-fold cross-validation approach was implemented"


def sd_table(A):
    """Between-model SD vs mean within-model SD (the sheet's second block: SD across folds) per task."""
    d = pd.read_excel(ROOT / "data/external/neidlinger2025/MOESM8.xlsx", sheet_name="ExtDataFig1A (AUROC)", header=2)
    d["Task"] = d["Task"].astype(str).str.strip()
    start = d.index[d["Task"].str.startswith("Extended Data")][0]
    S = d.loc[start + 2:].set_index("Task")
    tasks = sorted(set(PAIRS) | {p for v in PAIRS.values() for p in v})
    rows = [{"task": t, "kind": "mutation" if t in PAIRS else "phenotype", "between_sd": A[t].std(ddof=1),
             "within_sd": S.loc[t].astype(float).mean()} for t in tasks]
    T = pd.DataFrame(rows)
    # #19C: the sheet's SD block is "Standard Deviation of AUROC Scores" over the k = 5 fold models whose AUROCs
    # are averaged (paper: "average AUROC of the five folds"). The uncertainty of a model's MEAN is SD / sqrt(5);
    # that, not the SD itself, is what the between-model spread of the means must be compared with.
    T["k_folds"] = K_FOLDS
    T["within_se_of_mean"] = T.within_sd / np.sqrt(K_FOLDS)
    T["between_over_within_sd"] = T.between_sd / T.within_sd
    T["between_over_within_se"] = T.between_sd / T.within_se_of_mean
    T.to_csv(OUT / "benchmark_sd_table.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
