"""Phase 2 Step 2:
  1. CPTAC + TITAN BRCA PIK3CA AUPRC & delta-AUPRC summary.
  2. Complete 110/110 non-hypermutator BH permutation null (runs the 2 missing BH pairs
     KIRC:BAP1 and SKCM:SRGAP3 and merges cleanly with reports/v04/permutation_null_pairs.csv).

Outputs:
  code/reports/v05_clean/auprc_cptac_brca_summary.csv
  code/reports/v05_clean/permutation_null_bh110.csv
  code/reports/v05_clean/permutation_null_bh110_summary.csv
  (and copied to paper/01_bulgular/)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import permutation_null_v04 as pn  # noqa: E402
import titan_pancancer as tp  # noqa: E402
from group_level_test import bh  # noqa: E402
from phase2_unified_445 import _ap_fast, fast_paired_delta_auc_and_auprc  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = tp.ROOT
OUT = ROOT / "reports" / "v05_clean"
PAPER_OUT = ROOT.parent / "paper" / "01_bulgular"


def bootstrap_ap_ci(y, s, n=2000, seed=0):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    obs = _ap_fast(y, s)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    Y = y[idx]
    ok = (Y.min(1) != Y.max(1))
    Y, idx = Y[ok], idx[ok]
    S_mat = s[idx]
    vals = np.fromiter((_ap_fast(Y[i], S_mat[i]) for i in range(len(Y))), dtype=float, count=len(Y))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return obs, float(lo), float(hi)


def compute_cptac_and_brca_auprc() -> pd.DataFrame:
    c = pd.read_csv(ROOT / "reports/cptac/cptac_patients.csv")
    y = c.t.values.astype(int)
    rows = []
    for col, label in [
        ("real", "CPTAC BRCA PIK3CA MIL (real)"),
        ("proxy_LumA", "CPTAC BRCA Luminal A proxy MIL"),
        ("ceiling", "CPTAC BRCA phenotype ceiling (TCGA fit)"),
        ("phen", "CPTAC BRCA phenotype model (TCGA fit)"),
        ("phen_plus_score", "CPTAC BRCA phenotype + MIL score (TCGA fit)"),
    ]:
        est, lo, hi = bootstrap_ap_ci(y, c[col].values, n=2000, seed=0)
        rows.append({
            "cohort": "CPTAC-BRCA (n=103, 37 mut)",
            "quantity": label,
            "metric": "AUPRC",
            "estimate": est,
            "ci_lo": lo,
            "ci_hi": hi,
        })

    (_, _, _), (dap_pr, lo_pr, hi_pr) = fast_paired_delta_auc_and_auprc(y, c.proxy_LumA.values, c.real.values, n=2000, seed=0)
    rows.append({
        "cohort": "CPTAC-BRCA (n=103, 37 mut)",
        "quantity": "CPTAC proxy_LumA - real MIL",
        "metric": "delta_AUPRC",
        "estimate": dap_pr,
        "ci_lo": lo_pr,
        "ci_hi": hi_pr,
    })

    (_, _, _), (dap_inc, lo_inc, hi_inc) = fast_paired_delta_auc_and_auprc(y, c.phen_plus_score.values, c.phen.values, n=2000, seed=0)
    rows.append({
        "cohort": "CPTAC-BRCA (n=103, 37 mut)",
        "quantity": "CPTAC phen_plus_score - phen",
        "metric": "delta_AUPRC",
        "estimate": dap_inc,
        "ci_lo": lo_inc,
        "ci_hi": hi_inc,
    })

    # Append TITAN BRCA PIK3CA from titan_nested_bh_445.csv if available
    t_path = OUT / "titan_nested_bh_445.csv"
    if t_path.exists():
        t = pd.read_csv(t_path)
        b = t[(t.cancer == "BRCA") & (t.gene == "PIK3CA")]
        if len(b) == 1:
            r = b.iloc[0]
            rows.extend([
                {
                    "cohort": f"TCGA-BRCA TITAN (n={int(r.n)}, {int(r.pos)} mut)",
                    "quantity": "TITAN image linear probe",
                    "metric": "AUPRC",
                    "estimate": float(r.auprc_img),
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                },
                {
                    "cohort": f"TCGA-BRCA TITAN (n={int(r.n)}, {int(r.pos)} mut)",
                    "quantity": "TITAN phenotype only (L2)",
                    "metric": "AUPRC",
                    "estimate": float(r.auprc_ph),
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                },
                {
                    "cohort": f"TCGA-BRCA TITAN (n={int(r.n)}, {int(r.pos)} mut)",
                    "quantity": "TITAN phenotype + nested image (L2)",
                    "metric": "AUPRC",
                    "estimate": float(r.auprc_comb),
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                },
                {
                    "cohort": f"TCGA-BRCA TITAN (n={int(r.n)}, {int(r.pos)} mut)",
                    "quantity": "TITAN nested delta_AUPRC (L2)",
                    "metric": "delta_AUPRC",
                    "estimate": float(r.delta_auprc),
                    "ci_lo": float(r.delta_auprc_lo),
                    "ci_hi": float(r.delta_auprc_hi),
                },
            ])

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "auprc_cptac_brca_summary.csv", index=False)
    shutil.copy2(OUT / "auprc_cptac_brca_summary.csv", PAPER_OUT / "auprc_cptac_brca_summary.csv")
    return df


def complete_permutation_null_bh110() -> tuple[pd.DataFrame, pd.DataFrame]:
    old = pd.read_csv(ROOT / "reports/v04/permutation_null_pairs.csv")
    ref_all = pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv")
    ref_all["se_auc"] = (ref_all.auc_hi - ref_all.auc_lo) / (2 * 1.96)
    ref_all["p_norm"] = np.nan_to_num(norm.sf((ref_all.auc - 0.5) / ref_all.se_auc.replace(0, np.nan)), nan=1.0)
    ref_all["q_bh"] = bh(ref_all.p_norm)
    nh = ref_all[(ref_all.q_bh < 0.05) & ref_all.inc.notna() & (~ref_all.hypermutator_cancer)].copy()
    assert len(nh) == 110, f"Expected 110 non-HM BH pairs, got {len(nh)}"

    have = set(zip(old.cancer, old.gene))
    missing = nh[~nh.apply(lambda r: (r.cancer, r.gene) in have, axis=1)].reset_index(drop=True)
    print(f"Existing permutation_null rows: {len(old)}; missing non-HM BH pairs: {list(zip(missing.cancer, missing.gene))}")

    new_rows = []
    if len(missing) > 0:
        v5 = __import__("pancancer_phenotypes_v5")
        E = tp.titan_patients()
        entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
        for extra in ("kather_extra", "chief_extra"):
            f = tp.v2.DATA / extra / "entrez.json"
            if f.exists():
                entrez = {**json.loads(f.read_text()), **entrez}

        jobs = []
        for idx_m, (code, sub) in enumerate(missing.groupby("cancer")):
            pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
            ph, sets = v5.phenotypes(code)
            seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
            ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
            Xi = E.loc[ph.index].values
            site = np.array([p[5:7] for p in ph.index])
            X = tp.v2.design(ph, sets["ext_plus"])
            cell = ph[sets["ext_plus"]].astype(str).agg("|".join, axis=1)
            n_cell = cell.map(cell.value_counts())
            cells = np.where(n_cell < pn.MIN_CELL, "rare", cell).astype(str)
            mutated = {}
            for f in (
                tp.v2.DATA / pc / "mutations.json",
                tp.v2.DATA / "kather_extra" / f"{pc}_mutations.json",
                tp.v2.DATA / "chief_extra" / f"{pc}_mutations.json",
            ):
                if f.exists():
                    for m in json.loads(f.read_text()):
                        if m["mutationType"] not in tp.SKIP_MUT:
                            mutated.setdefault(m["entrezGeneId"], set()).add(m["patientId"])
            for j, (_, r) in enumerate(sub.iterrows()):
                y = ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int)
                pair_idx = 108 + len(jobs)
                jobs.append((
                    pair_idx,
                    {"cancer": code, "gene": r.gene, "n": len(y), "pos": int(y.sum()), "observed_class": r["class"]},
                    y, Xi, X, site, cells,
                ))
        new_rows = Parallel(n_jobs=min(4, len(jobs)))(
            delayed(pn.one_pair)(i, m, y, Xi, X, s, c, 200) for i, m, y, Xi, X, s, c in jobs
        )

    merged = pd.concat([old, pd.DataFrame(new_rows)], ignore_index=True)
    # Filter strictly to the 110 non-HM BH pairs and sort
    bh_keys = set(zip(nh.cancer, nh.gene))
    merged = merged[merged.apply(lambda r: (r.cancer, r.gene) in bh_keys, axis=1)].sort_values(["cancer", "gene"]).reset_index(drop=True)
    assert len(merged) == 110, f"Expected 110 merged rows, got {len(merged)}"

    merged.to_csv(OUT / "permutation_null_bh110.csv", index=False)
    shutil.copy2(OUT / "permutation_null_bh110.csv", PAPER_OUT / "permutation_null_bh110.csv")

    summary = pd.DataFrame([{
        "pairs": len(merged),
        "perms_per_pair": int(merged.perms.iloc[0]),
        "false_beyond_overall": float(merged.false_beyond.mean()),
        "false_beyond_pairs_above_5pct": int((merged.false_beyond > 0.05).sum()),
        "false_beyond_max": float(merged.false_beyond.max()),
        "explains_overall": float(merged.explains.mean()),
        "indeterminate_overall": float(merged.indeterminate.mean()),
        "calibrated": bool(merged.false_beyond.mean() <= 0.05),
    }])
    summary.to_csv(OUT / "permutation_null_bh110_summary.csv", index=False)
    shutil.copy2(OUT / "permutation_null_bh110_summary.csv", PAPER_OUT / "permutation_null_bh110_summary.csv")
    return merged, summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    ap_df = compute_cptac_and_brca_auprc()
    print("=== CPTAC + TITAN BRCA AUPRC ===")
    print(ap_df.round(4).to_string(index=False))
    _, pn_sum = complete_permutation_null_bh110()
    print("\n=== PERMUTATION NULL BH 110 SUMMARY ===")
    print(pn_sum.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
