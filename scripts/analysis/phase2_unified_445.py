"""Phase 2 Unified Pipeline: Clean leak-free nested BH (445 pairs) + 4-model flexible
phenotype reference (L2, ElasticNet, HGB, ExtraTrees) + vectorized dAUROC & dAUPRC
+ group-level DerSimonian-Laird meta-analysis.

Usage:
  python scripts/analysis/phase2_unified_445.py --selftest
  python scripts/analysis/phase2_unified_445.py --only BRCA:PIK3CA
  python scripts/analysis/phase2_unified_445.py --jobs 8
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import itertools
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, norm, rankdata
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import titan_pancancer as tp  # noqa: E402
from group_level_test import KNOWN, bh, cluster_boot, dl  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = tp.ROOT
OUT = ROOT / "reports" / "v05_clean"
PAPER_OUT = ROOT.parent / "paper" / "01_bulgular"
NB = 1000

GRID_ENET = None
GRID_HGB = None


def _limit_threads():
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:
        from contextlib import nullcontext
        return nullcontext()


def _auc_rows(Y: np.ndarray, S: np.ndarray) -> np.ndarray:
    r = rankdata(S, axis=1)
    npos = Y.sum(1)
    nneg = Y.shape[1] - npos
    return (np.where(Y == 1, r, 0.0).sum(1) - npos * (npos + 1) / 2.0) / (npos * nneg)


def _ap_fast(y: np.ndarray, s: np.ndarray) -> float:
    o = np.argsort(-s, kind="mergesort")
    ys = y[o]
    ss = s[o]
    tp_c = np.cumsum(ys)
    distinct = np.flatnonzero(np.diff(ss))
    ends = np.r_[distinct, len(ss) - 1]
    tp_d = tp_c[ends]
    prev_tp = np.r_[0, tp_d[:-1]]
    prec = tp_d / (ends + 1)
    return float(np.sum((tp_d - prev_tp) * prec) / tp_d[-1])


def fast_paired_delta_auc_and_auprc(y, comb, base, n=NB, seed=0):
    y = np.asarray(y, dtype=int)
    comb = np.asarray(comb, dtype=float)
    base = np.asarray(base, dtype=float)

    obs_auc = float(roc_auc_score(y, comb) - roc_auc_score(y, base))
    obs_ap = float(average_precision_score(y, comb) - average_precision_score(y, base))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n, len(y)))
    Y = y[idx]
    ok = (Y.min(1) != Y.max(1))
    Y, idx = Y[ok], idx[ok]

    d_auc = _auc_rows(Y, comb[idx]) - _auc_rows(Y, base[idx])
    lo_auc, hi_auc = np.percentile(d_auc, [2.5, 97.5])

    C_mat = comb[idx]
    B_mat = base[idx]
    d_ap = np.fromiter(
        (_ap_fast(Y[i], C_mat[i]) - _ap_fast(Y[i], B_mat[i]) for i in range(len(Y))),
        dtype=float,
        count=len(Y),
    )
    lo_ap, hi_ap = np.percentile(d_ap, [2.5, 97.5])

    return (obs_auc, float(lo_auc), float(hi_auc)), (obs_ap, float(lo_ap), float(hi_ap))


def _inner_img_splits(Xi_tr, y_tr, site_tr, r):
    n_sites = len(np.unique(site_tr))
    for k in range(min(tp.n_folds(site_tr), n_sites), 1, -1):
        cand = list(StratifiedGroupKFold(k, shuffle=True, random_state=r).split(Xi_tr, y_tr, site_tr))
        if all(len(np.unique(y_tr[itr])) == 2 for itr, _ in cand):
            return cand, False
    return list(StratifiedKFold(3, shuffle=True, random_state=r).split(Xi_tr, y_tr)), True


def make_model(kind: str):
    if kind == "l2":
        return LogisticRegression(C=0.3, max_iter=3000)
    if kind == "enet":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="elasticnet", solver="saga", C=0.3, l1_ratio=0.5, max_iter=1500, tol=1e-3),
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=0,
        )
    if kind == "et":
        return ExtraTreesClassifier(n_estimators=100, max_depth=8, min_samples_leaf=5, max_features="sqrt", random_state=0, n_jobs=1)
    raise ValueError(kind)


def fit_pred(kind: str, X_tr, y_tr, X_te):
    return make_model(kind).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def classify(auc, ref, lo, hi):
    if np.isnan(hi) or np.isnan(ref):
        return "not computable"
    if auc - ref <= 0.02 and hi < 0.03:
        return "phenotype explains"
    if lo > 0.02:
        return "beyond phenotype"
    return "indeterminate"


def run_pair(code, gene, y, Xi, Xa, Xp, site, meta, timing_detail=False):
    t_start = time.time()
    with _limit_threads():
        splits = tp.folds_for(y, site)

        t0 = time.time()
        img_outer = [tp.oof(tp.img_model, Xi, y, sp) for sp in splits]
        s_img = np.mean(img_outer, axis=0)
        auc_check = float(np.mean([roc_auc_score(y, s) for s in img_outer]))
        p_mwu = float(mannwhitneyu(s_img[y == 1], s_img[y == 0], alternative="greater").pvalue)
        auprc_img = float(average_precision_score(y, s_img))

        nested_img = []
        fallback_used = False
        for r, sp in enumerate(splits):
            fold_scores = []
            for tr, te in sp:
                inner_sp, fb = _inner_img_splits(Xi[tr], y[tr], site[tr], r)
                fallback_used = fallback_used or fb
                inner = np.zeros(len(tr))
                for itr, ite in inner_sp:
                    inner[ite] = tp.img_model().fit(Xi[tr][itr], y[tr][itr]).predict_proba(Xi[tr][ite])[:, 1]
                te_img = tp.img_model().fit(Xi[tr], y[tr]).predict_proba(Xi[te])[:, 1]
                fold_scores.append((tr, te, (inner - 0.5) * 4.0, (te_img - 0.5) * 4.0))
            nested_img.append(fold_scores)
        t_img_nested = time.time() - t0

        row = {
            **meta,
            "auc_check": auc_check,
            "p_mwu": p_mwu,
            "auprc_img": auprc_img,
            "inner_fallback": fallback_used,
        }

        t_models = {}
        t_boot_total = 0.0
        for kind in ("l2", "enet", "hgb", "et"):
            tm0 = time.time()
            X = Xa if kind == "l2" else Xp
            base_reps, comb_reps = [], []
            for r, sp in enumerate(splits):
                sb = np.zeros(len(y))
                sc = np.zeros(len(y))
                for (tr, te), (_, _, in_sc, te_sc) in zip(sp, nested_img[r]):
                    sb[te] = fit_pred(kind, X[tr], y[tr], X[te])
                    Xtr_c = np.column_stack([X[tr], in_sc])
                    Xte_c = np.column_stack([X[te], te_sc])
                    sc[te] = fit_pred(kind, Xtr_c, y[tr], Xte_c)
                base_reps.append(sb)
                comb_reps.append(sc)
            b_oof = np.mean(base_reps, axis=0)
            c_oof = np.mean(comb_reps, axis=0)
            ref_auc = float(np.mean([roc_auc_score(y, s) for s in base_reps]))
            t_models[kind] = time.time() - tm0

            tb0 = time.time()
            (inc, lo, hi), (dap, dap_lo, dap_hi) = fast_paired_delta_auc_and_auprc(y, c_oof, b_oof, n=NB, seed=0)
            t_boot_total += time.time() - tb0

            if kind == "l2":
                row["auprc_ph_l2"] = float(average_precision_score(y, b_oof))
                row["auprc_comb_l2"] = float(average_precision_score(y, c_oof))

            row[f"ref_{kind}"] = ref_auc
            row[f"inc_{kind}"] = inc
            row[f"inc_lo_{kind}"] = lo
            row[f"inc_hi_{kind}"] = hi
            row[f"dap_{kind}"] = dap
            row[f"dap_lo_{kind}"] = dap_lo
            row[f"dap_hi_{kind}"] = dap_hi
            row[f"class_{kind}"] = classify(meta["auc"], ref_auc, lo, hi)

        best_kind = max(("l2", "enet", "hgb", "et"), key=lambda k: row[f"ref_{k}"])
        row["best_ref_model"] = best_kind
        row["ref_best"] = row[f"ref_{best_kind}"]
        row["inc_best"] = row[f"inc_{best_kind}"]
        row["inc_lo_best"] = row[f"inc_lo_{best_kind}"]
        row["inc_hi_best"] = row[f"inc_hi_{best_kind}"]
        row["class_best"] = row[f"class_{best_kind}"]
        row["seconds"] = round(time.time() - t_start, 2)

        if timing_detail:
            print(
                f"[TIMING {code}:{gene}] total={row['seconds']:.2f}s | "
                f"img_nested={t_img_nested:.2f}s l2={t_models['l2']:.2f}s "
                f"enet={t_models['enet']:.2f}s hgb={t_models['hgb']:.2f}s "
                f"et={t_models['et']:.2f}s boot={t_boot_total:.2f}s",
                flush=True,
            )
    return row


def selftest():
    rng = np.random.default_rng(5)
    for n in (80, 400, 1023):
        y = (rng.random(n) < 0.25).astype(int)
        s1 = rng.random(n) + 0.3 * y
        s2 = np.round(rng.random(n), 1)  # heavy ties like one-hot L2 LR
        s2[:20] = 0.5
        ref_auc = tp.paired_delta_auc(y, s1, s2, n=1000, seed=0)
        (obs_a, lo_a, hi_a), (obs_ap, lo_ap, hi_ap) = fast_paired_delta_auc_and_auprc(y, s1, s2, n=1000, seed=0)
        assert np.isclose(obs_a, ref_auc["delta"], atol=1e-12)
        assert np.allclose([lo_a, hi_a], ref_auc["ci95"], atol=1e-12)
        # Check ap_fast vs sklearn average_precision_score on tied vectors
        assert np.isclose(_ap_fast(y, s1), average_precision_score(y, s1), atol=1e-12)
        assert np.isclose(_ap_fast(y, s2), average_precision_score(y, s2), atol=1e-12)
        # Check 50 bootstrap rows directly against sklearn
        rng2 = np.random.default_rng(123)
        for _ in range(50):
            idx = rng2.integers(0, n, n)
            if y[idx].min() != y[idx].max():
                assert np.isclose(_ap_fast(y[idx], s2[idx]), average_precision_score(y[idx], s2[idx]), atol=1e-12)
    print("SELFTEST_OK: vectorized dAUROC and tie-aware dAUPRC match sklearn to 1e-12")


def run_group_level(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = df.copy()
    t["inc"] = t["inc_nested"]
    t["inc_lo"] = t["inc_nested_lo"]
    t["inc_hi"] = t["inc_nested_hi"]
    t["se"] = (t.inc_hi - t.inc_lo) / (2 * 1.96)
    t["known_appearance"] = [(c, g) in KNOWN for c, g in zip(t.cancer, t.gene)]
    rows = []
    classes = {
        "indeterminate": t[t["class_nested"] == "indeterminate"],
        "beyond phenotype": t[t["class_nested"] == "beyond phenotype"],
        "phenotype explains": t[t["class_nested"] == "phenotype explains"],
        "all significant (unconditional)": t,
    }
    for cname, c in classes.items():
        layers = {
            "all": c,
            "hypermutator cancers": c[c.hypermutator_cancer],
            "non-hypermutator cancers": c[~c.hypermutator_cancer],
            "known-appearance genes removed": c[~c.known_appearance],
            "non-hypermutator, known-appearance removed": c[~c.hypermutator_cancer & ~c.known_appearance],
        }
        for lname, d in layers.items():
            if len(d) < 2:
                rows.append({"class": cname, "layer": lname, "pairs": len(d)})
                continue
            mu, se, tau, i2 = dl(d.inc.values, d.se.values)
            lo_b, hi_b = cluster_boot(d) if d.cancer.nunique() >= 3 else (np.nan, np.nan)
            rows.append({
                "class": cname,
                "layer": lname,
                "pairs": len(d),
                "cancers": d.cancer.nunique(),
                "pooled_increment": mu,
                "ci_lo": mu - 1.96 * se,
                "ci_hi": mu + 1.96 * se,
                "tau": tau,
                "I2": i2,
                "cluster_boot_lo": lo_b,
                "cluster_boot_hi": hi_b,
                "median_increment": d.inc.median(),
            })
    pos = t[(t["class_nested"] == "indeterminate") & (t.inc_lo > 0)].sort_values("inc", ascending=False)
    cols = [
        "cancer", "gene", "pos", "n", "auc", "auc_lo", "ceil_ext_plus", "ceil_with_tmb",
        "inc_nested", "inc_nested_lo", "inc_nested_hi", "delta_auprc",
        "hypermutator_cancer", "known_appearance", "proxy_best", "proxy_best_auc",
    ]
    return pd.DataFrame(rows), pos[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=min(12, max(2, (os.cpu_count() or 12) - 2)))
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)

    ref_all = pd.read_csv(ROOT / "reports/titan/titan_pancancer_updated.csv")
    ref_all["se_auc"] = (ref_all.auc_hi - ref_all.auc_lo) / (2 * 1.96)
    ref_all["p_norm"] = np.nan_to_num(norm.sf((ref_all.auc - 0.5) / ref_all.se_auc.replace(0, np.nan)), nan=1.0)
    ref_all["q_bh"] = bh(ref_all.p_norm)
    tgt = ref_all[(ref_all.q_bh < 0.05) & ref_all.inc.notna()].copy().reset_index(drop=True)
    if args.only:
        c, g = args.only.split(":")
        tgt = tgt[(tgt.cancer == c) & (tgt.gene == g)]
        if tgt.empty:
            raise SystemExit(f"Pair not found in BH 445 set: {args.only}")
    else:
        print(f"BH q<0.05 pairs: {len(tgt)} (non-HM: {(~tgt.hypermutator_cancer).sum()}, HM: {tgt.hypermutator_cancer.sum()})")

    v5 = __import__("pancancer_phenotypes_v5")
    E = tp.titan_patients()
    entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = tp.v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}

    t_all = time.time()
    ckpt = OUT / ("flexref_titan_bh_445" + ("_" + args.only.replace(":", "_") if args.only else "") + ".csv")
    if args.postprocess_only:
        df = pd.read_csv(ckpt)
        rows = df.to_dict("records")
    else:
        rows = []
        done_keys = set()
        if args.resume and ckpt.exists() and not args.only:
            prev = pd.read_csv(ckpt)
            rows = prev.to_dict("records")
            done_keys = set(zip(prev.cancer, prev.gene))
            print(f"Resuming from checkpoint: {len(rows)} pairs already done")
        n_jobs = 1 if args.only else args.jobs
        with Parallel(n_jobs=n_jobs) as pool:
            for code, sub in tgt.groupby("cancer"):
                sub_todo = sub[~sub.apply(lambda r: (code, r.gene) in done_keys, axis=1)]
                if sub_todo.empty:
                    continue
                t0 = time.time()
                pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
                ph, sets = v5.phenotypes(code)
                seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
                ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
                Xi = E.loc[ph.index].values
                site = np.array([p[5:7] for p in ph.index])
                Xa = tp.v2.design(ph, sets["ext_plus"])
                Xp = pd.concat([pd.get_dummies(ph[c], prefix=c, dtype=float) for c in sets["ext_plus"]], axis=1).values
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

                jobs_ = []
                for _, r in sub_todo.iterrows():
                    y = ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int)
                    meta = {
                        "cancer": code,
                        "gene": r.gene,
                        "n": int(len(y)),
                        "pos": int(y.sum()),
                        "auc": float(r.auc),
                        "auc_lo": float(r.auc_lo),
                        "auc_hi": float(r.auc_hi),
                        "ceil_ext_plus": float(r.ceil_ext_plus),
                        "hypermutator_cancer": bool(r.hypermutator_cancer),
                        "q_bh": float(r.q_bh),
                    }
                    jobs_.append((r.gene, y, meta))

                res = pool(
                    delayed(run_pair)(code, g, y, Xi, Xa, Xp, site, m, timing_detail=bool(args.only))
                    for g, y, m in jobs_
                )
                rows.extend(res)
                pd.DataFrame(rows).to_csv(ckpt, index=False)
                print(f"{code:5s} pairs={len(jobs_):3d} {time.time() - t0:6.1f} s  (total={len(rows)}/445)", flush=True)

        df = pd.DataFrame(rows)
    if args.only:
        print(df.T.to_string())
        return

    shutil.copy2(ckpt, PAPER_OUT / "flexref_titan_bh_445.csv")

    # Build master titan_nested_bh_445.csv merged with ref_all metadata
    master_cols = df.rename(columns={
        "inc_l2": "inc_nested",
        "inc_lo_l2": "inc_nested_lo",
        "inc_hi_l2": "inc_nested_hi",
        "class_l2": "class_nested",
        "auprc_ph_l2": "auprc_ph",
        "auprc_comb_l2": "auprc_comb",
        "dap_l2": "delta_auprc",
        "dap_lo_l2": "delta_auprc_lo",
        "dap_hi_l2": "delta_auprc_hi",
    })
    add_cols = [
        "cancer", "gene", "auc_check", "p_mwu", "inc_nested", "inc_nested_lo", "inc_nested_hi", "class_nested",
        "auprc_img", "auprc_ph", "auprc_comb", "delta_auprc", "delta_auprc_lo", "delta_auprc_hi",
        "ref_l2", "ref_enet", "ref_hgb", "ref_et", "best_ref_model", "ref_best", "inc_best", "class_best",
        "inner_fallback",
    ]
    merged = tgt.merge(master_cols[add_cols], on=["cancer", "gene"], how="inner")
    assert len(merged) == 445, f"Expected 445 rows, got {len(merged)}"
    max_auc_diff = (merged.auc - merged.auc_check).abs().max()
    print(f"Max |auc - auc_check| = {max_auc_diff:.2e}")

    all_p_mwu = ref_all[["cancer", "gene", "p_norm"]].merge(merged[["cancer", "gene", "p_mwu"]], on=["cancer", "gene"], how="left")
    all_p_mwu["p_comb"] = all_p_mwu["p_mwu"].fillna(all_p_mwu["p_norm"])
    all_p_mwu["q_bh_mwu"] = bh(all_p_mwu["p_comb"].values)
    merged = merged.merge(all_p_mwu[["cancer", "gene", "q_bh_mwu"]], on=["cancer", "gene"], how="left")

    merged.to_csv(OUT / "titan_nested_bh_445.csv", index=False)
    shutil.copy2(OUT / "titan_nested_bh_445.csv", PAPER_OUT / "titan_nested_bh_445.csv")

    # Nested BH summary
    srows = []
    for lname, q in {
        "all BH-significant (q<0.05)": merged,
        "hypermutator BH-significant": merged[merged.hypermutator_cancer],
        "non-hypermutator BH-significant": merged[~merged.hypermutator_cancer],
    }.items():
        for mn in (20, 50):
            qq = q[q.pos >= mn]
            vc = qq["class_nested"].value_counts()
            n = len(qq)
            srows.append({
                "layer": lname,
                "min_mutants": mn,
                "pairs": n,
                "n_explains": int(vc.get("phenotype explains", 0)),
                "n_indeterminate": int(vc.get("indeterminate", 0)),
                "n_beyond": int(vc.get("beyond phenotype", 0)),
                "pct_explains": 100 * vc.get("phenotype explains", 0) / n if n else np.nan,
                "pct_indeterminate": 100 * vc.get("indeterminate", 0) / n if n else np.nan,
                "pct_beyond": 100 * vc.get("beyond phenotype", 0) / n if n else np.nan,
                "pct_not_above_ceil_no_tmb": 100 * (qq.gap_no_tmb <= 0.02).mean() if n else np.nan,
                "pct_not_above_ceil_with_tmb": 100 * (qq.gap_tmb <= 0.02).mean() if n else np.nan,
                "median_inc_nested": qq.inc_nested.median() if n else np.nan,
                "median_delta_auprc": qq.delta_auprc.median() if n else np.nan,
            })
    sdf = pd.DataFrame(srows)
    sdf.to_csv(OUT / "titan_nested_bh_summary.csv", index=False)
    shutil.copy2(OUT / "titan_nested_bh_summary.csv", PAPER_OUT / "titan_nested_bh_summary.csv")

    # Group-level meta-analysis on clean nested BH 445
    gl_df, pos_df = run_group_level(merged)
    gl_df.to_csv(OUT / "group_level_nested_bh.csv", index=False)
    pos_df.to_csv(OUT / "group_level_positive_pairs_nested_bh.csv", index=False)
    shutil.copy2(OUT / "group_level_nested_bh.csv", PAPER_OUT / "group_level_nested_bh.csv")
    shutil.copy2(OUT / "group_level_positive_pairs_nested_bh.csv", PAPER_OUT / "group_level_positive_pairs_nested_bh.csv")

    # Flexref summary across L2, ElasticNet, HGB, ExtraTrees, best
    fr_rows = []
    for lname, q in {
        "all BH-significant (445)": df,
        "hypermutator BH-significant (335)": df[df.hypermutator_cancer],
        "non-hypermutator BH-significant (110)": df[~df.hypermutator_cancer],
    }.items():
        for kind in ("l2", "enet", "hgb", "et", "best"):
            vc = q[f"class_{kind}"].value_counts()
            n = len(q)
            fr_rows.append({
                "layer": lname,
                "model": kind,
                "pairs": n,
                "median_ref_auc": q[f"ref_{kind}"].median(),
                "median_inc": q[f"inc_{kind}"].median(),
                "n_explains": int(vc.get("phenotype explains", 0)),
                "n_indeterminate": int(vc.get("indeterminate", 0)),
                "n_beyond": int(vc.get("beyond phenotype", 0)),
                "pct_explains": 100 * vc.get("phenotype explains", 0) / n if n else np.nan,
                "pct_indeterminate": 100 * vc.get("indeterminate", 0) / n if n else np.nan,
                "pct_beyond": 100 * vc.get("beyond phenotype", 0) / n if n else np.nan,
            })
    fr_df = pd.DataFrame(fr_rows)
    fr_df.to_csv(OUT / "flexref_titan_bh_summary.csv", index=False)
    shutil.copy2(OUT / "flexref_titan_bh_summary.csv", PAPER_OUT / "flexref_titan_bh_summary.csv")

    # Candidate pairs table (11 original candidates + any newly beyond-phenotype under nested L2)
    cand_raw = pd.read_csv(ROOT / "reports/v04/seven_pairs.csv")[["set", "probe", "cancer", "gene", "class_linear", "class_mlp"]].drop_duplicates(["cancer", "gene"])
    extra_beyond = merged[(merged.class_nested == "beyond phenotype") & (~merged.set_index(["cancer", "gene"]).index.isin(cand_raw.set_index(["cancer", "gene"]).index))]
    if len(extra_beyond):
        add_cand = pd.DataFrame({
            "set": "nested-added",
            "probe": "linear",
            "cancer": extra_beyond["cancer"].values,
            "gene": extra_beyond["gene"].values,
            "class_linear": extra_beyond["class"].values,
            "class_mlp": "indeterminate",
        })
        cand = pd.concat([cand_raw, add_cand], ignore_index=True)
    else:
        cand = cand_raw
    c_df = cand.merge(df, on=["cancer", "gene"], how="left")
    c_df.to_csv(OUT / "seven_pairs_clean.csv", index=False)
    shutil.copy2(OUT / "seven_pairs_clean.csv", PAPER_OUT / "seven_pairs_clean.csv")

    md = [
        "| set | cancer | gene | N | mutants | image AUC | ref L2 | ref ENet | ref HGB | ref ET | inc L2 (95% CI) | inc ENet | inc HGB | inc ET | ΔAUPRC L2 | class (L2 -> best) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for _, r in c_df.iterrows():
        md.append(
            f"| {r.set} | {r.cancer} | {r.gene} | {int(r.n)} | {int(r.pos)} | {r.auc:.3f} | "
            f"{r.ref_l2:.3f} | {r.ref_enet:.3f} | {r.ref_hgb:.3f} | {r.ref_et:.3f} | "
            f"{r.inc_l2:+.3f} ({r.inc_lo_l2:+.3f}; {r.inc_hi_l2:+.3f}) | "
            f"{r.inc_enet:+.3f} | {r.inc_hgb:+.3f} | {r.inc_et:+.3f} | {r.dap_l2:+.3f} | "
            f"{r.class_l2} -> {r.class_best} |"
        )
    (OUT / "seven_pairs_clean.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    shutil.copy2(OUT / "seven_pairs_clean.md", PAPER_OUT / "seven_pairs_clean.md")

    # Copy cached flexref_breast.csv to clean folder
    shutil.copy2(ROOT / "reports/v04/flexref_breast.csv", OUT / "flexref_breast_clean.csv")
    shutil.copy2(OUT / "flexref_breast_clean.csv", PAPER_OUT / "flexref_breast_clean.csv")

    print("\n=== TITAN NESTED BH SUMMARY ===")
    print(sdf.round(3).to_string(index=False))
    print("\n=== FLEXREF SUMMARY ===")
    print(fr_df.round(3).to_string(index=False))
    print("\n=== MWU q<0.05 AGREEMENT ===")
    print("q_bh_mwu < 0.05 count:", int((merged.q_bh_mwu < 0.05).sum()), "/", len(merged))
    print("\n=== GROUP LEVEL ===")
    print(gl_df.round(4).to_string(index=False))
    print(f"\nCompleted ALL 445 pairs in {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
