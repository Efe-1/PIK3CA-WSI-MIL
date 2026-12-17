"""Pre-v7 sensitivity checks requested after GPT cross-check:
  K12: THCA RET fusion controlled for BRAF V600E status (+BRAF in ceiling and BRAF-WT subgroup)
  K9 : BRCA PIK3CA cBioPortal vs PanCancer Atlas MC3 label concordance (TITAN + Luminal A proxy + nested L2)
  K5 : Unselected all-866-pair pan-cancer meta-analysis vs 445 BH-significant selection

Outputs:
  - paper/01_bulgular/titan_nested_all866_l2.csv
  - paper/01_bulgular/v7_sensitivity_k12_k9_k5.csv
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

import chief_fusion as cf
import group_level_test as glt
import pancancer_phenotypes_v5 as p5
import phase2_unified_445 as p2
import titan_pancancer as tp

ROOT = Path(__file__).resolve().parents[2]
PAPER_BULG = ROOT.parent / "paper" / "01_bulgular"


def run_nested_l2_only(code: str, gene: str, y: np.ndarray, Xi: np.ndarray, Xa: np.ndarray, site: np.ndarray, meta: dict) -> dict:
    """Strict nested hospital-grouped 5x3 CV with L2 ceiling + L2 image probe (parity with phase2_unified_445)."""
    with p2._limit_threads():
        splits = tp.folds_for(y, site)
        img_outer = [tp.oof(tp.img_model, Xi, y, sp) for sp in splits]
        auc_img = float(np.mean([roc_auc_score(y, s) for s in img_outer]))
        auprc_img = float(average_precision_score(y, np.mean(img_outer, axis=0)))

        nested_img = []
        for r, sp in enumerate(splits):
            fold_scores = []
            for tr, te in sp:
                inner_sp, _ = p2._inner_img_splits(Xi[tr], y[tr], site[tr], r)
                inner = np.zeros(len(tr))
                for itr, ite in inner_sp:
                    inner[ite] = tp.img_model().fit(Xi[tr][itr], y[tr][itr]).predict_proba(Xi[tr][ite])[:, 1]
                te_img = tp.img_model().fit(Xi[tr], y[tr]).predict_proba(Xi[te])[:, 1]
                fold_scores.append((tr, te, (inner - 0.5) * 4.0, (te_img - 0.5) * 4.0))
            nested_img.append(fold_scores)

        base_reps, comb_reps = [], []
        for r, sp in enumerate(splits):
            sb = np.zeros(len(y))
            sc = np.zeros(len(y))
            for (tr, te), (_, _, in_sc, te_sc) in zip(sp, nested_img[r]):
                sb[te] = p2.fit_pred("l2", Xa[tr], y[tr], Xa[te])
                Xtr_c = np.column_stack([Xa[tr], in_sc])
                Xte_c = np.column_stack([Xa[te], te_sc])
                sc[te] = p2.fit_pred("l2", Xtr_c, y[tr], Xte_c)
            base_reps.append(sb)
            comb_reps.append(sc)
        b_oof = np.mean(base_reps, axis=0)
        c_oof = np.mean(comb_reps, axis=0)
        ref_l2 = float(np.mean([roc_auc_score(y, s) for s in base_reps]))

        (inc, lo, hi), (dap, dap_lo, dap_hi) = p2.fast_paired_delta_auc_and_auprc(y, c_oof, b_oof, n=p2.NB, seed=0)
        auc_eval = float(meta["auc"]) if pd.notna(meta.get("auc")) else auc_img
        return {
            **meta,
            "auc_check": auc_img,
            "auprc_img": auprc_img,
            "ref_l2": ref_l2,
            "inc_nested": inc,
            "inc_nested_lo": lo,
            "inc_nested_hi": hi,
            "delta_auprc": dap,
            "delta_auprc_lo": dap_lo,
            "delta_auprc_hi": dap_hi,
            "margin_vs_max": auc_img - max(ref_l2, 0.5),
            "class_nested": p2.classify(auc_eval, ref_l2, lo, hi),
        }


def cluster_boot_summary(df: pd.DataFrame, seed: int = 0) -> tuple[float, float, float, float]:
    """DerSimonian-Laird pooled increment, patient SE, cancer-cluster 95% CI, and I2."""
    d = df.copy()
    se = ((d["inc_nested_hi"] - d["inc_nested_lo"]) / (2 * 1.96)).clip(lower=1e-5).values
    y = d["inc_nested"].values
    mu, se_mu, _, i2 = glt.dl(y, se)
    rng = np.random.default_rng(seed)
    cancers = d["cancer"].unique()
    groups = {c: d[d["cancer"] == c] for c in cancers}
    boots = []
    for _ in range(2000):
        samp = rng.choice(cancers, len(cancers), replace=True)
        sub = pd.concat([groups[c] for c in samp], ignore_index=True)
        s_se = ((sub["inc_nested_hi"] - sub["inc_nested_lo"]) / (2 * 1.96)).clip(lower=1e-5).values
        b_mu, _, _, _ = glt.dl(sub["inc_nested"].values, s_se)
        boots.append(b_mu)
    c_lo, c_hi = np.percentile(boots, [2.5, 97.5])
    return float(mu), float(mu - 1.96 * se_mu), float(mu + 1.96 * se_mu), float(c_lo), float(c_hi), float(i2)


def run_k12(E: pd.DataFrame) -> list[dict]:
    """K12: THCA RET fusion controlled for MC3 BRAF mutations."""
    fus = cf.fusion_calls()
    sub = fus[(fus.cancer == "THCA") & (fus.gene == "RET")]
    study = sub.study.iloc[0]
    pc = tp.v2.STUDY.get("THCA", "thca") + "_tcga_pan_can_atlas_2018"
    ph, sets = p5.phenotypes("THCA")
    rna = cf.rna_patients(study)
    seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
    braf_muts = {
        m["patientId"]
        for m in json.loads((tp.v2.DATA / pc / "mutations.json").read_text())
        if m["entrezGeneId"] == 673 and m["mutationType"] not in tp.SKIP_MUT
    }

    ph = ph[ph.index.isin(rna) & ph.index.isin(seq) & ph.index.isin(E.index)].copy()
    ph["braf_mut"] = np.where(ph.index.isin(braf_muts), "MUT", "WT")
    pos_set = set(sub.patient) & set(ph.index)

    out = []
    # 1) All RNA+DNA+TITAN THCA with BRAF added to phenotype ceiling
    y_all = ph.index.isin(pos_set).astype(int)
    Xi_all = E.loc[ph.index].values
    site_all = np.array([p[5:7] for p in ph.index])
    ext_plus_braf = list(sets["ext_plus"]) + ["braf_mut"]
    Xa_all = tp.v2.design(ph, ext_plus_braf)
    Xp_all = pd.concat([pd.get_dummies(ph[c], prefix=c, dtype=float) for c in ext_plus_braf], axis=1).values
    res_all = p2.run_pair("THCA", "RET_plus_BRAF", y_all, Xi_all, Xa_all, Xp_all, site_all,
                          {"cancer": "THCA", "gene": "RET_plus_BRAF", "n": len(y_all), "pos": int(y_all.sum()), "auc": 0.5})
    out.append({
        "check": "K12",
        "analysis": "THCA RET fusion (+BRAF in ceiling)",
        "n": int(len(y_all)),
        "pos": int(y_all.sum()),
        "auc": float(res_all["auc_check"]),
        "ceil": float(res_all["ref_l2"]),
        "inc_nested": float(res_all["inc_l2"]),
        "ci_lo": float(res_all["inc_lo_l2"]),
        "ci_hi": float(res_all["inc_hi_l2"]),
        "margin_vs_max": float(res_all["auc_check"] - max(res_all["ref_l2"], 0.5)),
        "extra": f"best_of_4_inc={res_all['inc_best']:+.3f}; class_l2={p2.classify(res_all['auc_check'], res_all['ref_l2'], res_all['inc_lo_l2'], res_all['inc_hi_l2'])}",
    })

    # 2) Strictly inside BRAF-wild-type THCA
    ph_wt = ph[ph["braf_mut"] == "WT"].copy()
    y_wt = ph_wt.index.isin(pos_set).astype(int)
    Xi_wt = E.loc[ph_wt.index].values
    site_wt = np.array([p[5:7] for p in ph_wt.index])
    Xa_wt = tp.v2.design(ph_wt, sets["ext_plus"])
    Xp_wt = pd.concat([pd.get_dummies(ph_wt[c], prefix=c, dtype=float) for c in sets["ext_plus"]], axis=1).values
    res_wt = p2.run_pair("THCA", "RET_within_BRAF_WT", y_wt, Xi_wt, Xa_wt, Xp_wt, site_wt,
                         {"cancer": "THCA", "gene": "RET_within_BRAF_WT", "n": len(y_wt), "pos": int(y_wt.sum()), "auc": 0.5})
    out.append({
        "check": "K12",
        "analysis": "THCA RET fusion (BRAF-WT only)",
        "n": int(len(y_wt)),
        "pos": int(y_wt.sum()),
        "auc": float(res_wt["auc_check"]),
        "ceil": float(res_wt["ref_l2"]),
        "inc_nested": float(res_wt["inc_l2"]),
        "ci_lo": float(res_wt["inc_lo_l2"]),
        "ci_hi": float(res_wt["inc_hi_l2"]),
        "margin_vs_max": float(res_wt["auc_check"] - max(res_wt["ref_l2"], 0.5)),
        "extra": f"best_of_4_inc={res_wt['inc_best']:+.3f}; class_l2={p2.classify(res_wt['auc_check'], res_wt['ref_l2'], res_wt['inc_lo_l2'], res_wt['inc_hi_l2'])}",
    })
    return out


def run_k9(E: pd.DataFrame) -> list[dict]:
    """K9: BRCA PIK3CA label concordance (cBioPortal labels.csv vs PanCancer MC3)."""
    lab = pd.read_csv(ROOT / "data/tcga_brca/labels.csv")
    lab = lab[lab.eligible == "yes"].set_index("patient_id")["target"].astype(int)
    pc = tp.v2.DATA / "brca_tcga_pan_can_atlas_2018"
    seq = {s[:12] for s in json.loads((pc / "sequenced.json").read_text())}
    mc3_muts = {
        m["patientId"]
        for m in json.loads((pc / "mutations.json").read_text())
        if m["entrezGeneId"] == 5290 and m["mutationType"] not in tp.SKIP_MUT
    }
    ph, sets = p5.phenotypes("BRCA")
    common = ph.index.intersection(lab.index).intersection(seq).intersection(E.index)
    ph = ph.loc[common].copy()
    cb_y = lab.loc[common].values.astype(int)
    mc3_y = ph.index.isin(mc3_muts).astype(int)
    conc_mask = cb_y == mc3_y
    n_cb1_mc0 = int(((cb_y == 1) & (mc3_y == 0)).sum())
    n_cb0_mc1 = int(((cb_y == 0) & (mc3_y == 1)).sum())
    disc_luma = float((ph.loc[~conc_mask, "subtype"] == "BRCA_LumA").mean()) if (~conc_mask).sum() else np.nan
    conc_luma = float((ph.loc[conc_mask, "subtype"] == "BRCA_LumA").mean())
    concordance_note = (
        f"shared={len(common)}; concordant={int(conc_mask.sum())}; discordant={int((~conc_mask).sum())} "
        f"(cb1/mc0={n_cb1_mc0}, cb0/mc1={n_cb0_mc1}; LumA_disc={disc_luma:.1%} vs LumA_conc={conc_luma:.1%})"
    )

    out = []
    for label_name, mask, y_vec in [
        ("BRCA PIK3CA (cBioPortal labels on shared)", np.ones(len(common), dtype=bool), cb_y),
        ("BRCA PIK3CA (MC3 labels on shared)", np.ones(len(common), dtype=bool), mc3_y),
        ("BRCA PIK3CA (concordant-only)", conc_mask, cb_y[conc_mask]),
    ]:
        ph_sub = ph.loc[mask]
        Xi = E.loc[ph_sub.index].values
        Xa = tp.v2.design(ph_sub, sets["ext_plus"])
        site = np.array([p[5:7] for p in ph_sub.index])
        res = run_nested_l2_only("BRCA", label_name, y_vec, Xi, Xa, site, {"cancer": "BRCA", "gene": "PIK3CA", "auc": np.nan})

        # Luminal A proxy (TITAN trained on BRCA_LumA vs rest on identical 5x3 splits, scored on PIK3CA target)
        y_luma = (ph_sub["subtype"] == "BRCA_LumA").astype(int).values
        splits = tp.folds_for(y_vec, site)
        luma_proxy_auc = float(np.mean([roc_auc_score(y_vec, tp.oof(tp.img_model, Xi, y_luma, sp)) for sp in splits]))

        out.append({
            "check": "K9",
            "analysis": label_name,
            "n": int(len(y_vec)),
            "pos": int(y_vec.sum()),
            "auc": float(res["auc_check"]),
            "ceil": float(res["ref_l2"]),
            "inc_nested": float(res["inc_nested"]),
            "ci_lo": float(res["inc_nested_lo"]),
            "ci_hi": float(res["inc_nested_hi"]),
            "margin_vs_max": float(res["auc_check"] - max(res["ref_l2"], 0.5)),
            "extra": f"lumA_proxy={luma_proxy_auc:.3f}; class={res['class_nested']}; {concordance_note}",
        })
    return out


def run_k5(E: pd.DataFrame) -> list[dict]:
    """K5: Unselected all-866 nested L2 pan-cancer evaluation + pooled meta-analysis."""
    all866 = pd.read_csv(PAPER_BULG / "titan_pankanser_guncel.csv")
    bh445 = pd.read_csv(PAPER_BULG / "titan_nested_bh_445.csv")
    done_map = {(r.cancer, r.gene): r for _, r in bh445.iterrows()}

    entrez = json.loads((tp.v2.DATA / "entrez.json").read_text())
    for extra in ("kather_extra", "chief_extra"):
        f = tp.v2.DATA / extra / "entrez.json"
        if f.exists():
            entrez = {**json.loads(f.read_text()), **entrez}

    rows = []
    todo = []
    for _, r in all866.iterrows():
        key = (r.cancer, r.gene)
        if key in done_map:
            d = done_map[key]
            rows.append({
                "cancer": d.cancer,
                "gene": d.gene,
                "hypermutator_cancer": bool(d.hypermutator_cancer),
                "bh_significant": True,
                "n": int(d.n),
                "pos": int(d.pos),
                "auc": float(d.auc),
                "auc_check": float(d.auc_check),
                "auprc_img": float(d.auprc_img),
                "ref_l2": float(d.ref_l2),
                "inc_nested": float(d.inc_nested),
                "inc_nested_lo": float(d.inc_nested_lo),
                "inc_nested_hi": float(d.inc_nested_hi),
                "delta_auprc": float(d.delta_auprc),
                "class_nested": str(d.class_nested),
            })
        else:
            todo.append(r)

    print(f"K5: {len(rows)} BH-sig loaded, computing strictly nested L2 for {len(todo)} remaining pairs...", flush=True)
    todo_df = pd.DataFrame(todo)
    n_jobs = min(10, max(2, (os.cpu_count() or 8) - 2))
    with Parallel(n_jobs=n_jobs) as pool:
        for code, sub in todo_df.groupby("cancer"):
            pc = tp.v2.STUDY.get(code, code.lower()) + "_tcga_pan_can_atlas_2018"
            ph, sets = p5.phenotypes(code)
            seq = {s[:12] for s in json.loads((tp.v2.DATA / pc / "sequenced.json").read_text())}
            ph = ph[ph.index.isin(seq) & ph.index.isin(E.index)]
            Xi = E.loc[ph.index].values
            site = np.array([p[5:7] for p in ph.index])
            Xa = tp.v2.design(ph, sets["ext_plus"])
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

            jobs = []
            for _, r in sub.iterrows():
                y = ph.index.isin(mutated.get(entrez[r.gene], set())).astype(int)
                meta = {
                    "cancer": code,
                    "gene": r.gene,
                    "hypermutator_cancer": bool(r.hypermutator_cancer),
                    "bh_significant": False,
                    "n": int(len(y)),
                    "pos": int(y.sum()),
                    "auc": float(r.auc),
                }
                jobs.append((r.gene, y, meta))
            res = pool(delayed(run_nested_l2_only)(code, g, y, Xi, Xa, site, m) for g, y, m in jobs)
            for item in res:
                item.pop("margin_vs_max", None)
                item.pop("delta_auprc_lo", None)
                item.pop("delta_auprc_hi", None)
            rows.extend(res)
            print(f"  K5 {code:5s}: +{len(res)} pairs (total={len(rows)}/866)", flush=True)

    full_df = pd.DataFrame(rows).sort_values(["cancer", "gene"]).reset_index(drop=True)
    full_df.to_csv(PAPER_BULG / "titan_nested_all866_l2.csv", index=False)

    out = []
    subsets = [
        ("All 866 pairs (unselected)", full_df),
        ("All 395 non-HM pairs (unselected)", full_df[~full_df["hypermutator_cancer"]]),
        ("All 471 HM pairs (unselected)", full_df[full_df["hypermutator_cancer"]]),
        ("110 BH-significant non-HM pairs", full_df[full_df["bh_significant"] & ~full_df["hypermutator_cancer"]]),
        ("335 BH-significant HM pairs", full_df[full_df["bh_significant"] & full_df["hypermutator_cancer"]]),
    ]
    for label, sub in subsets:
        mu, p_lo, p_hi, c_lo, c_hi, i2 = cluster_boot_summary(sub, seed=0)
        out.append({
            "check": "K5",
            "analysis": label,
            "n": int(len(sub)),
            "pos": int(sub["cancer"].nunique()),
            "auc": float(sub["auc"].median()),
            "ceil": float(sub["ref_l2"].median()),
            "inc_nested": mu,
            "ci_lo": c_lo,
            "ci_hi": c_hi,
            "margin_vs_max": i2,
            "extra": f"patient_DL_CI=[{p_lo:+.4f}, {p_hi:+.4f}]; median_inc={sub['inc_nested'].median():+.4f}",
        })
    return out


def main():
    t0 = time.time()
    E = tp.titan_patients()
    results = []
    results.extend(run_k12(E))
    results.extend(run_k9(E))
    results.extend(run_k5(E))
    out_df = pd.DataFrame(results)
    out_path = PAPER_BULG / "v7_sensitivity_k12_k9_k5.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")
    print(out_df[["check", "analysis", "n", "pos", "auc", "ceil", "inc_nested", "ci_lo", "ci_hi", "extra"]].to_string(index=False))


if __name__ == "__main__":
    main()
