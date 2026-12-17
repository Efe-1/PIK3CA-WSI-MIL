"""#10: is the residual image signal (~0.02 beyond phenotype) PIK3CA itself? Decomposition.

Input : OOF predictions of the real H-optimus attention-MIL model (runs/tcga/sitecv10/*_tcga_hoptimus;
        hospital-grouped 10 folds, 3 seeds). Each seed is analysed on its own; the primary value of every
        statistic is the MEAN OVER THE THREE SINGLE-SEED VALUES (researcher decision: no ensemble in the main
        text). The ensemble (mean probability) is reported as a supplementary row.
Residual score: logit(image probability) minus its out-of-fold linear prediction from phenotype
        (PAM50, histology, ER, age, AJCC stage), fitted on the other folds of the same 10 hospital-grouped folds.
Data  : data/tcga_brca/r10/ (scripts/analysis/r10_fetch.py): cBioPortal PanCancer Atlas mutations of
        PIK3CA/PTEN/AKT1/PIK3R1, PTEN GISTIC, RPPA; ABSOLUTE purity (PanCanAtlas mastercalls).
Analyses (request #10):
  1 pathway   : Spearman rho of the residual with RPPA pAKT S473 / T308, pS6 S235/236, S240/244, PTEN protein;
                all patients, PIK3CA-mutant and wild-type separately.
  2 phenocopy : PIK3CA-WT with a PTEN/AKT1/PIK3R1 non-silent mutation or PTEN deep deletion vs WT without any
                of these: AUC of the residual, overall and within PAM50 x histology strata.
  3 dose      : within mutants, residual ~ cancer-cell fraction ~ min(1, 2*VAF/purity) (and raw VAF).
  4 purity    : residual ~ ABSOLUTE purity.
  5 hotspot   : helical (E542K/E545K) vs kinase (H1047R) mutants, and each vs pathway-clean WT, within histology.
Pre-stated reading (request #10, written before results):
  A: residual more strongly related to pathway activity / phenocopies than to the mutation ->
     "the model sees an appearance linked to pathway activity, not PIK3CA".
  B: within mutants, Spearman p < 0.05 with the purity-corrected cancer-cell fraction ->
     "a real but small mutation signal may exist".
  neither -> "residual = phenotype / purity / hospital remnant".
  Operational definition of "more strongly" (fixed here, before running): strength of the mutation =
  rank-biserial r = 2*AUC - 1 of the residual (PIK3CA-MUT vs pathway-clean WT); strength of pathway activity =
  Spearman rho with pAKT S473 (all patients); strength of phenocopies = 2*AUC - 1 (phenocopy vs clean WT).
  "More strongly" = bootstrap 95% CI of (pathway or phenocopy strength) - (mutation strength) above 0.
Not done (data not available locally, not guessed): PI3K mRNA signature (no signature fixed in the request);
  patch-type fractions (no tissue-type classifier in this project).
Output: reports/r10/r10_residual.csv, r10_summary.txt -> paper/01_bulgular/artik_sinyal_ayristirma.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "tcga_brca"
R10 = D / "r10"
OUT = ROOT / "reports" / "r10"
warnings.filterwarnings("ignore")
SKIP_MUT = ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "RNA")
B = 1000
RNG = np.random.default_rng(0)
MARKERS = ["AKT1_PS473", "AKT1_PT308", "RPS6_PS235_S236", "RPS6_PS240_S244", "PTEN"]


def load_scores():
    run = sorted((ROOT / "runs/tcga/sitecv10").glob("*_tcga_hoptimus"))[-1]
    o = pd.read_csv(run / "oof_predictions.csv")
    p = o.pivot_table(index="patient_id", columns="seed", values="probability")
    meta = o.groupby("patient_id").agg(target=("target", "first"), fold=("fold", "first"))
    lg = np.log(p / (1 - p))
    lg["ensemble"] = np.log(p.mean(1) / (1 - p.mean(1)))
    return lg, meta, run.name


def phenotype(ids):
    P = pd.DataFrame(json.loads((D / "clinical/brca_tcga_pan_can_atlas_2018_PATIENT.json").read_text("utf-8")))
    P = P.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reindex(ids)
    L = pd.DataFrame(json.loads((D / "clinical/brca_tcga_PATIENT.json").read_text("utf-8")))
    L = L.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first").reindex(ids)
    pam = P["SUBTYPE"].str.replace("BRCA_", "").fillna("missing")
    hist = L["HISTOLOGICAL_DIAGNOSIS"].map({"Infiltrating Ductal Carcinoma": "ductal",
                                            "Infiltrating Lobular Carcinoma": "lobular"}).fillna("other")
    er = L["ER_STATUS_BY_IHC"].where(L["ER_STATUS_BY_IHC"].isin(["Positive", "Negative"]), "other")
    st = P["AJCC_PATHOLOGIC_TUMOR_STAGE"].fillna("missing").str.replace("STAGE ", "").str.rstrip("ABC")
    st = st.where(st.isin(["I", "II", "III", "IV"]), "missing")
    age = pd.to_numeric(P["AGE"], errors="coerce")
    age = ((age - age.mean()) / age.std()).fillna(0)
    X = pd.concat([pd.get_dummies(pam, prefix="pam"), pd.get_dummies(hist, prefix="h"), pd.get_dummies(er, prefix="er"),
                   pd.get_dummies(st, prefix="st"), age.rename("age")], axis=1).astype(float)
    return X, pam + "|" + hist, hist


def residuals(lg, X, folds):
    out = pd.DataFrame(index=lg.index)
    for c in lg.columns:
        r = np.full(len(lg), np.nan)
        for f in np.unique(folds):
            te = folds == f
            m = Ridge(alpha=1.0).fit(X.values[~te], lg[c].values[~te])
            r[te] = lg[c].values[te] - m.predict(X.values[te])
        out[c] = r
    return out


def alterations(ids):
    M = pd.DataFrame(json.loads((R10 / "mutations_pi3k.json").read_text("utf-8")))
    M = M[M.sampleId.str[13:15] == "01"]
    M = M[~M.mutationType.isin(SKIP_MUT)]
    M["pid"] = M.sampleId.str[:12]
    M["gene"] = M.entrezGeneId.map({5290: "PIK3CA", 5728: "PTEN", 207: "AKT1", 5295: "PIK3R1"})
    C = pd.DataFrame(json.loads((R10 / "cna_pten.json").read_text("utf-8")))
    C = C[C.sampleId.str[13:15] == "01"]
    deep = set(C[C.value == -2].sampleId.str[:12])
    other = set(M[M.gene.isin(["PTEN", "AKT1", "PIK3R1"])].pid) | deep
    pk = M[M.gene == "PIK3CA"].copy()
    pk["vaf"] = pk.tumorAltCount / (pk.tumorAltCount + pk.tumorRefCount)
    vaf = pk.groupby("pid").vaf.max()
    hs = pk.groupby("pid").proteinChange.agg(set)
    helical = {p for p, s in hs.items() if s & {"E542K", "E545K"} and "H1047R" not in s}
    kinase = {p for p, s in hs.items() if "H1047R" in s and not s & {"E542K", "E545K"}}
    cna_ids = set(C.sampleId.str[:12])
    return other, vaf.reindex(ids), helical, kinase, cna_ids, deep


def purity(ids):
    A = pd.read_csv(R10 / "absolute_mastercalls.txt", sep="\t")
    A = A[(A["array"].str[13:15] == "01") & (A["call status"] == "called")]
    return A.assign(pid=A["array"].str[:12]).groupby("pid").purity.mean().reindex(ids)


def rppa(ids):
    R = pd.DataFrame(json.loads((R10 / "rppa.json").read_text("utf-8")))
    names = {int(k): v for k, v in json.loads((R10 / "phospho_genes.json").read_text("utf-8")).items()}
    names[5728] = "PTEN"
    R = R[R.sampleId.str[13:15] == "01"].assign(m=R.entrezGeneId.map(names), pid=R.sampleId.str[:12])
    R = R[R.m.isin(MARKERS)]
    return R.pivot_table(index="pid", columns="m", values="value", aggfunc="mean").reindex(ids)


def strat_auc(y, s, g):
    """Pair-weighted within-stratum AUC (only pairs inside the same stratum)."""
    num = den = 0.0
    for lv in np.unique(g):
        k = g == lv
        n1, n0 = y[k].sum(), (1 - y[k]).sum()
        if n1 and n0:
            num += roc_auc_score(y[k], s[k]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def boot(fn, res, seeds, idx, strata=None):
    """Patient bootstrap (stratified by `strata` labels inside idx) of the seed-mean statistic."""
    out = []
    for _ in range(B):
        if strata is None:
            b = RNG.choice(idx, len(idx))
        else:
            b = np.concatenate([RNG.choice(idx[strata == v], (strata == v).sum()) for v in np.unique(strata)])
        try:
            out.append(np.mean([fn(res[c].values, b) for c in seeds]))
        except ValueError:
            continue
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lg, meta, run = load_scores()
    ids = lg.index
    X, strat, hist = phenotype(ids)
    folds = meta.fold.reindex(ids).values
    res = residuals(lg, X, folds)
    seeds = [c for c in res.columns if c != "ensemble"]
    y = meta.target.reindex(ids).values.astype(int)
    other, vaf, helical, kinase, cna_ids, deep = alterations(ids)
    pur = purity(ids)
    rp = rppa(ids)
    strat, hist = strat.values, hist.values
    in_other = ids.isin(list(other))
    clean_wt = (y == 0) & ~in_other
    rows = []

    def add(analysis, subset, n, n_pos, stat, value, ci, per_seed, ens, extra=""):
        rows.append({"analysis": analysis, "subset": subset, "n": int(n), "n_pos": n_pos, "statistic": stat,
                     "value_seed_mean": value, "ci_lo": ci[0], "ci_hi": ci[1],
                     "seeds": " / ".join(f"{v:.3f}" for v in per_seed), "ensemble": ens, "note": extra})

    # mutation strength: PIK3CA-MUT vs pathway-clean WT
    def auc_on(mask_pos, mask_neg, stratified=False):
        idx = np.where(mask_pos | mask_neg)[0]
        lab = mask_pos[idx].astype(int)
        def f(s, b=None):
            b = idx if b is None else b
            yy = mask_pos[b].astype(int)
            return strat_auc(yy, s[b], strat[b]) if stratified else roc_auc_score(yy, s[b])
        per =[f(res[c].values) for c in seeds]
        ens = f(res["ensemble"].values)
        ci = boot(lambda s, b: f(s, b), res, seeds, idx, strata=lab)
        return float(np.mean(per)), per, ens, ci, idx, lab

    mut = y == 1
    for name, pos, neg in [("mutation: PIK3CA-MUT vs all WT", mut, y == 0),
                           ("mutation: PIK3CA-MUT vs pathway-clean WT", mut, clean_wt),
                           ("phenocopy: PTEN/AKT1/PIK3R1-altered WT vs clean WT", (y == 0) & in_other, clean_wt)]:
        for stratified in (False, True):
            v, per, ens, ci, idx, lab = auc_on(pos, neg, stratified)
            add(name, "within PAM50 x histology" if stratified else "all", len(idx), int(lab.sum()),
                "AUC of residual", v, ci, per, ens)
    # raw image score for reference (not residual)
    raw_auc = [roc_auc_score(y, lg[c].values) for c in seeds]
    add("reference: raw image score, PIK3CA", "all", len(y), int(y.sum()), "AUC (not residual)",
        float(np.mean(raw_auc)), (np.nan, np.nan), raw_auc, roc_auc_score(y, lg["ensemble"].values))

    # pathway (RPPA) correlations
    def rho_fn(xv, idx):
        def f(s, b=None):
            b = idx if b is None else b
            return spearmanr(s[b], xv[b]).correlation
        return f
    for m in MARKERS:
        xv = rp[m].values if m in rp else np.full(len(ids), np.nan)
        for subset, mask in [("all", np.ones(len(y), bool)), ("PIK3CA-MUT", mut), ("PIK3CA-WT", y == 0)]:
            idx = np.where(mask & ~np.isnan(xv))[0]
            if len(idx) < 20:
                continue
            f = rho_fn(xv, idx)
            per = [f(res[c].values) for c in seeds]
            add(f"pathway: RPPA {m}", subset, len(idx), int(y[idx].sum()), "Spearman rho with residual",
                float(np.mean(per)), boot(lambda s, b: f(s, b), res, seeds, idx), per, f(res["ensemble"].values))
        # does the mutation itself track the marker? (reference)
        idx = np.where(~np.isnan(xv))[0]
        if len(idx) >= 20:
            r = spearmanr(y[idx], xv[idx]).correlation
            add(f"reference: PIK3CA mutation vs RPPA {m}", "all", len(idx), int(y[idx].sum()),
                "Spearman rho (mutation 0/1 vs marker)", r, (np.nan, np.nan), [r], np.nan)

    # pre-stated comparison A: (pathway or phenocopy strength) - (mutation strength)
    xa = rp["AKT1_PS473"].values
    idx_m = np.where(mut | clean_wt)[0]
    idx_p = np.where(((y == 0) & in_other) | clean_wt)[0]
    idx_a = np.where(~np.isnan(xa))[0]

    def rb(pos_mask, idx, s, b):
        return 2 * roc_auc_score(pos_mask[b].astype(int), s[b]) - 1

    def diffs(s, bm, bp, ba):
        mstr = rb(mut, idx_m, s, bm)
        pstr = spearmanr(s[ba], xa[ba]).correlation
        cstr = rb((y == 0) & in_other, idx_p, s, bp)
        return np.array([mstr, pstr, cstr, pstr - mstr, cstr - mstr])
    point = np.mean([diffs(res[c].values, idx_m, idx_p, idx_a) for c in seeds], 0)
    bs = []
    for _ in range(B):
        bm, bp, ba = RNG.choice(idx_m, len(idx_m)), RNG.choice(idx_p, len(idx_p)), RNG.choice(idx_a, len(idx_a))
        try:
            bs.append(np.mean([diffs(res[c].values, bm, bp, ba) for c in seeds], 0))
        except ValueError:
            continue
    bs = np.array(bs)
    lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    labels = ["strength: mutation (2AUC-1, MUT vs clean WT)", "strength: pathway (rho with pAKT S473)",
              "strength: phenocopy (2AUC-1, vs clean WT)", "rule A: pathway - mutation", "rule A: phenocopy - mutation"]
    for i, lab in enumerate(labels):
        add(lab, "all", {0: len(idx_m), 1: len(idx_a), 2: len(idx_p), 3: len(idx_a), 4: len(idx_p)}[i], "",
            "difference" if "rule" in lab else "strength", point[i], (lo[i], hi[i]), [], np.nan)
    rule_a = bool(lo[3] > 0 or lo[4] > 0)

    # dose within mutants
    ccf = np.minimum(1.0, 2 * vaf.values / pur.values)
    perm_p = {}
    for name, xv in [("dose: purity-corrected CCF ~ min(1, 2*VAF/purity)", ccf), ("dose: raw VAF (biased by purity)", vaf.values)]:
        idx = np.where(mut & ~np.isnan(xv))[0]
        f = rho_fn(xv, idx)
        per = [f(res[c].values) for c in seeds]
        obs = float(np.mean(per))
        null = []
        for _ in range(2000):
            xp = xv.copy()
            xp[idx] = RNG.permutation(xv[idx])
            null.append(np.mean([spearmanr(res[c].values[idx], xp[idx]).correlation for c in seeds]))
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null))
        perm_p[name] = p
        add(name, "PIK3CA-MUT", len(idx), len(idx), "Spearman rho with residual", obs,
            boot(lambda s, b: f(s, b), res, seeds, idx), per, f(res["ensemble"].values),
            f"permutation p (seed-mean rho, 2000) = {p:.3f}; per-seed p = " +
            " / ".join(f"{spearmanr(res[c].values[idx], xv[idx]).pvalue:.3f}" for c in seeds))
    rule_b = perm_p["dose: purity-corrected CCF ~ min(1, 2*VAF/purity)"] < 0.05

    # purity
    for subset, mask in [("all", np.ones(len(y), bool)), ("PIK3CA-MUT", mut), ("PIK3CA-WT", y == 0)]:
        idx = np.where(mask & ~np.isnan(pur.values))[0]
        f = rho_fn(pur.values, idx)
        per = [f(res[c].values) for c in seeds]
        add("purity: ABSOLUTE purity", subset, len(idx), int(y[idx].sum()), "Spearman rho with residual",
            float(np.mean(per)), boot(lambda s, b: f(s, b), res, seeds, idx), per, f(res["ensemble"].values))
    idx = np.where(~np.isnan(pur.values))[0]
    r = spearmanr(y[idx], pur.values[idx]).correlation
    add("reference: PIK3CA mutation vs purity", "all", len(idx), int(y[idx].sum()), "Spearman rho", r,
        (np.nan, np.nan), [r], np.nan)

    # hotspots, within histology
    hel, kin = ids.isin(list(helical)) & mut, ids.isin(list(kinase)) & mut
    for name, pos, neg in [("hotspot: helical vs kinase", hel, kin), ("hotspot: helical vs clean WT", hel, clean_wt),
                           ("hotspot: kinase vs clean WT", kin, clean_wt)]:
        idx = np.where(pos | neg)[0]
        lab = pos[idx].astype(int)

        def f(s, b=None, pos=pos, idx=idx):
            b = idx if b is None else b
            return strat_auc(pos[b].astype(int), s[b], hist[b])
        per = [f(res[c].values) for c in seeds]
        add(name, "within histology", len(idx), int(lab.sum()), "AUC of residual", float(np.mean(per)),
            boot(lambda s, b: f(s, b), res, seeds, idx, strata=lab), per, f(res["ensemble"].values))

    T = pd.DataFrame(rows)
    T.to_csv(OUT / "r10_residual.csv", index=False)
    cov = (f"run {run}; patients {len(ids)} (MUT {y.sum()}); RPPA {int((~np.isnan(xa)).sum())}; purity "
           f"{int((~np.isnan(pur.values)).sum())}; PTEN CNA {len(set(ids) & cna_ids)}; PTEN deep deletion "
           f"{len(set(ids) & deep)}; pathway-altered WT {int(((y == 0) & in_other).sum())}; clean WT "
           f"{int(clean_wt.sum())}; helical {int(hel.sum())}; kinase {int(kin.sum())}")
    verdict = ("A" if rule_a else "") + ("B" if rule_b else "")
    reading = {"A": "A: residual tracks pathway activity / phenocopies more than the mutation",
               "B": "B: within mutants the residual tracks the purity-corrected cancer-cell fraction (p < 0.05)",
               "AB": "A and B both met", "": "neither A nor B: residual = phenotype / purity / hospital remnant"}[verdict]
    (OUT / "r10_summary.txt").write_text(cov + "\npre-stated reading: " + reading + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(cov)
    print(T[["analysis", "subset", "n", "n_pos", "value_seed_mean", "ci_lo", "ci_hi", "ensemble", "note"]].round(3).to_string())
    print("pre-stated reading:", reading)


if __name__ == "__main__":
    main()
