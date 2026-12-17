"""Draft v02 figures (CODE_MESAJI_v02 / v02b, list: paper/03_sekiller/v02/SEKIL_LISTESI.md).

    .venv\\Scripts\\python.exe scripts/figures/paper_figures_v02.py            # all
    .venv\\Scripts\\python.exe scripts/figures/paper_figures_v02.py fig1 ed_mlp

Same style, palette and helpers as paper_figures.py (Nature: 89 / 183 mm, sans-serif 6-8 pt, PDF + 300 dpi PNG);
single-seed values only (the ensemble appears only in ED "ensemble"). Every number is read from paper/01_bulgular.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as pf  # noqa: E402
from paper_figures import AQUA, BLUE, CLS, GRAY, INK, INK2, LIGHT, MM, ORANGE, SRC, grid, letter, read  # noqa: E402

pf.OUT = pf.OUT / "v02"
pf.OUT.mkdir(exist_ok=True)
_pf_save = pf.save
MIN_PT = 6.0


def _save_min_font(fig, name):
    """every text in the figure at least MIN_PT (Nature: >= 5-7 pt; v04 request: >= 6 pt)"""
    import matplotlib.text as mtext
    for txt in fig.findobj(mtext.Text):
        if txt.get_text() and txt.get_fontsize() < MIN_PT:
            txt.set_fontsize(MIN_PT)
    _pf_save(fig, name)


pf.save = _save_min_font
save = pf.save
W2 = 183 * MM  # double column
AUTHORS = {"Arslan 2024": "Arslan et al.", "Kather 2020": "Kather et al.", "CHIEF 2024": "Wang et al. (CHIEF)"}


def ci(ax, x, y, lo, hi, **kw):
    x, lo, hi = np.atleast_1d(x).astype(float), np.atleast_1d(lo).astype(float), np.atleast_1d(hi).astype(float)
    ax.errorbar(x, y, xerr=np.vstack([x - lo, hi - x]), capsize=0, lw=1, **kw)


# ---------------------------------------------------------------- Figure 1
def fig1():
    oof = read("breast_ceiling_oof.csv").set_index("phenotype")
    mor = read("v02_ek_analizler_a_breast_morphology_ceiling.csv").set_index("phenotype")
    lk = read("sizinti_kontrolu.csv")
    c7 = read("pik3ca_ciftdikis_r7c.csv")
    dw = read("dawood_bagimsiz_test.csv")
    ti = read("titan_pankanser_guncel.csv")
    ml = read("mlp_duyarlilik.csv")
    fig = plt.figure(figsize=(W2, 105 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.32, 1], width_ratios=[1.15, 0.9, 1.0], hspace=0.55, wspace=1.05)

    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    steps = [("Biological\nrationale", "why the gene could\nchange morphology"),
             ("Phenotype record", "subtype, histology,\nsmoking, TMB …"),
             ("Phenotype\nceiling", "image-free model,\nsame patients, folds"),
             ("Incremental\ncontribution", "AUC added by the image\nbeyond the phenotype")]
    for i, (h, s) in enumerate(steps):
        x = 0.02 + i * 0.25
        ax.add_patch(plt.Rectangle((x, 0.0), 0.2, 1.0, transform=ax.transAxes, facecolor="#f4f4f4",
                                   edgecolor=INK2, lw=0.6))
        ax.text(x + 0.1, 0.7, h, transform=ax.transAxes, ha="center", va="center", fontsize=6.5, fontweight="bold")
        ax.text(x + 0.1, 0.27, s, transform=ax.transAxes, ha="center", va="center", fontsize=5.8, color=INK2)
        if i < 3:
            ax.annotate("", (x + 0.245, 0.5), (x + 0.205, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))
    letter(ax, "a  Framework")

    ax = fig.add_subplot(gs[1, 0])
    rows = [("histology", mor.loc["histology"], "ceiling", "oof"),
            ("histology + stage", mor.loc["histology + stage"], "ceiling", "oof"),
            ("PAM50", oof.loc["PAM50"], "oof_site10", "x"),
            ("PAM50 × histology", oof.loc["PAM50 x histology"], "oof_site10", "x"),
            ("PAM50 × histology × ER", oof.loc["PAM50 x histology x ER"], "oof_site10", "x")]
    for i, (lab, r, col, _) in enumerate(rows):
        lo, hi = (r[col + "_lo"], r[col + "_hi"]) if col + "_lo" in r else (r.ceiling_lo, r.ceiling_hi)
        ci(ax, r[col], i, lo, hi, fmt="s", color=GRAY if i >= 2 else LIGHT, mec=GRAY, ms=4.5, zorder=3)
    seeds = lk[lk.comparison.str.startswith("seed")]
    main = lk[lk.comparison.str.contains("main")].iloc[0]
    y = len(rows)
    ax.scatter(seeds.auc_model, [y] * len(seeds), s=10, facecolor="white", edgecolor=BLUE, lw=0.8, zorder=3)
    ax.scatter([main.auc_model], [y], s=30, color=BLUE, zorder=4)
    ax.axvline(main.auc_ceiling, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(y + 1), [r[0] for r in rows] + ["MIL, H-optimus\n(single-seed mean)"])
    ax.set_xlim(0.48, 0.72); ax.axvline(0.5, color=LIGHT, lw=0.6)
    ax.set_xlabel("AUC, PIK3CA (hospital-grouped folds)")
    ax.invert_yaxis(); grid(ax, "x")
    ax.text(0.5, -0.3, f"MIL − ceiling (PAM50 × histology) = {main.delta:+.3f}\n({main.lo:+.3f} to {main.hi:+.3f}), "
            f"p = {main.p:.2f}; light grey: without PAM50", transform=ax.transAxes, ha="center", va="top", fontsize=5.8)
    letter(ax, "b  MIL vs ceilings (n = 943)")

    ax = fig.add_subplot(gs[1, 1])
    h = c7[c7.model == "hoptimus"].set_index("proxy").loc[["Luminal A", "ER+", "lobular"]] \
        if "ER+" in set(c7.proxy) else c7[c7.model == "hoptimus"].set_index("proxy")
    for i, (p, r) in enumerate(h.iterrows()):
        ci(ax, r.pik3ca_auc_seed_mean, i, r.pik3ca_ci_lo, r.pik3ca_ci_hi, fmt="o", color=AQUA, ms=4.5, zorder=3)
        ax.scatter([r.real_mil_same_patients], [i], marker="|", s=80, color=BLUE, lw=1.5, zorder=4)
    ax.set_yticks(range(len(h)), [f"{p} proxy\n(n = {int(r.n_pik3ca)})" for p, r in h.iterrows()]); ax.invert_yaxis()
    ax.set_xlim(0.5, 0.73); ax.set_xlabel("AUC for PIK3CA"); grid(ax, "x")
    hh = [plt.Line2D([], [], marker="o", ls="", color=AQUA, label="proxy MIL (95% CI)"),
          plt.Line2D([], [], marker="|", ls="", color=BLUE, ms=8, mew=1.5, label="PIK3CA MIL, same patients")]
    ax.legend(handles=hh, loc="upper left", bbox_to_anchor=(0, -0.22), handletextpad=0.3)
    letter(ax, "c  Proxy MILs")

    ax = fig.add_subplot(gs[1, 2])
    rows = [(m.replace("_", "-"), r.auc, r.auc_lo, r.auc_hi, r.ceiling_site10, "o") for m, r in
            dw.set_index("model").sort_values("auc").iterrows()]
    t = ti[(ti.cancer == "BRCA") & (ti.gene == "PIK3CA")].iloc[0]
    mm = ml[(ml.cancer == "BRCA") & (ml.gene == "PIK3CA")].iloc[0]
    nt = f"n = {int(t.n):,}, {int(t.pos)} mut"
    rows += [(f"TITAN, linear\n({nt})", t.auc, t.auc_lo, t.auc_hi, t.ceil_ext_plus, "D"),
             (f"TITAN, MLP\n({nt})", mm.auc_mlp, np.nan, np.nan, mm.ceil_ext_plus_lin, "D")]
    for i, (lab, a, lo, hi, c, m) in enumerate(rows):
        if np.isfinite(lo):
            ci(ax, a, i, lo, hi, fmt=m, color=BLUE, ms=4, zorder=3)
        else:
            ax.scatter([a], [i], marker=m, color=BLUE, s=16, zorder=3)
        ax.scatter([c], [i], marker="|", s=70, color=GRAY, lw=1.5, zorder=2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.set_xlim(0.5, 0.75)
    ax.set_xlabel("AUC for PIK3CA"); grid(ax, "x")
    hh = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="image model"),
          plt.Line2D([], [], marker="|", ls="", color=GRAY, ms=8, mew=1.5, label="phenotype ceiling, same patients")]
    ax.legend(handles=hh, loc="upper left", bbox_to_anchor=(0, -0.22), handletextpad=0.3)
    letter(ax, "d  Other models")
    save(fig, "Fig1_PIK3CA")


# ---------------------------------------------------------------- Figure 2
def fig2():
    t = read("titan_nested_bh_445.csv")
    tsum = read("titan_nested_bh_summary.csv")
    sh = read("mlp_duyarlilik_siniflar.csv")
    fdr = read("v02_ek_analizler_b_fdr.csv")
    lu = read("luad_egfr_mlp_altgrup.csv")
    wi = read("luad_egfr_mlp_altgrup_grupici.csv")
    fig = plt.figure(figsize=(W2, 72 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.7, 1.0], wspace=1.45)
    ax = fig.add_subplot(gs[0])
    q = t[t.ceil_ext_plus.notna()]
    pf.ceiling_band(ax, 0.4, 1.0)
    for c, (col, m) in CLS.items():
        d = q[q["class_nested"] == c]
        ax.scatter(d.ceil_ext_plus, d.auc, s=np.clip(d.pos, 20, 400) / 8, marker=m, facecolor=col, edgecolor="white",
                   lw=0.3, alpha=0.85, label=f"{c} ({len(d)})", zorder=3 if c != "indeterminate" else 2)
    ax.set_xlabel("Image-free phenotype ceiling (AUC)"); ax.set_ylabel("TITAN image AUC (linear)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, -0.4), handletextpad=0.2, title="class (operational rule)",
              title_fontsize=6)
    ax.text(0.5, -0.31, f"{len(q)} nested BH-significant pairs, 23 cancers; marker size ∝ mutants", transform=ax.transAxes,
            ha="center", va="top", fontsize=5.6, color=INK2)
    letter(ax, "a  Image vs ceiling")

    ax = fig.add_subplot(gs[1])
    labs = {"all pairs": "all pairs", "image significant": "significant",
            "significant, non-hypermutator": "non-hypermut."}
    yy, yl = [], []
    for i, (layer, lab) in enumerate(labs.items()):
        for j, model in enumerate(["linear", "MLP"]):
            if lab == "significant" and model == "linear":
                r = tsum[(tsum.layer == "all BH-significant (q<0.05)") & (tsum.min_mutants == 20)].iloc[0]
                pairs = int(r.pairs)
                vals = {"phenotype_explains": r.pct_explains,
                        "indeterminate": r.pct_indeterminate,
                        "beyond_phenotype": r.pct_beyond}
            elif lab == "non-hypermut." and model == "linear":
                r = tsum[(tsum.layer == "non-hypermutator BH-significant") & (tsum.min_mutants == 20)].iloc[0]
                pairs = int(r.pairs)
                vals = {"phenotype_explains": r.pct_explains,
                        "indeterminate": r.pct_indeterminate,
                        "beyond_phenotype": r.pct_beyond}
            elif lab == "significant":
                d = fdr[(fdr.definition == "BH q < 0.05") & (fdr.model == model) & (fdr.stratum == "all")]
                r = d.iloc[0]
                pairs = int(r.n_significant)
                vals = {"phenotype_explains": r.pct_phenotype_explains,
                        "indeterminate": r.pct_indeterminate,
                        "beyond_phenotype": r.pct_beyond_phenotype}
            elif lab == "non-hypermut.":
                d = fdr[(fdr.definition == "BH q < 0.05") & (fdr.model == model) & (fdr.stratum == "non-hypermutator")]
                r = d.iloc[0]
                pairs = int(r.n_significant)
                vals = {"phenotype_explains": r.pct_phenotype_explains,
                        "indeterminate": r.pct_indeterminate,
                        "beyond_phenotype": r.pct_beyond_phenotype}
            else:
                d = sh[(sh.model == model) & sh.layer.str.startswith(layer.split(" (")[0])]
                if not len(d):
                    continue
                r = d.iloc[0]
                pairs = int(r.pairs)
                vals = {"phenotype_explains": r.phenotype_explains * 100,
                        "indeterminate": r.indeterminate * 100,
                        "beyond_phenotype": r.beyond_phenotype * 100}
            y = i * 2.6 + j
            left = 0
            for col, c in [("phenotype_explains", BLUE), ("indeterminate", GRAY), ("beyond_phenotype", ORANGE)]:
                v = vals[col]
                ax.barh(y, v, left=left, color=c, height=0.8, edgecolor="white", lw=1, zorder=3)
                if v >= 10:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                            color="white" if c != GRAY else INK)
                left += v
            yy.append(y); yl.append((lab.replace(chr(10), " ") + ", " if j == 0 else "") + f"{model} ({pairs})")
    ax.set_yticks(yy, yl, fontsize=5.8); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of pairs")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, ORANGE)]
    ax.legend(h, ["phenotype explains", "indeterminate", "beyond phenotype"], loc="upper left",
              bbox_to_anchor=(0, -0.16), handlelength=1)
    letter(ax, "b  Class shares")

    ax = fig.add_subplot(gs[2])
    subs = list(dict.fromkeys(lu.subset))
    for k, (model, c, m, dy) in enumerate([("linear", GRAY, "o", -0.15), ("MLP", BLUE, "s", 0.15)]):
        d = lu[lu.model == model].set_index("subset").loc[subs]
        ci(ax, d.inc.values, np.arange(len(subs)) + dy, d.inc_lo.values, d.inc_hi.values, fmt=m, color=c, ms=4,
           label=model, zorder=3)
    ax.axvline(0, color=INK2, lw=0.6); ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    n = lu[lu.model == "MLP"].set_index("subset").loc[subs]
    ax.set_yticks(range(len(subs)), [f"{s.split(' (')[0].replace('a) ', '').replace('b) ', '').replace('c) ', '')}\n"
                                     f"n = {int(r.n)}, {int(r.pos)} mut" for s, r in n.iterrows()], fontsize=5.6)
    ax.invert_yaxis(); grid(ax, "x"); ax.set_xlabel("AUC added by image to phenotype (95% CI)")
    w = wi[(wi.model == "MLP") & wi.version.str.startswith("main")].iloc[0]
    ax.text(0.5, -0.24, f"MLP within smoking × subtype strata: {w.auc_within:.3f} ({w.ci_lo:.3f}–{w.ci_hi:.3f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.6)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2, handletextpad=0.2)
    letter(ax, "c  LUAD EGFR subgroups")
    save(fig, "Fig2_pan_cancer")


# ---------------------------------------------------------------- Figure 3
def fig3():
    g = read("group_level_nested_bh.csv")
    k = read("positive_controls_nested.csv")
    pick = lambda c, l: g[(g["class"] == c) & (g.layer == l)].iloc[0]  # noqa: E731
    blocks = [
        ("Pooled across pairs (class not used)", [
            ("Non-hypermutator cancers, all significant pairs", pick("all significant (unconditional)", "non-hypermutator cancers")),
            ("  … known-appearance genes removed", pick("all significant (unconditional)", "non-hypermutator, known-appearance removed")),
            ("Hypermutator cancers, all significant pairs", pick("all significant (unconditional)", "hypermutator cancers"))]),
        ("Within class (conditional on the class definition)", [
            ("Indeterminate", pick("indeterminate", "all")),
            ("Phenotype explains", pick("phenotype explains", "all")),
            ("Beyond phenotype", pick("beyond phenotype", "all"))]),
    ]
    rows = []
    for title, items in blocks:
        rows.append(("H", title, None))
        for lab, r in items:
            rows.append(("P", f"{lab} ({int(r.pairs)} pairs)", (r.pooled_increment, r.ci_lo, r.ci_hi, None, None)))
    names = {"MSI-H vs MSS": "MSI-H vs MSS", "RET fusion": "RET fusion"}
    for title, part in [("Positive controls, confirmatory (pre-stated: MSI, RET fusion)", k[k.group == "confirmatory"]),
                        ("Positive controls, exploratory (BRAF, CTNNB1)", k[k.group == "exploratory"])]:
        rows.append(("H", title, None))
        for _, r in part.iterrows():
            lab = f"{names.get(r.gene, r.gene + ' mutation')}, {r.cancer} ({int(r.pos)}/{int(r.n)})"
            rows.append(("C", lab, (r.inc_nested, r.inc_nested_lo, r.inc_nested_hi, r.class_nested, r.margin_vs_max)))
    fig, ax = plt.subplots(figsize=(150 * MM, 88 * MM))
    y, yt, yl = 0, [], []
    for kind, lab, v in rows:
        if kind == "H":
            y += 0.4
            ax.text(-0.075, y, lab, fontsize=6.8, fontweight="bold", va="center", transform=ax.get_yaxis_transform(),
                    ha="right")
            y += 1
            continue
        est, lo, hi, cls, mg = v
        col = BLUE if kind == "P" else ORANGE
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="D" if kind == "P" else "o", color=col, ms=3.8,
                    lw=1.1, capsize=0, zorder=3)
        txt = f"{est:+.3f} ({lo:+.3f} to {hi:+.3f})"
        if cls:
            txt += f"   {mg:+.3f}   {cls}"
        ax.text(1.01, y, txt, transform=ax.get_yaxis_transform(), fontsize=5.8, va="center")
        yt.append(y); yl.append(lab); y += 1
    ax.text(1.01, -0.6, "increment (95% CI)   image − max(ceiling, 0.5)   class", transform=ax.get_yaxis_transform(),
            fontsize=5.6, color=INK2, va="center")
    ax.set_yticks(yt, yl); ax.set_ylim(y, -1.0)
    ax.axvline(0, color=INK2, lw=0.6); ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xscale("symlog", linthresh=0.05, linscale=1.6)
    ax.set_xticks([-0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["−0.02", "0", "0.02", "0.05", "0.1", "0.2", "0.3"]); ax.set_xlim(-0.03, 0.42)
    ax.set_xlabel("AUC added by the image to the phenotype (95% CI; linear to 0.05, log above)")
    grid(ax, "x"); ax.tick_params(axis="y", length=0)
    save(fig, "Fig3_positive_controls")


# ---------------------------------------------------------------- Figure 4
def fig4():
    p = read("v5_yayimlanmis_ciftler.csv")
    s = read("v5_yayimlanmis_ozet.csv")
    ce = read("chief_ic_dis_v5_ciftler.csv")
    fig = plt.figure(figsize=(W2, 66 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.8, 1.0], wspace=1.0)
    ax = fig.add_subplot(gs[0])
    q = p[p.sig & p.ceilsite_ext_plus_v5.notna()]
    pf.ceiling_band(ax, 0.3, 1.0)
    for src, (c, m) in SRC.items():
        d = q[q.source == src]
        ax.scatter(d.ceilsite_ext_plus_v5, d.auc, s=9, marker=m, facecolor=c, edgecolor="white", lw=0.3, alpha=0.9,
                   label=f"{AUTHORS[src]} ({len(d)})", zorder=3)
    ax.set_xlabel("Ceiling AUC (no TMB)"); ax.set_ylabel("Published image AUC")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), handletextpad=0.2, markerscale=1.4)
    letter(ax, "a  Significant pairs")

    ax = fig.add_subplot(gs[1])
    rows = []
    for src in SRC:
        for layer, short in [("significant", "all"), ("significant, non-hypermutator", "non-HM")]:
            r = s[(s.source == src) & (s.layer == layer)].iloc[0]
            rows.append((f"{src.split()[0]}, {short} ({int(r.pairs)})", r.not_pass_no_tmb_v5 * 100,
                         r.not_pass_tmb_v5 * 100, SRC[src][0]))
    for i, (lab, a, b, c) in enumerate(rows):
        ax.plot([a, b], [i, i], color=LIGHT, lw=1.2, zorder=2)
        ax.scatter([a], [i], s=22, color=c, zorder=3)
        ax.scatter([b], [i], s=22, facecolor="white", edgecolor=c, lw=1, marker="s", zorder=3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=5.8); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("% not above ceiling + 0.02"); grid(ax, "x")
    h = [plt.Line2D([], [], marker="o", ls="", color=INK2, label="no TMB"),
         plt.Line2D([], [], marker="s", ls="", mfc="white", mec=INK2, label="with TMB")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.3), ncol=2, handletextpad=0.2, columnspacing=0.8)
    letter(ax, "b  Share not above ceiling")

    ax = fig.add_subplot(gs[2])
    d = ce[ce.auc_external.notna() & ce.ceilsite_ext_plus_v5.notna()]
    pf.ceiling_band(ax, 0.3, 1.0)
    for _, r in d.iterrows():
        ax.plot([r.ceilsite_ext_plus_v5] * 2, [r.auc, r.auc_external], color=LIGHT, lw=0.7, zorder=1)
    ax.scatter(d.ceilsite_ext_plus_v5, d.auc, s=10, color=AQUA, marker="^", label="internal (TCGA)", zorder=3)
    ax.scatter(d.ceilsite_ext_plus_v5, d.auc_external, s=10, facecolor="white", edgecolor=AQUA, marker="^",
               lw=0.8, label="external cohort", zorder=3)
    ax.set_xlabel("Phenotype ceiling (TCGA, AUC)"); ax.set_ylabel("CHIEF image AUC")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.3), handletextpad=0.2)
    ax.text(0.98, 0.04, f"{len(d)} pairs", transform=ax.transAxes, ha="right", fontsize=5.8, color=INK2)
    letter(ax, "c  CHIEF internal vs external")
    save(fig, "Fig4_published")


# ---------------------------------------------------------------- Extended Data
def ed_v4v5():
    p = read("v5_yayimlanmis_ciftler.csv")
    fig, ax = plt.subplots(figsize=(89 * MM, 62 * MM))
    genes = ["EGFR", "STK11", "KEAP1", "KRAS"]
    for i, g in enumerate(genes):
        d = p[(p.cancer_ == "LUAD") & (p.gene == g)]
        v4, v5 = d.ceilsite_ext_plus_v4.iloc[0], d.ceilsite_ext_plus_v5.iloc[0]
        ax.annotate("", (i - 0.18, v5), (i - 0.18, v4),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.1, mutation_scale=7))
        ax.scatter([i - 0.18], [v4], s=14, facecolor="white", edgecolor=GRAY, lw=1, zorder=3)
        for src, (c, m) in SRC.items():
            e = d[d.source == src]
            if len(e):
                ax.scatter([i + 0.15], e.auc, s=16, marker=m, color=c, edgecolor="white", lw=0.3, zorder=4)
    ax.set_xticks(range(4), genes); ax.set_ylim(0.45, 0.75); ax.set_ylabel("AUC (LUAD)"); grid(ax)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GRAY, label="ceiling v4 → v5 (arrow)")]
    h += [plt.Line2D([], [], marker=m, ls="", color=c, label=k.split()[0]) for k, (c, m) in SRC.items()]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2)
    letter(ax, "LUAD: phenotype ceiling v4 → v5 (smoking, expression subtype)")
    save(fig, "ED_v4_v5_ceiling")


def ed_ensemble():
    t = read("tek_tohum_skor_analizi.csv")
    t = t[~t.quantity.str.startswith("clinical")]
    fig, ax = plt.subplots(figsize=(120 * MM, 62 * MM))
    yy = np.arange(len(t))
    ci(ax, t.seed_mean.values, yy, t.ci_lo.values, t.ci_hi.values, fmt="o", color=BLUE, ms=4,
       label="single-seed mean (95% CI)", zorder=3)
    ax.scatter(t.ensemble, yy, marker="D", s=14, facecolor="white", edgecolor=ORANGE, lw=1, label="ensemble", zorder=4)
    ax.set_yticks(yy, t.quantity); ax.invert_yaxis(); ax.axvline(0.5, color=LIGHT, lw=0.6)
    ax.set_xlabel("AUC (MIL, H-optimus, 943 patients)"); grid(ax, "x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.2)
    letter(ax, "Single-seed and ensemble values")
    save(fig, "ED_ensemble")


def ed_7ab():
    a = read("pik3ca_ciftdikis_r7a_hoptimus.csv")
    b = read("pik3ca_ciftdikis_r7b.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 60 * MM), gridspec_kw={"wspace": 1.0})
    ax = axs[0]
    sh = a[a.kind == "shuffled"].auc
    rs = a[a.kind == "real_seed"].auc
    ax.hist(sh, bins=np.arange(0.56, 0.68, 0.005), color=GRAY, edgecolor="white", lw=0.5, zorder=3,
            label=f"within-stratum shuffled labels ({len(sh)})")
    for v in rs:
        ax.axvline(v, color=BLUE, lw=0.8, ls=(0, (2, 2)))
    ax.axvline(rs.mean(), color=BLUE, lw=1.4, label=f"real labels, single seeds (mean {rs.mean():.3f})")
    ax.set_xlabel("AUC for PIK3CA (real labels)"); ax.set_ylabel("models"); grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), handletextpad=0.3)
    letter(ax, "a  Shuffle within PAM50 × histology")
    ax = axs[1]
    for i, (_, r) in enumerate(b.iterrows()):
        c = BLUE if r.model == "hoptimus" else AQUA
        ci(ax, r.auc_seed_mean, i, r.ci_lo, r.ci_hi, fmt="o", color=c, ms=4, zorder=3)
        ax.scatter([r.whole_cohort_model_same_patients], [i], marker="|", s=70, color=GRAY, lw=1.5, zorder=2)
    ax.axvline(0.55, color=INK2, lw=0.6, ls=(0, (2, 2))); ax.axvline(0.5, color=LIGHT, lw=0.6)
    ax.set_yticks(range(len(b)), [f"{r.model.replace('hoptimus', 'H-optimus').replace('phikon', 'Phikon')}\n{r.subgroup.replace(' x ', ' × ')} ({r.n})" for _, r in b.iterrows()], fontsize=5.8)
    ax.invert_yaxis(); ax.set_xlabel("AUC for PIK3CA (trained inside subgroup)"); grid(ax, "x")
    ax.text(0.5, -0.3, "| whole-cohort model, same patients; dashed: pre-stated 0.55", transform=ax.transAxes,
            ha="center", va="top", fontsize=5.8, color=INK2)
    letter(ax, "b  Training inside Luminal A")
    save(fig, "ED_7a_7b")


def ed_residual():
    t = read("artik_sinyal_ayristirma.csv")
    d = t[t.statistic.str.startswith("AUC of residual") | t.statistic.str.startswith("Spearman rho with residual")]
    d = d[d.analysis.str.startswith(("mutation", "phenocopy", "hotspot", "purity", "dose", "pathway: RPPA AKT1_PS473"))]
    fig, ax = plt.subplots(figsize=(150 * MM, 85 * MM))
    yy = np.arange(len(d))
    auc = d.statistic.str.startswith("AUC").values
    x = d.value_seed_mean.values - np.where(auc, 0.5, 0)
    lo = d.ci_lo.values - np.where(auc, 0.5, 0)
    hi = d.ci_hi.values - np.where(auc, 0.5, 0)
    for i in range(len(d)):
        ci(ax, x[i], i, lo[i], hi[i], fmt="o" if auc[i] else "s", color=BLUE if auc[i] else ORANGE, ms=3.6, zorder=3)
    ax.set_yticks(yy, [f"{a} | {s}" for a, s in zip(d.analysis, d.subset)], fontsize=5.6); ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.6); grid(ax, "x")
    ax.set_xlabel("AUC − 0.5 (circles) or Spearman ρ (squares), residual image score, 95% CI")
    letter(ax, "Residual signal decomposition")
    save(fig, "ED_residual_10")


def ed_mlp():
    m = read("mlp_duyarlilik.csv")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 72 * MM), gridspec_kw={"wspace": 0.45})
    ax = axs[0]
    pf.ceiling_band(ax, 0.3, 1.0)
    ax.scatter(m.auc_lin, m.auc_mlp, s=5, color=GRAY, alpha=0.6, lw=0, zorder=3)
    ax.set_xlabel("TITAN linear AUC"); ax.set_ylabel("TITAN MLP AUC")
    ax.text(0.32, 0.95, f"{len(m)} pairs; mean MLP − linear {np.nanmean(m.auc_mlp - m.auc_lin):+.3f}",
            fontsize=5.8, color=INK2, va="top")
    letter(ax, "a  Image AUC")
    ax = axs[1]
    s = m[m.significant_lin & m.significant_mlp]
    ax.scatter(s.inc_lin, s.inc_mlp, s=7, color=BLUE, alpha=0.7, lw=0, zorder=3)
    for g in [("LUAD", "EGFR"), ("BRCA", "PIK3CA"), ("BRCA", "GATA3")]:
        r = s[(s.cancer == g[0]) & (s.gene == g[1])]
        if len(r):
            ax.annotate(f"{g[0]} {g[1]}", (r.inc_lin.iloc[0], r.inc_mlp.iloc[0]), (5, 5),
                        textcoords="offset points", fontsize=5.8, arrowprops=dict(arrowstyle="-", lw=0.4))
    lim = [-0.06, 0.3]
    ax.plot(lim, lim, color=INK2, lw=0.6); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.axhline(0.02, color=LIGHT, lw=0.6, ls=(0, (2, 2))); ax.axvline(0.02, color=LIGHT, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("increment beyond phenotype, linear"); ax.set_ylabel("increment, MLP"); grid(ax)
    letter(ax, f"b  Increment ({len(s)} pairs significant in both)")
    save(fig, "ED_MLP")


def ed_v02():
    a = read("v02_ek_analizler_a_breast_morphology_ceiling.csv")
    b = read("v02_ek_analizler_b_fdr.csv")
    c = read("v02_ek_analizler_c_thresholds.csv")
    d = read("v02_ek_analizler_d_power.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 110 * MM), gridspec_kw={"wspace": 0.75, "hspace": 0.8})
    ax = axs[0, 0]
    for i, r in a.iterrows():
        ci(ax, r.ceiling, i, r.ceiling_lo, r.ceiling_hi, fmt="s", color=GRAY, ms=4, zorder=3)
    ax.axvline(a.image_auc_single_seed.iloc[0], color=BLUE, lw=1.2, label="MIL single-seed mean")
    ax.set_yticks(range(len(a)), a.phenotype); ax.invert_yaxis(); ax.set_xlim(0.48, 0.72)
    ax.set_xlabel("ceiling AUC, PIK3CA (95% CI)"); grid(ax, "x"); ax.legend(loc="lower left")
    letter(ax, "a  Morphology-only ceilings")
    ax = axs[0, 1]
    rows = b[b.stratum == "non-hypermutator"]
    for i, (_, r) in enumerate(rows.iterrows()):
        left = 0
        for col, cc in [("pct_phenotype_explains", BLUE), ("pct_indeterminate", GRAY), ("pct_beyond_phenotype", ORANGE)]:
            ax.barh(i, r[col], left=left, color=cc, height=0.65, edgecolor="white", lw=1, zorder=3)
            left += r[col]
    ax.set_yticks(range(len(rows)), [f"{r.model}, {'CI' if r.definition.startswith('CI') else 'BH'} "
                                     f"({int(r.n_significant)})" for _, r in rows.iterrows()])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of non-hypermutator significant pairs")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, ORANGE)],
              ["explains", "indeterminate", "beyond"], loc="upper left", bbox_to_anchor=(0, -0.3), ncol=3, handlelength=1)
    letter(ax, "b  CI vs BH (q < 0.05)")
    ax = axs[1, 0]
    for model, cc, m in [("linear", BLUE, "o"), ("MLP", AQUA, "s")]:
        e = c[(c.model == model) & (c.stratum == "non-hypermutator")]
        ax.plot(e.thresholds, e.pct_phenotype_explains, marker=m, color=cc, lw=1, ms=4, label=f"{model}: explains")
        ax.plot(e.thresholds, e.pct_beyond_phenotype, marker=m, color=cc, lw=1, ms=4, ls=(0, (2, 2)), mfc="white",
                label=f"{model}: beyond")
    ax.axvline(1, color=LIGHT, lw=6, zorder=0)
    ax.set_xlabel("thresholds a / b (pre-stated: 0.02/0.03, shaded)"); ax.set_ylabel("% of non-hypermut. sig. pairs")
    grid(ax); ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.3)
    letter(ax, "c  Threshold sensitivity")
    ax = axs[1, 1]
    t_bh = read("titan_nested_bh_445.csv")
    cls_order = ["beyond phenotype", "indeterminate", "phenotype explains"]
    bins = ["<50", "50-100", ">100"]
    x = np.arange(len(cls_order))
    for j, (bn, cc) in enumerate(zip(bins, [LIGHT, GRAY, INK2])):
        vals = []
        for cls_name in cls_order:
            sub_c = t_bh[t_bh["class_nested"] == cls_name]
            if bn == "<50":
                vals.append(int((sub_c["pos"] < 50).sum()))
            elif bn == "50-100":
                vals.append(int(((sub_c["pos"] >= 50) & (sub_c["pos"] <= 100)).sum()))
            else:
                vals.append(int((sub_c["pos"] > 100).sum()))
        ax.bar(x + (j - 1) * 0.25, vals, width=0.25, color=cc, label=f"{bn} mutants", zorder=3)
    ax.set_xticks(x, [s.replace(" ", "\n") for s in cls_order]); ax.set_ylabel("pairs (linear, BH q < 0.05)"); grid(ax)
    ax.legend(loc="upper left")
    letter(ax, "d  Mutant counts by class")
    save(fig, "ED_FDR_thresholds_power")


def ed_flexref_auprc():
    from scipy.stats import spearmanr
    f = read("flexref_titan_bh_445.csv")
    fs = read("flexref_titan_bh_summary.csv")
    t = read("titan_nested_bh_445.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 68 * MM), gridspec_kw={"width_ratios": [1.0, 0.9, 1.1], "wspace": 0.78})

    ax = axs[0]
    models = [("enet", "ElasticNet"), ("hgb", "HGB"), ("et", "ExtraTrees"), ("best", "best-of-4")]
    diffs = [f[f"ref_{m}"].values - f["ref_l2"].values for m, _ in models]
    bp = ax.boxplot(diffs, vert=True, showfliers=False, patch_artist=True, widths=0.55,
                    medianprops=dict(color=INK, lw=1.2), boxprops=dict(facecolor=LIGHT, edgecolor=INK2, lw=0.7),
                    whiskerprops=dict(color=INK2, lw=0.7), capprops=dict(color=INK2, lw=0.7))
    bp["boxes"][-1].set_facecolor(BLUE)
    bp["boxes"][-1].set_alpha(0.35)
    ax.axhline(0, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(1, len(models) + 1), [lab for _, lab in models], rotation=26, ha="right")
    ax.set_ylabel("Reference − L2 AUC (445 pairs)")
    grid(ax, "y")
    letter(ax, "a  Reference AUC vs L2")

    ax = axs[1]
    sub = fs[fs.layer == "non-hypermutator BH-significant (110)"].set_index("model")
    order = [("l2", "L2"), ("enet", "ElasticNet"), ("hgb", "HGB"), ("et", "ExtraTrees"), ("best", "best-of-4")]
    for i, (m, lab) in enumerate(order):
        r = sub.loc[m]
        left = 0.0
        for col, cc in [("pct_explains", BLUE), ("pct_indeterminate", GRAY), ("pct_beyond", ORANGE)]:
            v = float(r[col])
            ax.barh(i, v, left=left, color=cc, height=0.62, edgecolor="white", lw=0.8, zorder=3)
            if v >= 12:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=5.6,
                        color="white" if cc != GRAY else INK)
            left += v
    ax.set_yticks(range(len(order)), [lab for _, lab in order])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of non-HM BH pairs (n = 110)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GRAY, ORANGE)],
              ["explains", "indet.", "beyond"], loc="upper left", bbox_to_anchor=(0, -0.24), ncol=3, handlelength=0.9, columnspacing=0.6)
    letter(ax, "b  Non-HM class shares")

    ax = axs[2]
    for c, (col, m) in CLS.items():
        d = t[t["class_nested"] == c]
        ax.scatter(d.inc_nested, d.delta_auprc, s=10, marker=m, facecolor=col, edgecolor="white", lw=0.25,
                   alpha=0.8, label=c.replace("phenotype explains", "explains"), zorder=3 if c != "indeterminate" else 2)
    rho, _ = spearmanr(t.inc_nested, t.delta_auprc)
    ax.axhline(0, color=LIGHT, lw=0.6); ax.axvline(0, color=LIGHT, lw=0.6)
    ax.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Nested ΔAUROC"); ax.set_ylabel("Nested ΔAUPRC")
    ax.text(0.04, 0.94, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, fontsize=6, color=INK, va="top")
    grid(ax)
    letter(ax, "c  ΔAUROC vs ΔAUPRC")
    save(fig, "ED11_flexref_auprc")


def ed_cptac():
    p = pf.B / "cptac_dis_kohort.csv"
    if not p.exists():
        print("ED_CPTAC skipped: cptac_dis_kohort.csv missing")
        return
    r = read("cptac_dis_kohort.csv").set_index("quantity")
    fig, ax = plt.subplots(figsize=(89 * MM, 58 * MM))
    rows = [("PIK3CA MIL", "real", BLUE, "o"), ("Luminal A proxy MIL", "proxy", AQUA, "o"),
            ("phenotype ceiling (TCGA fit)", "ceiling", GRAY, "s"),
            ("PIK3CA MIL, within LumA", "real_in_LumA", BLUE, "D"), ("proxy, within LumA", "proxy_in_LumA", AQUA, "D")]
    for i, (lab, k, cc, m) in enumerate(rows):
        q = r.loc[k]
        ci(ax, q.estimate, i, q.ci_lo, q.ci_hi, fmt=m, color=cc, ms=4, zorder=3)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows]); ax.invert_yaxis(); ax.axvline(0.5, color=LIGHT, lw=0.6)
    q = r.loc["proxy_minus_real"]
    ax.set_xlabel(f"AUC for PIK3CA, CPTAC-BRCA (n = {int(r.loc['real'].n)}, {int(r.loc['real'].n_mut)} mutant)")
    ax.text(0.5, -0.32, f"proxy − real {q.estimate:+.3f} ({q.ci_lo:+.3f} to {q.ci_hi:+.3f})",
            transform=ax.transAxes, ha="center", va="top", fontsize=5.8)
    grid(ax, "x")
    letter(ax, "External test, CPTAC-BRCA (no retraining)")
    save(fig, "ED_CPTAC")


# ---------------------------------------------------------------- Extended Data, numbered as in draft v03
class _Into:
    """Run an existing figure function, but draw into given axes of a combined figure and do not save."""

    def __init__(self, fig, groups):
        self.fig, self.groups = fig, iter(groups)

    def __enter__(self):
        self._sub, self._save, self._gsave = plt.subplots, pf.save, globals()["save"]
        plt.subplots = lambda *a, **k: (self.fig, next(self.groups))
        pf.save = globals()["save"] = lambda fig, name: None

    def __exit__(self, *exc):
        plt.subplots, pf.save, globals()["save"] = self._sub, self._save, self._gsave


def _renamed(func, name):
    old_pf, old_g = pf.save, globals()["save"]
    pf.save = globals()["save"] = lambda fig, _n: old_pf(fig, name)
    try:
        func()
    finally:
        pf.save, globals()["save"] = old_pf, old_g


def _spread_labels(ax, gap=0.022, x_text=None):
    """move overlapping point labels apart vertically and link them to their point with a thin line"""
    import matplotlib.text as mtext
    anns = sorted([a for a in ax.texts if isinstance(a, mtext.Annotation)], key=lambda a: a.xy[1])
    last = -np.inf
    for a in anns:
        x, y0 = a.xy
        y = max(y0, last + gap)
        last = y
        a.remove()
        ax.annotate(a.get_text(), (x, y0), xytext=(x_text if x_text is not None else x + 0.03, y), textcoords="data",
                    fontsize=6, color=INK2, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.5, shrinkA=0, shrinkB=2))


def ed_all():
    _renamed(pf.fig5, "ED1_benchmark")
    fig = plt.figure(figsize=(W2, 80 * MM))
    gs = fig.add_gridspec(1, 2, wspace=1.05)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    with _Into(fig, [a, b]):
        ed_v4v5(); pf.s4()
    _spread_labels(b, gap=0.035, x_text=1.03)
    letter(a, "a  v4 vs v5 ceilings"); letter(b, "b  Kather et al., v5 ceilings")
    save(fig, "ED2_v4v5_Kather")
    _renamed(ed_ensemble, "ED3_ensemble")
    _renamed(ed_7ab, "ED4_7a_7b")
    _renamed(ed_residual, "ED5_residual")
    _renamed(ed_mlp, "ED6_MLP")
    _renamed(ed_v02, "ED7_FDR_thresholds_power")
    _renamed(pf.s3, "ED8_CHIEF_fusion")
    _renamed(ed_cptac, "ED9_CPTAC")
    _renamed(ed_flexref_auprc, "ED11_flexref_auprc")
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=0.55, wspace=0.12)
    top = [fig.add_subplot(gs[0, 0])]
    top += [fig.add_subplot(gs[0, k], sharey=top[0]) for k in (1, 2)]
    for ax in top[1:]:
        ax.tick_params(labelleft=False)
    bot = fig.add_subplot(gs[1, 1:])
    with _Into(fig, [np.array(top)]):
        pf.s5()
    q_ind = read("group_level_positive_pairs_nested_bh.csv").sort_values("inc_nested")
    yy_ind = np.arange(len(q_ind))
    col_ind = [ORANGE if h else BLUE for h in q_ind.hypermutator_cancer]
    bot.errorbar(q_ind.inc_nested, yy_ind, xerr=[q_ind.inc_nested - q_ind.inc_nested_lo, q_ind.inc_nested_hi - q_ind.inc_nested],
                 fmt="none", ecolor=GRAY, lw=1, zorder=2)
    bot.scatter(q_ind.inc_nested, yy_ind, c=col_ind, s=14, marker="o", zorder=3)
    bot.set_yticks(yy_ind, [f"{c} {g} ({int(p)}/{int(n)})" for c, g, p, n in zip(q_ind.cancer, q_ind.gene, q_ind.pos, q_ind.n)])
    bot.axvline(0, color=INK2, lw=0.6); bot.axvline(0.02, color=INK2, lw=0.6, ls=(0, (2, 2)))
    bot.set_xlabel("Nested AUC added by image to phenotype (95% CI)"); grid(bot, "x")
    h_ind = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="non-hypermutator cancer"),
             plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="hypermutator cancer")]
    bot.legend(handles=h_ind, loc="lower right")
    for ax, s in [(top[0], "a  Dawood et al. models, other cancers"), (bot, "b  Indeterminate pairs whose nested increment CI excludes 0")]:
        ax.text(0, 1.13, s, transform=ax.transAxes, fontsize=9, fontweight="bold")
    save(fig, "ED10_Dawood_18pairs")


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "ed_v4v5": ed_v4v5, "ed_ensemble": ed_ensemble,
        "ed_7ab": ed_7ab, "ed_residual": ed_residual, "ed_mlp": ed_mlp, "ed_v02": ed_v02, "ed_cptac": ed_cptac,
        "ed_flexref_auprc": ed_flexref_auprc, "ed7": lambda: _renamed(ed_v02, "ED7_FDR_thresholds_power"), "ed": ed_all}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(FIGS):
        pf.CURRENT[0] = name
        FIGS[name]()


